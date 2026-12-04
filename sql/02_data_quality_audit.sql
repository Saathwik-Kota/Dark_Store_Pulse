-- Phase 2.1: Data Quality Audit & Store/Category OSA Summary

DROP MATERIALIZED VIEW IF EXISTS mv_osa_summary CASCADE;
DROP TABLE IF EXISTS dq_audit_results CASCADE;

CREATE TABLE dq_audit_results (
    check_id SERIAL PRIMARY KEY,
    check_name VARCHAR(100) NOT NULL UNIQUE,
    violation_count BIGINT NOT NULL,
    status VARCHAR(16) NOT NULL,
    details TEXT NOT NULL,
    checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

WITH bounds AS (
    SELECT
        MIN((snapshot_ts AT TIME ZONE 'UTC')::date) AS min_date,
        MAX((snapshot_ts AT TIME ZONE 'UTC')::date) AS max_date
    FROM fact_inventory_snapshots
),
expected_spine AS (
    SELECT
        st.store_id,
        sk.sku_id,
        ((d.dt + make_interval(hours => h.hr)) AT TIME ZONE 'UTC') AS slot_ts
    FROM dim_dark_stores st
    CROSS JOIN dim_skus sk
    CROSS JOIN bounds b
    CROSS JOIN LATERAL generate_series(b.min_date::timestamp, b.max_date::timestamp, INTERVAL '1 day') AS d(dt)
    CROSS JOIN LATERAL generate_series(st.opening_hr, st.closing_hr - 1) AS h(hr)
),
spine_check AS (
    SELECT
        COUNT(*) FILTER (WHERE f.snapshot_id IS NULL) AS missing_slots,
        (
            SELECT COUNT(*) - COUNT(DISTINCT (store_id, sku_id, snapshot_ts))
            FROM fact_inventory_snapshots
        ) AS duplicate_slots
    FROM expected_spine e
    LEFT JOIN fact_inventory_snapshots f
        ON f.store_id = e.store_id
       AND f.sku_id = e.sku_id
       AND f.snapshot_ts = e.slot_ts
),
neg_inv_check AS (
    SELECT COUNT(*) AS cnt
    FROM fact_inventory_snapshots
    WHERE on_hand_qty < 0 OR expired_qty_written_off < 0
),
po_ts_check AS (
    SELECT COUNT(*) AS cnt
    FROM fact_replenishment_orders
    WHERE expected_arrival_ts <= po_created_ts
       OR (actual_arrival_ts IS NOT NULL AND actual_arrival_ts < po_created_ts)
),
neg_margin_check AS (
    SELECT COUNT(*) AS cnt
    FROM fact_order_items oi
    JOIN dim_skus s ON oi.sku_id = s.sku_id
    WHERE oi.unit_price_paid <= s.unit_cost
),
basket_check AS (
    SELECT COUNT(*) AS cnt
    FROM fact_orders o
    LEFT JOIN (
        SELECT order_id, SUM(qty_sold * unit_price_paid) AS calc_total
        FROM fact_order_items
        GROUP BY order_id
    ) agg ON o.order_id = agg.order_id
    WHERE o.order_status <> 'cancelled'
      AND ABS(o.basket_total - COALESCE(agg.calc_total, 0)) > 0.05
),
orphan_fk_check AS (
    SELECT
        (SELECT COUNT(*) FROM fact_orders o LEFT JOIN dim_dark_stores st ON o.store_id = st.store_id WHERE st.store_id IS NULL)
        + (SELECT COUNT(*) FROM fact_order_items oi LEFT JOIN fact_orders o ON oi.order_id = o.order_id WHERE o.order_id IS NULL)
        + (SELECT COUNT(*) FROM fact_order_items oi LEFT JOIN dim_skus sk ON oi.sku_id = sk.sku_id WHERE sk.sku_id IS NULL)
        + (SELECT COUNT(*) FROM fact_inventory_snapshots f LEFT JOIN dim_dark_stores st ON f.store_id = st.store_id WHERE st.store_id IS NULL)
        + (SELECT COUNT(*) FROM fact_inventory_snapshots f LEFT JOIN dim_skus sk ON f.sku_id = sk.sku_id WHERE sk.sku_id IS NULL)
        + (SELECT COUNT(*) FROM fact_replenishment_orders p LEFT JOIN dim_dark_stores st ON p.store_id = st.store_id WHERE st.store_id IS NULL)
        + (SELECT COUNT(*) FROM fact_replenishment_orders p LEFT JOIN dim_skus sk ON p.sku_id = sk.sku_id WHERE sk.sku_id IS NULL)
        + (SELECT COUNT(*) FROM fact_oos_app_events e LEFT JOIN dim_dark_stores st ON e.store_id = st.store_id WHERE st.store_id IS NULL)
        + (SELECT COUNT(*) FROM fact_oos_app_events e LEFT JOIN dim_skus sk ON e.sku_id = sk.sku_id WHERE sk.sku_id IS NULL) AS cnt
)
INSERT INTO dq_audit_results (check_name, violation_count, status, details)
SELECT
    'calendar_spine_completeness',
    missing_slots + duplicate_slots,
    CASE WHEN missing_slots + duplicate_slots = 0 THEN 'PASS' ELSE 'FAIL' END,
    format('missing_slots=%s, duplicate_slots=%s', missing_slots, duplicate_slots)
FROM spine_check
UNION ALL
SELECT
    'non_negative_inventory_and_expiry',
    cnt,
    CASE WHEN cnt = 0 THEN 'PASS' ELSE 'FAIL' END,
    'Checks on_hand_qty >= 0 and expired_qty_written_off >= 0'
FROM neg_inv_check
UNION ALL
SELECT
    'valid_replenishment_timestamps',
    cnt,
    CASE WHEN cnt = 0 THEN 'PASS' ELSE 'FAIL' END,
    'Checks expected_arrival_ts > po_created_ts and actual_arrival_ts >= po_created_ts'
FROM po_ts_check
UNION ALL
SELECT
    'positive_unit_margins',
    cnt,
    CASE WHEN cnt = 0 THEN 'PASS' ELSE 'FAIL' END,
    'Checks unit_price_paid > unit_cost across all sold line items'
FROM neg_margin_check
UNION ALL
SELECT
    'basket_total_reconciliation',
    cnt,
    CASE WHEN cnt = 0 THEN 'PASS' ELSE 'FAIL' END,
    'Checks fact_orders.basket_total equals SUM(qty_sold * unit_price_paid) within $0.05'
FROM basket_check
UNION ALL
SELECT
    'referential_integrity_orphans',
    cnt,
    CASE WHEN cnt = 0 THEN 'PASS' ELSE 'FAIL' END,
    'Checks zero orphaned foreign keys across all fact tables'
FROM orphan_fk_check;

CREATE MATERIALIZED VIEW mv_osa_summary AS
WITH hourly_sales AS (
    SELECT
        o.store_id,
        oi.sku_id,
        date_trunc('hour', o.order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour_ts,
        SUM(oi.qty_sold) AS qty_sold
    FROM fact_order_items oi
    JOIN fact_orders o ON oi.order_id = o.order_id
    WHERE o.order_status <> 'cancelled'
    GROUP BY 1, 2, 3
),
sku_hour_weights AS (
    SELECT
        f.store_id,
        f.sku_id,
        EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_hr,
        COALESCE(AVG(COALESCE(hs.qty_sold, 0)) FILTER (WHERE f.on_hand_qty > 0), 0.0) AS instock_hr_demand_wt
    FROM fact_inventory_snapshots f
    LEFT JOIN hourly_sales hs
        ON hs.store_id = f.store_id
       AND hs.sku_id = f.sku_id
       AND hs.hour_ts = f.snapshot_ts
    GROUP BY 1, 2, 3
)
SELECT
    st.store_id,
    st.store_code,
    st.zone_archetype,
    sk.category,
    COUNT(*)::BIGINT AS total_sku_hours,
    SUM(CASE WHEN f.on_hand_qty > 0 THEN 1 ELSE 0 END)::BIGINT AS instock_sku_hours,
    SUM(CASE WHEN f.on_hand_qty = 0 THEN 1 ELSE 0 END)::BIGINT AS oos_sku_hours,
    ROUND(100.0 * AVG(CASE WHEN f.on_hand_qty > 0 THEN 1.0 ELSE 0.0 END), 2) AS unweighted_osa_pct,
    ROUND(
        100.0 * SUM(CASE WHEN f.on_hand_qty > 0 THEN w.instock_hr_demand_wt ELSE 0.0 END)
        / NULLIF(SUM(w.instock_hr_demand_wt), 0.0),
        2
    ) AS demand_weighted_osa_pct
FROM fact_inventory_snapshots f
JOIN dim_dark_stores st ON f.store_id = st.store_id
JOIN dim_skus sk ON f.sku_id = sk.sku_id
JOIN sku_hour_weights w
    ON w.store_id = f.store_id
   AND w.sku_id = f.sku_id
   AND w.utc_hr = EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT
GROUP BY st.store_id, st.store_code, st.zone_archetype, sk.category;
