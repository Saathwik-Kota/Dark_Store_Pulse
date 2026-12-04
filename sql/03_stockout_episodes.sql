-- Phase 2.2: Gaps-and-Islands Stockout Episodes & Root-Cause Classification

DROP MATERIALIZED VIEW IF EXISTS mv_stockout_episodes CASCADE;

CREATE MATERIALIZED VIEW mv_stockout_episodes AS
WITH bounds AS MATERIALIZED (
    SELECT
        MIN(snapshot_ts) AS min_ts,
        MAX(snapshot_ts) AS max_snapshot_ts
    FROM fact_inventory_snapshots
),
calendar_spine AS MATERIALIZED (
    SELECT
        st.store_id,
        gs.slot_ts
    FROM dim_dark_stores st
    CROSS JOIN bounds b
    CROSS JOIN LATERAL generate_series(b.min_ts, b.max_snapshot_ts, INTERVAL '1 hour') AS gs(slot_ts)
    WHERE EXTRACT(HOUR FROM gs.slot_ts AT TIME ZONE 'UTC')::SMALLINT >= st.opening_hr
      AND EXTRACT(HOUR FROM gs.slot_ts AT TIME ZONE 'UTC')::SMALLINT < st.closing_hr
),
hourly_sales AS MATERIALIZED (
    SELECT
        o.store_id,
        oi.sku_id,
        date_trunc('hour', o.order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour_ts,
        SUM(oi.qty_sold)::DOUBLE PRECISION AS qty_sold
    FROM fact_order_items oi
    JOIN fact_orders o ON oi.order_id = o.order_id
    WHERE o.order_status <> 'cancelled'
    GROUP BY 1, 2, 3
),
snapshot_stream AS (
    SELECT
        f.store_id,
        f.sku_id,
        f.snapshot_ts,
        sk.category,
        (f.on_hand_qty = 0) AS is_oos,
        COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION) AS qty_sold,
        LAG(f.on_hand_qty = 0) OVER (
            PARTITION BY f.store_id, f.sku_id
            ORDER BY f.snapshot_ts
        ) AS prev_is_oos,
        -- O(1) moving average over trailing 6 operating hours
        AVG(COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION)) OVER (
            PARTITION BY f.store_id, f.sku_id
            ORDER BY f.snapshot_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS pre_6h_avg_vel,
        COUNT(*) OVER (
            PARTITION BY f.store_id, f.sku_id
            ORDER BY f.snapshot_ts
            ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING
        ) AS pre_6h_cnt,
        -- O(1) moving-sum components for exact trailing 28-day (448 op-hr) in-stock mean & sample std
        SUM(
            CASE
                WHEN f.on_hand_qty > 0 THEN COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION)
                ELSE 0.0::DOUBLE PRECISION
            END
        ) OVER (
            PARTITION BY f.store_id, f.sku_id
            ORDER BY f.snapshot_ts
            ROWS BETWEEN 448 PRECEDING AND 1 PRECEDING
        ) AS sum_28d_x,
        SUM(
            CASE
                WHEN f.on_hand_qty > 0 THEN POWER(COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION), 2)
                ELSE 0.0::DOUBLE PRECISION
            END
        ) OVER (
            PARTITION BY f.store_id, f.sku_id
            ORDER BY f.snapshot_ts
            ROWS BETWEEN 448 PRECEDING AND 1 PRECEDING
        ) AS sum_28d_x2,
        COUNT(CASE WHEN f.on_hand_qty > 0 THEN 1 END) OVER (
            PARTITION BY f.store_id, f.sku_id
            ORDER BY f.snapshot_ts
            ROWS BETWEEN 448 PRECEDING AND 1 PRECEDING
        ) AS trailing_28d_instock_cnt
    FROM fact_inventory_snapshots f
    JOIN calendar_spine cs
        ON cs.store_id = f.store_id
       AND cs.slot_ts = f.snapshot_ts
    JOIN dim_skus sk ON sk.sku_id = f.sku_id
    LEFT JOIN hourly_sales hs
        ON hs.store_id = f.store_id
       AND hs.sku_id = f.sku_id
       AND hs.hour_ts = f.snapshot_ts
),
oos_island_markers AS (
    SELECT
        store_id,
        sku_id,
        snapshot_ts,
        category,
        is_oos,
        prev_is_oos,
        pre_6h_avg_vel,
        pre_6h_cnt,
        trailing_28d_instock_cnt,
        CASE
            WHEN trailing_28d_instock_cnt > 0 THEN sum_28d_x / trailing_28d_instock_cnt
            ELSE 0.0::DOUBLE PRECISION
        END AS trailing_28d_mean,
        CASE
            WHEN trailing_28d_instock_cnt > 1 THEN SQRT(
                GREATEST(
                    0.0::DOUBLE PRECISION,
                    (sum_28d_x2 - (sum_28d_x * sum_28d_x) / trailing_28d_instock_cnt)
                    / (trailing_28d_instock_cnt - 1)
                )
            )
            ELSE 0.0::DOUBLE PRECISION
        END AS trailing_28d_std,
        CASE
            WHEN is_oos AND COALESCE(prev_is_oos, FALSE) = FALSE THEN 1
            ELSE 0
        END AS is_new_island,
        SUM(
            CASE
                WHEN is_oos AND COALESCE(prev_is_oos, FALSE) = FALSE THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY store_id, sku_id
            ORDER BY snapshot_ts
        ) AS island_seq
    FROM snapshot_stream
),
episodes_agg AS (
    SELECT
        store_id,
        sku_id,
        island_seq,
        MIN(snapshot_ts) AS episode_start_ts,
        MAX(snapshot_ts) AS episode_end_ts,
        COUNT(*)::INTEGER AS duration_hrs,
        SUM(
            CASE
                WHEN category IN ('Dairy & Eggs', 'Fresh Produce', 'Bakery')
                     AND EXTRACT(HOUR FROM snapshot_ts AT TIME ZONE 'UTC') BETWEEN 7 AND 10 THEN 1
                WHEN category IN ('Snacks & Beverages', 'Staples', 'Personal Care')
                     AND EXTRACT(HOUR FROM snapshot_ts AT TIME ZONE 'UTC') BETWEEN 18 AND 21 THEN 1
                ELSE 0
            END
        )::INTEGER AS peak_hours_impacted,
        MAX(CASE WHEN is_new_island = 1 THEN pre_6h_avg_vel END) AS pre_6h_avg_vel,
        MAX(CASE WHEN is_new_island = 1 THEN pre_6h_cnt END) AS pre_6h_cnt,
        MAX(CASE WHEN is_new_island = 1 THEN trailing_28d_mean END) AS trailing_28d_mean,
        MAX(CASE WHEN is_new_island = 1 THEN trailing_28d_std END) AS trailing_28d_std,
        MAX(CASE WHEN is_new_island = 1 THEN trailing_28d_instock_cnt END) AS trailing_28d_instock_cnt
    FROM oos_island_markers
    WHERE is_oos
    GROUP BY store_id, sku_id, island_seq
)
SELECT
    ROW_NUMBER() OVER (ORDER BY ep.store_id, ep.sku_id, ep.episode_start_ts)::BIGINT AS episode_id,
    ep.store_id,
    st.store_code,
    st.zone_archetype,
    ep.sku_id,
    sk.sku_code,
    sk.category,
    sk.supplier_id,
    sup.supplier_name,
    sk.is_anchor_sku,
    ep.episode_start_ts,
    ep.episode_end_ts,
    ep.duration_hrs,
    ep.peak_hours_impacted,
    CASE
        WHEN EXISTS (
            SELECT 1
            FROM fact_replenishment_orders po
            CROSS JOIN bounds b
            WHERE po.store_id = ep.store_id
              AND po.sku_id = ep.sku_id
              AND po.po_created_ts <= ep.episode_start_ts
              AND (po.actual_arrival_ts IS NULL OR po.actual_arrival_ts >= ep.episode_start_ts)
              AND COALESCE(po.actual_arrival_ts, b.max_snapshot_ts + INTERVAL '1 hour') > po.expected_arrival_ts
        ) THEN 'Supplier Delay'
        WHEN ep.pre_6h_cnt >= 3
             AND ep.trailing_28d_instock_cnt >= 16
             AND ep.pre_6h_avg_vel > (
                 COALESCE(ep.trailing_28d_mean, 0.0)
                 + 2.0 * GREATEST(COALESCE(ep.trailing_28d_std, 0.0), 0.25)
             ) THEN 'Demand Shock'
        ELSE 'Static ROP Failure'
    END AS root_cause
FROM episodes_agg ep
JOIN dim_dark_stores st ON ep.store_id = st.store_id
JOIN dim_skus sk ON ep.sku_id = sk.sku_id
JOIN dim_suppliers sup ON sk.supplier_id = sup.supplier_id;
