-- Phase 2.3: Tier-1 SQL Rolling Baseline, ABC-XYZ Matrix, Working Capital & Daily KPIs

DROP MATERIALIZED VIEW IF EXISTS mv_store_daily_kpis CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_working_capital_spoilage CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_abc_xyz_matrix CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_sql_lost_demand_hourly CASCADE;

-- 1. Tier-1 SQL Rolling Seasonal Lost-Demand Baseline (trailing 4-week same-DOW same-hour in-stock avg + store-day traffic multiplier)
CREATE MATERIALIZED VIEW mv_sql_lost_demand_hourly AS
WITH hourly_sales AS (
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
base_grid AS (
    SELECT
        f.store_id,
        f.sku_id,
        f.snapshot_ts,
        (f.snapshot_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        EXTRACT(DOW FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_dow,
        EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_hr,
        f.on_hand_qty,
        COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION) AS observed_qty_sold,
        sk.category,
        sk.is_anchor_sku,
        sk.unit_price::DOUBLE PRECISION AS unit_price,
        sk.unit_cost::DOUBLE PRECISION AS unit_cost
    FROM fact_inventory_snapshots f
    JOIN dim_skus sk ON f.sku_id = sk.sku_id
    LEFT JOIN hourly_sales hs
        ON hs.store_id = f.store_id
       AND hs.sku_id = f.sku_id
       AND hs.hour_ts = f.snapshot_ts
),
with_baselines AS (
    SELECT
        *,
        COALESCE(
            AVG(CASE WHEN on_hand_qty > 0 THEN observed_qty_sold END) OVER (
                PARTITION BY store_id, sku_id, utc_dow, utc_hr
                ORDER BY snapshot_ts
                ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
            ),
            AVG(CASE WHEN on_hand_qty > 0 THEN observed_qty_sold END) OVER (
                PARTITION BY store_id, sku_id, utc_hr
            ),
            AVG(CASE WHEN on_hand_qty > 0 THEN observed_qty_sold END) OVER (
                PARTITION BY store_id, sku_id
            ),
            0.0::DOUBLE PRECISION
        ) AS baseline_sku_hr_demand
    FROM base_grid
),
with_store_day_traffic AS (
    SELECT
        *,
        LEAST(
            2.5::DOUBLE PRECISION,
            GREATEST(
                0.5::DOUBLE PRECISION,
                COALESCE(
                    SUM(CASE WHEN on_hand_qty > 0 THEN observed_qty_sold ELSE 0.0::DOUBLE PRECISION END) OVER (
                        PARTITION BY store_id, kpi_date
                    )
                    / NULLIF(
                        SUM(CASE WHEN on_hand_qty > 0 THEN baseline_sku_hr_demand ELSE 0.0::DOUBLE PRECISION END) OVER (
                            PARTITION BY store_id, kpi_date
                        ),
                        0.0::DOUBLE PRECISION
                    ),
                    1.0::DOUBLE PRECISION
                )
            )
        ) AS store_day_traffic_multiplier
    FROM with_baselines
)
SELECT
    store_id,
    sku_id,
    snapshot_ts,
    kpi_date,
    category,
    is_anchor_sku,
    observed_qty_sold::INTEGER AS observed_qty_sold,
    ROUND(baseline_sku_hr_demand::numeric, 4) AS baseline_sku_hr_demand,
    ROUND(store_day_traffic_multiplier::numeric, 4) AS store_day_traffic_multiplier,
    ROUND((baseline_sku_hr_demand * store_day_traffic_multiplier)::numeric, 4) AS sql_expected_demand,
    ROUND(
        GREATEST(
            0.0,
            baseline_sku_hr_demand * store_day_traffic_multiplier - observed_qty_sold
        )::numeric,
        4
    ) AS sql_lost_units,
    ROUND(
        (
            GREATEST(
                0.0,
                baseline_sku_hr_demand * store_day_traffic_multiplier - observed_qty_sold
            ) * unit_price
        )::numeric,
        2
    ) AS sql_lost_revenue,
    ROUND(
        (
            GREATEST(
                0.0,
                baseline_sku_hr_demand * store_day_traffic_multiplier - observed_qty_sold
            ) * (unit_price - unit_cost)
        )::numeric,
        2
    ) AS sql_lost_margin
FROM with_store_day_traffic
WHERE on_hand_qty = 0;

-- 2. 9-Cell ABC-XYZ Matrix (Revenue share via SUM() OVER() + Uncensored Daily Demand CV)
CREATE MATERIALIZED VIEW mv_abc_xyz_matrix AS
WITH hourly_sales AS (
    SELECT
        o.store_id,
        oi.sku_id,
        date_trunc('hour', o.order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour_ts,
        SUM(oi.qty_sold)::NUMERIC AS qty_sold,
        SUM(oi.qty_sold * oi.unit_price_paid)::NUMERIC AS rev_sold
    FROM fact_order_items oi
    JOIN fact_orders o ON oi.order_id = o.order_id
    WHERE o.order_status <> 'cancelled'
    GROUP BY 1, 2, 3
),
daily_uncensored AS (
    SELECT
        f.store_id,
        f.sku_id,
        (f.snapshot_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        COUNT(*) FILTER (WHERE f.on_hand_qty > 0) AS instock_hrs,
        AVG(COALESCE(hs.qty_sold, 0.0)) FILTER (WHERE f.on_hand_qty > 0) * 16.0 AS est_daily_uncensored_units,
        SUM(COALESCE(hs.qty_sold, 0.0)) AS actual_daily_units,
        SUM(COALESCE(hs.rev_sold, 0.0)) AS actual_daily_rev
    FROM fact_inventory_snapshots f
    LEFT JOIN hourly_sales hs
        ON hs.store_id = f.store_id
       AND hs.sku_id = f.sku_id
       AND hs.hour_ts = f.snapshot_ts
    GROUP BY 1, 2, 3
),
store_sku_stats AS (
    SELECT
        du.store_id,
        du.sku_id,
        SUM(du.actual_daily_units)::BIGINT AS total_units_sold,
        ROUND(SUM(du.actual_daily_rev)::numeric, 2) AS total_revenue,
        COALESCE(
            AVG(du.est_daily_uncensored_units) FILTER (WHERE du.instock_hrs >= 8),
            AVG(du.est_daily_uncensored_units) FILTER (WHERE du.instock_hrs >= 1),
            0.0
        ) AS avg_daily_uncensored_units,
        COALESCE(
            STDDEV_SAMP(du.est_daily_uncensored_units) FILTER (WHERE du.instock_hrs >= 8),
            STDDEV_SAMP(du.est_daily_uncensored_units) FILTER (WHERE du.instock_hrs >= 1),
            0.0
        ) AS std_daily_uncensored_units
    FROM daily_uncensored du
    GROUP BY du.store_id, du.sku_id
),
with_shares AS (
    SELECT
        ss.*,
        COALESCE(
            ss.std_daily_uncensored_units / NULLIF(ss.avg_daily_uncensored_units, 0.0),
            0.0
        ) AS demand_cv,
        COALESCE(
            SUM(ss.total_revenue) OVER (
                PARTITION BY ss.store_id
                ORDER BY ss.total_revenue DESC, ss.sku_id ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) / NULLIF(SUM(ss.total_revenue) OVER (PARTITION BY ss.store_id), 0.0),
            0.0
        ) AS cum_rev_share_before,
        SUM(ss.total_revenue) OVER (
            PARTITION BY ss.store_id
            ORDER BY ss.total_revenue DESC, ss.sku_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) / NULLIF(SUM(ss.total_revenue) OVER (PARTITION BY ss.store_id), 0.0) AS cum_rev_share
    FROM store_sku_stats ss
)
SELECT
    ws.store_id,
    st.store_code,
    st.zone_archetype,
    ws.sku_id,
    sk.sku_code,
    sk.sku_name,
    sk.category,
    sk.is_anchor_sku,
    ws.total_units_sold,
    ws.total_revenue,
    ROUND(ws.avg_daily_uncensored_units::numeric, 3) AS avg_daily_uncensored_units,
    ROUND(ws.demand_cv::numeric, 4) AS demand_cv,
    ROUND((ws.cum_rev_share * 100.0)::numeric, 2) AS cum_revenue_pct,
    CASE
        WHEN ws.cum_rev_share_before < 0.80 THEN 'A'
        WHEN ws.cum_rev_share_before < 0.95 THEN 'B'
        ELSE 'C'
    END AS abc_class,
    CASE
        WHEN ws.demand_cv < 0.50 THEN 'X'
        WHEN ws.demand_cv <= 1.00 THEN 'Y'
        ELSE 'Z'
    END AS xyz_class,
    (
        CASE
            WHEN ws.cum_rev_share_before < 0.80 THEN 'A'
            WHEN ws.cum_rev_share_before < 0.95 THEN 'B'
            ELSE 'C'
        END
        || '-' ||
        CASE
            WHEN ws.demand_cv < 0.50 THEN 'X'
            WHEN ws.demand_cv <= 1.00 THEN 'Y'
            ELSE 'Z'
        END
    ) AS abc_xyz_segment
FROM with_shares ws
JOIN dim_dark_stores st ON ws.store_id = st.store_id
JOIN dim_skus sk ON ws.sku_id = sk.sku_id;

-- 3. Working Capital, Days of Inventory on Hand (DOH) & Perishable Spoilage Audit
CREATE MATERIALIZED VIEW mv_working_capital_spoilage AS
WITH inv_agg AS (
    SELECT
        store_id,
        sku_id,
        AVG(on_hand_qty)::NUMERIC AS avg_on_hand_units,
        SUM(expired_qty_written_off)::BIGINT AS total_expired_units
    FROM fact_inventory_snapshots
    GROUP BY store_id, sku_id
),
loss_agg AS (
    SELECT
        store_id,
        sku_id,
        SUM(sql_lost_units)::NUMERIC AS sql_lost_units,
        SUM(sql_lost_revenue)::NUMERIC AS sql_lost_revenue,
        SUM(sql_lost_margin)::NUMERIC AS sql_lost_margin
    FROM mv_sql_lost_demand_hourly
    GROUP BY store_id, sku_id
)
SELECT
    abc.store_id,
    abc.store_code,
    abc.zone_archetype,
    abc.sku_id,
    abc.sku_code,
    abc.sku_name,
    abc.category,
    sk.shelf_life_hrs,
    sk.unit_cost,
    sk.unit_price,
    abc.abc_class,
    abc.xyz_class,
    abc.abc_xyz_segment,
    abc.avg_daily_uncensored_units,
    ROUND(ia.avg_on_hand_units, 2) AS avg_on_hand_units,
    ROUND((ia.avg_on_hand_units * sk.unit_cost)::numeric, 2) AS avg_inventory_capital,
    ROUND((ia.avg_on_hand_units / NULLIF(abc.avg_daily_uncensored_units, 0.0))::numeric, 2) AS days_of_inventory_on_hand,
    ia.total_expired_units,
    ROUND((ia.total_expired_units * sk.unit_cost)::numeric, 2) AS spoilage_cost,
    ROUND(COALESCE(la.sql_lost_units, 0.0)::numeric, 2) AS sql_lost_units,
    ROUND(COALESCE(la.sql_lost_revenue, 0.0)::numeric, 2) AS sql_lost_revenue,
    ROUND(COALESCE(la.sql_lost_margin, 0.0)::numeric, 2) AS sql_lost_margin,
    (
        abc.abc_xyz_segment IN ('C-Z', 'C-Y')
        AND COALESCE(ia.avg_on_hand_units / NULLIF(abc.avg_daily_uncensored_units, 0.0), 999.0) > 21.0
    ) AS is_cz_excess_capital
FROM mv_abc_xyz_matrix abc
JOIN dim_skus sk ON abc.sku_id = sk.sku_id
JOIN inv_agg ia ON abc.store_id = ia.store_id AND abc.sku_id = ia.sku_id
LEFT JOIN loss_agg la ON abc.store_id = la.store_id AND abc.sku_id = la.sku_id;

-- 4. Store Daily KPI Serving View
CREATE MATERIALIZED VIEW mv_store_daily_kpis AS
WITH inv_daily AS (
    SELECT
        f.store_id,
        (f.snapshot_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        COUNT(*)::BIGINT AS total_sku_hours,
        SUM(CASE WHEN f.on_hand_qty = 0 THEN 1 ELSE 0 END)::BIGINT AS stockout_sku_hours,
        ROUND(100.0 * AVG(CASE WHEN f.on_hand_qty > 0 THEN 1.0 ELSE 0.0 END), 2) AS unweighted_osa_pct,
        SUM(f.expired_qty_written_off)::BIGINT AS expired_units,
        ROUND(SUM(f.expired_qty_written_off * sk.unit_cost)::numeric, 2) AS spoilage_cost
    FROM fact_inventory_snapshots f
    JOIN dim_skus sk ON f.sku_id = sk.sku_id
    GROUP BY 1, 2
),
orders_daily AS (
    SELECT
        store_id,
        (order_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        COUNT(*) FILTER (WHERE order_status <> 'cancelled')::BIGINT AS completed_orders,
        COUNT(*) FILTER (WHERE order_status = 'cancelled')::BIGINT AS cancelled_orders,
        ROUND(COALESCE(SUM(basket_total) FILTER (WHERE order_status <> 'cancelled'), 0.0)::numeric, 2) AS gross_revenue
    FROM fact_orders
    GROUP BY 1, 2
),
loss_daily AS (
    SELECT
        store_id,
        kpi_date,
        ROUND(SUM(sql_lost_units)::numeric, 2) AS sql_lost_units,
        ROUND(SUM(sql_lost_revenue)::numeric, 2) AS sql_lost_revenue
    FROM mv_sql_lost_demand_hourly
    GROUP BY 1, 2
),
events_daily AS (
    SELECT
        store_id,
        (event_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        COUNT(*)::BIGINT AS oos_app_events,
        COUNT(*) FILTER (WHERE event_type = 'substituted')::BIGINT AS substituted_events,
        COUNT(*) FILTER (WHERE event_type = 'session_abandoned')::BIGINT AS abandoned_events
    FROM fact_oos_app_events
    GROUP BY 1, 2
)
SELECT
    idly.store_id,
    st.store_code,
    st.store_name,
    st.zone_archetype,
    idly.kpi_date,
    COALESCE(od.completed_orders, 0) AS completed_orders,
    COALESCE(od.cancelled_orders, 0) AS cancelled_orders,
    COALESCE(od.gross_revenue, 0.00) AS gross_revenue,
    idly.total_sku_hours,
    idly.stockout_sku_hours,
    idly.unweighted_osa_pct,
    COALESCE(ld.sql_lost_units, 0.00) AS sql_lost_units,
    COALESCE(ld.sql_lost_revenue, 0.00) AS sql_lost_revenue,
    idly.expired_units,
    idly.spoilage_cost,
    COALESCE(ed.oos_app_events, 0) AS oos_app_events,
    COALESCE(ed.substituted_events, 0) AS substituted_events,
    COALESCE(ed.abandoned_events, 0) AS abandoned_events
FROM inv_daily idly
JOIN dim_dark_stores st ON idly.store_id = st.store_id
LEFT JOIN orders_daily od ON idly.store_id = od.store_id AND idly.kpi_date = od.kpi_date
LEFT JOIN loss_daily ld ON idly.store_id = ld.store_id AND idly.kpi_date = ld.kpi_date
LEFT JOIN events_daily ed ON idly.store_id = ed.store_id AND idly.kpi_date = ed.kpi_date;
