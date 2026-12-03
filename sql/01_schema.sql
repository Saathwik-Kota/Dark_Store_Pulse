-- DarkStore Pulse relational schema (minimal indexes: PKs only for Phase 2 EXPLAIN benchmark)

DROP MATERIALIZED VIEW IF EXISTS mv_store_daily_kpis CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_working_capital_spoilage CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_abc_xyz_matrix CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_sql_lost_demand_hourly CASCADE;
DROP MATERIALIZED VIEW IF EXISTS mv_stockout_episodes CASCADE;

DROP TABLE IF EXISTS _ground_truth_latent_demand CASCADE;
DROP TABLE IF EXISTS fact_counterfactual_estimates CASCADE;
DROP TABLE IF EXISTS fact_oos_app_events CASCADE;
DROP TABLE IF EXISTS fact_replenishment_orders CASCADE;
DROP TABLE IF EXISTS fact_inventory_snapshots CASCADE;
DROP TABLE IF EXISTS fact_order_items CASCADE;
DROP TABLE IF EXISTS fact_orders CASCADE;
DROP TABLE IF EXISTS dim_skus CASCADE;
DROP TABLE IF EXISTS dim_suppliers CASCADE;
DROP TABLE IF EXISTS dim_dark_stores CASCADE;

CREATE TABLE dim_dark_stores (
    store_id INTEGER PRIMARY KEY,
    store_code VARCHAR(16) NOT NULL UNIQUE,
    store_name VARCHAR(100) NOT NULL,
    zone_archetype VARCHAR(40) NOT NULL CHECK (
        zone_archetype IN (
            'High-Density Residential',
            'Tech/Office Corridor',
            'Transit/Student Hub'
        )
    ),
    city_cluster VARCHAR(40) NOT NULL,
    rack_capacity_units INTEGER NOT NULL CHECK (rack_capacity_units > 0),
    cold_storage_cap INTEGER NOT NULL CHECK (
        cold_storage_cap > 0 AND cold_storage_cap <= rack_capacity_units
    ),
    opening_hr SMALLINT NOT NULL CHECK (opening_hr BETWEEN 0 AND 23),
    closing_hr SMALLINT NOT NULL CHECK (
        closing_hr BETWEEN 1 AND 24 AND closing_hr > opening_hr
    )
);

CREATE TABLE dim_suppliers (
    supplier_id INTEGER PRIMARY KEY,
    supplier_name VARCHAR(100) NOT NULL UNIQUE,
    primary_category VARCHAR(40) NOT NULL,
    promised_lead_time_hrs NUMERIC(6, 2) NOT NULL CHECK (promised_lead_time_hrs > 0),
    moq_units INTEGER NOT NULL CHECK (moq_units >= 1),
    reliability_tier VARCHAR(20) NOT NULL CHECK (
        reliability_tier IN ('Tier-1', 'Tier-2', 'Tier-3')
    )
);

CREATE TABLE dim_skus (
    sku_id INTEGER PRIMARY KEY,
    sku_code VARCHAR(20) NOT NULL UNIQUE,
    sku_name VARCHAR(120) NOT NULL,
    category VARCHAR(40) NOT NULL CHECK (
        category IN (
            'Dairy & Eggs',
            'Fresh Produce',
            'Bakery',
            'Snacks & Beverages',
            'Staples',
            'Personal Care'
        )
    ),
    sub_category VARCHAR(50) NOT NULL,
    brand VARCHAR(50) NOT NULL,
    is_anchor_sku BOOLEAN NOT NULL DEFAULT FALSE,
    unit_price NUMERIC(10, 2) NOT NULL CHECK (unit_price > 0),
    unit_cost NUMERIC(10, 2) NOT NULL CHECK (unit_cost > 0 AND unit_cost < unit_price),
    shelf_life_hrs INTEGER NOT NULL CHECK (shelf_life_hrs > 0),
    storage_type VARCHAR(20) NOT NULL CHECK (
        storage_type IN ('Ambient', 'Chilled', 'Frozen')
    ),
    supplier_id INTEGER NOT NULL REFERENCES dim_suppliers(supplier_id),
    baseline_rop INTEGER NOT NULL CHECK (baseline_rop >= 0),
    baseline_order_qty INTEGER NOT NULL CHECK (baseline_order_qty > 0)
);

CREATE TABLE fact_orders (
    order_id BIGINT PRIMARY KEY,
    store_id INTEGER NOT NULL REFERENCES dim_dark_stores(store_id),
    customer_id BIGINT NOT NULL,
    order_ts TIMESTAMPTZ NOT NULL,
    order_status VARCHAR(20) NOT NULL CHECK (
        order_status IN ('delivered', 'partial_oos', 'cancelled')
    ),
    basket_total NUMERIC(10, 2) NOT NULL CHECK (basket_total >= 0)
);

CREATE TABLE fact_order_items (
    order_item_id BIGINT PRIMARY KEY,
    order_id BIGINT NOT NULL REFERENCES fact_orders(order_id),
    sku_id INTEGER NOT NULL REFERENCES dim_skus(sku_id),
    qty_sold INTEGER NOT NULL CHECK (qty_sold > 0),
    unit_price_paid NUMERIC(10, 2) NOT NULL CHECK (unit_price_paid > 0),
    discount_amt NUMERIC(10, 2) NOT NULL DEFAULT 0 CHECK (discount_amt >= 0)
);

CREATE TABLE fact_inventory_snapshots (
    snapshot_id BIGINT PRIMARY KEY,
    store_id INTEGER NOT NULL REFERENCES dim_dark_stores(store_id),
    sku_id INTEGER NOT NULL REFERENCES dim_skus(sku_id),
    snapshot_ts TIMESTAMPTZ NOT NULL,
    on_hand_qty INTEGER NOT NULL CHECK (on_hand_qty >= 0),
    expired_qty_written_off INTEGER NOT NULL DEFAULT 0 CHECK (expired_qty_written_off >= 0)
);

CREATE TABLE fact_replenishment_orders (
    po_id BIGINT PRIMARY KEY,
    store_id INTEGER NOT NULL REFERENCES dim_dark_stores(store_id),
    sku_id INTEGER NOT NULL REFERENCES dim_skus(sku_id),
    po_created_ts TIMESTAMPTZ NOT NULL,
    expected_arrival_ts TIMESTAMPTZ NOT NULL CHECK (expected_arrival_ts > po_created_ts),
    actual_arrival_ts TIMESTAMPTZ CHECK (
        actual_arrival_ts IS NULL OR actual_arrival_ts >= po_created_ts
    ),
    qty_ordered INTEGER NOT NULL CHECK (qty_ordered > 0),
    qty_received INTEGER NOT NULL DEFAULT 0 CHECK (qty_received >= 0)
);

CREATE TABLE fact_oos_app_events (
    event_id BIGINT PRIMARY KEY,
    store_id INTEGER NOT NULL REFERENCES dim_dark_stores(store_id),
    sku_id INTEGER NOT NULL REFERENCES dim_skus(sku_id),
    customer_id BIGINT NOT NULL,
    event_ts TIMESTAMPTZ NOT NULL,
    event_type VARCHAR(24) NOT NULL CHECK (
        event_type IN ('viewed_oos', 'substituted', 'session_abandoned')
    ),
    substituted_sku_id INTEGER REFERENCES dim_skus(sku_id),
    CHECK (
        (
            event_type = 'substituted'
            AND substituted_sku_id IS NOT NULL
            AND substituted_sku_id <> sku_id
        )
        OR (
            event_type <> 'substituted'
            AND substituted_sku_id IS NULL
        )
    )
);

CREATE TABLE _ground_truth_latent_demand (
    store_id INTEGER NOT NULL,
    sku_id INTEGER NOT NULL,
    snapshot_ts TIMESTAMPTZ NOT NULL,
    true_latent_demand INTEGER NOT NULL CHECK (true_latent_demand >= 0),
    true_lost_units INTEGER NOT NULL CHECK (true_lost_units >= 0),
    is_rain_surge BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (store_id, sku_id, snapshot_ts)
);
