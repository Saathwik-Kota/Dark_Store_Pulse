-- Phase 2.4: Tuned Composite & Partial Indexes + Statistics Update

CREATE INDEX IF NOT EXISTS idx_inv_store_sku_ts
    ON fact_inventory_snapshots (store_id, sku_id, snapshot_ts)
    INCLUDE (on_hand_qty, expired_qty_written_off);

CREATE INDEX IF NOT EXISTS idx_inv_oos_partial
    ON fact_inventory_snapshots (store_id, sku_id, snapshot_ts)
    WHERE on_hand_qty = 0;

CREATE INDEX IF NOT EXISTS idx_orders_store_ts
    ON fact_orders (store_id, order_ts)
    INCLUDE (order_status, basket_total);

CREATE INDEX IF NOT EXISTS idx_order_items_order_sku
    ON fact_order_items (order_id, sku_id)
    INCLUDE (qty_sold, unit_price_paid);

CREATE INDEX IF NOT EXISTS idx_po_store_sku_ts
    ON fact_replenishment_orders (store_id, sku_id, po_created_ts, actual_arrival_ts);

CREATE INDEX IF NOT EXISTS idx_app_events_store_sku_ts
    ON fact_oos_app_events (store_id, sku_id, event_ts, event_type);

ANALYZE dim_dark_stores;
ANALYZE dim_suppliers;
ANALYZE dim_skus;
ANALYZE fact_orders;
ANALYZE fact_order_items;
ANALYZE fact_inventory_snapshots;
ANALYZE fact_replenishment_orders;
ANALYZE fact_oos_app_events;
