from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator.loader import fetch_db_table_counts, load_dataset_to_postgres
from src.data_generator.simulator import simulate_operations
from src.db import get_connection, verify_connection


def test_simulation_test_mode_determinism_and_invariants() -> None:
    ds1 = simulate_operations(mode="test", seed=42)
    ds2 = simulate_operations(mode="test", seed=42)

    assert ds1.summary_stats == ds2.summary_stats
    assert len(ds1.catalog.stores) == 2
    assert len(ds1.catalog.skus) == 20
    assert len(ds1.inventory_snapshots) == 2 * 20 * 16 * 14
    assert len(ds1.ground_truth) == len(ds1.inventory_snapshots)

    # OOS rate must fall in realistic [6.0%, 10.0%] range
    oos_pct = float(ds1.summary_stats["overall_oos_rate_pct"])
    assert 6.0 <= oos_pct <= 10.0, f"Unexpected OOS rate {oos_pct}%"

    # Zero negative inventory, zero negative write-offs, positive unit margins
    assert (ds1.inventory_snapshots["on_hand_qty"] >= 0).all()
    assert (ds1.inventory_snapshots["expired_qty_written_off"] >= 0).all()
    assert (ds1.catalog.skus["unit_price"] > ds1.catalog.skus["unit_cost"]).all()

    # Exact unit conservation between order items and simulator sales counter
    assert int(ds1.order_items["qty_sold"].sum()) == int(ds1.summary_stats["total_units_sold"])

    # Verify basket totals match order item line totals
    line_totals = (
        ds1.order_items.assign(
            line_rev=lambda df: df["qty_sold"] * df["unit_price_paid"]
        )
        .groupby("order_id")["line_rev"]
        .sum()
    )
    non_cancelled = ds1.orders[ds1.orders["order_status"] != "cancelled"].set_index("order_id")
    diff = np.abs(non_cancelled["basket_total"] - line_totals.reindex(non_cancelled.index))
    assert float(diff.max()) < 0.05

    # Verify all 3 OOS app event types and substitution constraint
    ev_types = set(ds1.oos_app_events["event_type"].unique())
    assert {"viewed_oos", "substituted", "session_abandoned"}.issubset(ev_types)
    sub_rows = ds1.oos_app_events[ds1.oos_app_events["event_type"] == "substituted"]
    assert sub_rows["substituted_sku_id"].notna().all()
    assert (sub_rows["substituted_sku_id"] != sub_rows["sku_id"]).all()

    # Verify Flaw #1 (chronic supplier delays) and Flaw #3 (expiry write-offs)
    po = ds1.replenishment_orders.dropna(subset=["actual_arrival_ts"]).merge(
        ds1.catalog.skus[["sku_id", "supplier_id"]], on="sku_id"
    ).merge(
        ds1.catalog.suppliers[["supplier_id", "reliability_tier"]], on="supplier_id"
    )
    po["delay_hrs"] = (
        pd.to_datetime(po["actual_arrival_ts"]) - pd.to_datetime(po["expected_arrival_ts"])
    ).dt.total_seconds() / 3600.0
    t3_delay = po.loc[po["reliability_tier"] == "Tier-3", "delay_hrs"].mean()
    t1_delay = po.loc[po["reliability_tier"] == "Tier-1", "delay_hrs"].mean()
    assert t3_delay > 5.0
    assert t3_delay > t1_delay + 5.0
    assert int(ds1.summary_stats["total_expired_units"]) > 0


def test_postgres_copy_load_test_mode() -> None:
    try:
        verify_connection()
    except Exception as exc:  # pragma: no cover - skips cleanly if DB offline
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    ds = simulate_operations(mode="test", seed=42)
    tmp_schema = "test_phase1_copy"
    try:
        load_dataset_to_postgres(ds, target_schema=tmp_schema)
        counts = fetch_db_table_counts(target_schema=tmp_schema)

        assert counts["dim_dark_stores"] == 2
        assert counts["dim_skus"] == 20
        assert counts["fact_inventory_snapshots"] == 8960
        assert counts["_ground_truth_latent_demand"] == 8960
        assert counts["fact_orders"] == len(ds.orders)
        assert counts["fact_order_items"] == len(ds.order_items)

        with get_connection(autocommit=True) as conn:
            # Confirm Phase 1 keeps secondary indexes minimal (PK/UNIQUE only)
            idx_count = conn.execute(
                """
                SELECT COUNT(*)
                FROM pg_indexes
                WHERE schemaname = %s
                  AND tablename = 'fact_inventory_snapshots';
                """,
                (tmp_schema,),
            ).fetchone()[0]
            assert int(idx_count) == 1
    finally:
        with get_connection(autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {tmp_schema} CASCADE;")
