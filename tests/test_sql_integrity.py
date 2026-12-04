from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.db import get_connection, verify_connection

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _require_phase2_views() -> None:
    try:
        verify_connection()
    except Exception as exc:  # pragma: no cover - skips cleanly if DB offline
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    with get_connection(autocommit=True) as conn:
        exists = conn.execute(
            """
            SELECT COUNT(*)
            FROM pg_matviews
            WHERE schemaname = 'public'
              AND matviewname IN (
                  'mv_osa_summary',
                  'mv_stockout_episodes',
                  'mv_sql_lost_demand_hourly',
                  'mv_abc_xyz_matrix',
                  'mv_working_capital_spoilage',
                  'mv_store_daily_kpis'
              );
            """
        ).fetchone()[0]
    if int(exists) < 6:
        pytest.skip("Phase 2 materialized views not built yet.")


def test_data_quality_audit_zero_violations() -> None:
    _require_phase2_views()
    with get_connection(autocommit=True) as conn:
        rows = conn.execute(
            "SELECT check_name, violation_count, status FROM dq_audit_results;"
        ).fetchall()
    assert len(rows) == 6
    for check_name, violations, status in rows:
        assert int(violations) == 0, f"DQ check {check_name} had {violations} violations"
        assert status == "PASS"


def test_materialized_views_populated_and_consistent() -> None:
    _require_phase2_views()
    with get_connection(autocommit=True) as conn:
        for mv in [
            "mv_osa_summary",
            "mv_stockout_episodes",
            "mv_sql_lost_demand_hourly",
            "mv_abc_xyz_matrix",
            "mv_working_capital_spoilage",
            "mv_store_daily_kpis",
        ]:
            cnt = int(conn.execute(f"SELECT COUNT(*) FROM {mv};").fetchone()[0])
            assert cnt > 0, f"Materialized view {mv} is empty"

        # Stockout episodes: positive duration, valid root causes
        bad_ep = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM mv_stockout_episodes
                WHERE duration_hrs <= 0
                   OR episode_end_ts < episode_start_ts
                   OR root_cause NOT IN ('Supplier Delay', 'Demand Shock', 'Static ROP Failure');
                """
            ).fetchone()[0]
        )
        assert bad_ep == 0

        root_causes = {
            r[0]
            for r in conn.execute("SELECT DISTINCT root_cause FROM mv_stockout_episodes;").fetchall()
        }
        assert "Supplier Delay" in root_causes
        assert "Static ROP Failure" in root_causes

        # SQL lost demand non-negative and matches OOS snapshot count
        bad_loss = int(
            conn.execute(
                "SELECT COUNT(*) FROM mv_sql_lost_demand_hourly WHERE sql_lost_units < 0 OR sql_lost_revenue < 0;"
            ).fetchone()[0]
        )
        assert bad_loss == 0

        mv_oos_cnt = int(conn.execute("SELECT COUNT(*) FROM mv_sql_lost_demand_hourly;").fetchone()[0])
        snap_oos_cnt = int(
            conn.execute("SELECT COUNT(*) FROM fact_inventory_snapshots WHERE on_hand_qty = 0;").fetchone()[0]
        )
        assert mv_oos_cnt == snap_oos_cnt

        # ABC-XYZ validity
        bad_abc = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM mv_abc_xyz_matrix
                WHERE abc_class NOT IN ('A', 'B', 'C')
                   OR xyz_class NOT IN ('X', 'Y', 'Z')
                   OR demand_cv < 0;
                """
            ).fetchone()[0]
        )
        assert bad_abc == 0


def test_tuned_indexes_exist_and_benchmark_recorded() -> None:
    _require_phase2_views()
    expected_indexes = {
        "idx_inv_store_sku_ts",
        "idx_inv_oos_partial",
        "idx_orders_store_ts",
        "idx_order_items_order_sku",
        "idx_po_store_sku_ts",
        "idx_app_events_store_sku_ts",
    }
    with get_connection(autocommit=True) as conn:
        present = {
            r[0]
            for r in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = 'public';"
            ).fetchall()
        }
        snap_cnt = int(
            conn.execute("SELECT COUNT(*) FROM fact_inventory_snapshots;").fetchone()[0]
        )
    assert expected_indexes.issubset(present)

    bench_json = REPORTS_DIR / "sql_benchmark_results.json"
    if bench_json.exists():
        payload = json.loads(bench_json.read_text(encoding="utf-8"))
        assert len(payload["comparisons"]) >= 2
        for comp in payload["comparisons"]:
            assert comp["before_ms"] > 0 and comp["after_ms"] > 0
            if snap_cnt > 100_000:
                assert comp["speedup_x"] > 1.0, f"Expected index speedup on {comp['query_key']}"
