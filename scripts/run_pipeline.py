from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_generator.loader import fetch_db_table_counts, load_dataset_to_postgres  # noqa: E402
from src.data_generator.simulator import simulate_operations  # noqa: E402
from src.db import execute_sql_file, get_connection, vacuum_analyze, verify_connection  # noqa: E402
from src.modeling.counterfactual_glm import run_counterfactual_glm  # noqa: E402
from src.modeling.ground_truth_validation import validate_against_ground_truth  # noqa: E402
from src.modeling.substitution_and_halo import analyze_substitution_and_halo  # noqa: E402
from src.optimization.replay_simulator import run_policy_replay  # noqa: E402

SQL_DIR = ROOT_DIR / "sql"
REPORTS_DIR = ROOT_DIR / "reports"

_BENCHMARK_INDEX_NAMES = [
    "idx_inv_store_sku_ts",
    "idx_inv_oos_partial",
    "idx_orders_store_ts",
    "idx_order_items_order_sku",
    "idx_po_store_sku_ts",
    "idx_app_events_store_sku_ts",
]

_BENCHMARK_QUERIES: list[tuple[str, str, str]] = [
    (
        "gaps_and_islands_oos_partial",
        "Gaps-and-Islands Stockout Episode Extraction (Store 1 OOS Slice)",
        """
        WITH oos_rows AS (
            SELECT
                store_id,
                sku_id,
                snapshot_ts,
                LAG(snapshot_ts) OVER (
                    PARTITION BY store_id, sku_id
                    ORDER BY snapshot_ts
                ) AS prev_ts
            FROM fact_inventory_snapshots
            WHERE on_hand_qty = 0
              AND store_id = 1
        ),
        islands AS (
            SELECT
                store_id,
                sku_id,
                snapshot_ts,
                SUM(
                    CASE
                        WHEN prev_ts IS NULL
                             OR (snapshot_ts - prev_ts) > INTERVAL '10 hours' THEN 1
                        ELSE 0
                    END
                ) OVER (
                    PARTITION BY store_id, sku_id
                    ORDER BY snapshot_ts
                ) AS ep_id
            FROM oos_rows
        )
        SELECT store_id, sku_id, ep_id, MIN(snapshot_ts) AS start_ts, MAX(snapshot_ts) AS end_ts, COUNT(*) AS hrs
        FROM islands
        GROUP BY store_id, sku_id, ep_id
        """,
    ),
    (
        "gaps_and_islands_full_stream",
        "Full Store-SKU Ordered Gaps-and-Islands Transition Scan (Stores 1-2)",
        """
        WITH flagged AS (
            SELECT
                store_id,
                sku_id,
                snapshot_ts,
                on_hand_qty,
                LAG(on_hand_qty = 0) OVER (
                    PARTITION BY store_id, sku_id
                    ORDER BY snapshot_ts
                ) AS prev_oos
            FROM fact_inventory_snapshots
            WHERE store_id IN (1, 2)
        )
        SELECT COUNT(*) AS episode_starts
        FROM flagged
        WHERE on_hand_qty = 0 AND COALESCE(prev_oos, FALSE) = FALSE
        """,
    ),
    (
        "rolling_seasonal_baseline_join",
        "Rolling 4-Week Seasonal Baseline & Sales Join (Store 1, 14-Day Window)",
        """
        WITH hr_sales AS (
            SELECT
                o.store_id,
                oi.sku_id,
                date_trunc('hour', o.order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hr_ts,
                SUM(oi.qty_sold) AS qty_sold
            FROM fact_orders o
            JOIN fact_order_items oi ON oi.order_id = o.order_id
            WHERE o.store_id = 1
              AND o.order_status <> 'cancelled'
              AND o.order_ts >= TIMESTAMPTZ '2026-01-01 06:00:00+00'
              AND o.order_ts < TIMESTAMPTZ '2026-01-15 06:00:00+00'
            GROUP BY 1, 2, 3
        )
        SELECT
            f.store_id,
            f.sku_id,
            f.snapshot_ts,
            AVG(CASE WHEN f.on_hand_qty > 0 THEN COALESCE(hs.qty_sold, 0) END) OVER (
                PARTITION BY f.store_id, f.sku_id, EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')
                ORDER BY f.snapshot_ts
                ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
            ) AS rolling_avg_qty
        FROM fact_inventory_snapshots f
        LEFT JOIN hr_sales hs
            ON hs.store_id = f.store_id
           AND hs.sku_id = f.sku_id
           AND hs.hr_ts = f.snapshot_ts
        WHERE f.store_id = 1
          AND f.snapshot_ts >= TIMESTAMPTZ '2026-01-01 06:00:00+00'
          AND f.snapshot_ts < TIMESTAMPTZ '2026-01-15 06:00:00+00'
        """,
    ),
]


def _collect_plan_nodes(plan_node: dict, nodes: set[str] | None = None) -> set[str]:
    if nodes is None:
        nodes = set()
    node_type = plan_node.get("Node Type")
    if node_type:
        rel = plan_node.get("Relation Name")
        idx = plan_node.get("Index Name")
        label = f"{node_type}({idx or rel})" if (idx or rel) else str(node_type)
        nodes.add(label)
    for child in plan_node.get("Plans", []):
        _collect_plan_nodes(child, nodes)
    return nodes


def _explain_query(query_sql: str) -> dict:
    explain_sql = f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {query_sql}"
    with get_connection(autocommit=True) as conn:
        # Warm run once, then capture 2nd run so both Before & After compare warm-cache planning/buffers
        conn.execute(explain_sql).fetchone()
        row = conn.execute(explain_sql).fetchone()
    payload = row[0][0]
    plan = payload["Plan"]
    return {
        "execution_time_ms": round(float(payload["Execution Time"]), 3),
        "planning_time_ms": round(float(payload["Planning Time"]), 3),
        "shared_hit_blocks": int(plan.get("Shared Hit Blocks", 0)),
        "shared_read_blocks": int(plan.get("Shared Read Blocks", 0)),
        "total_buffer_blocks": int(plan.get("Shared Hit Blocks", 0))
        + int(plan.get("Shared Read Blocks", 0)),
        "actual_rows": int(plan.get("Actual Rows", 0)),
        "scan_nodes": sorted(_collect_plan_nodes(plan)),
    }


def _run_index_benchmark() -> dict:
    print("[Phase 2] Dropping secondary indexes (if any) for clean BEFORE benchmark...")
    with get_connection(autocommit=True) as conn:
        for idx_name in _BENCHMARK_INDEX_NAMES:
            conn.execute(f"DROP INDEX IF EXISTS {idx_name};")
    vacuum_analyze()

    before_results: dict[str, dict] = {}
    for q_key, q_label, q_sql in _BENCHMARK_QUERIES:
        metrics = _explain_query(q_sql)
        before_results[q_key] = {"label": q_label, **metrics}
        print(
            f"[Phase 2] BEFORE {q_key}: {metrics['execution_time_ms']} ms, "
            f"buffers={metrics['total_buffer_blocks']}, nodes={metrics['scan_nodes']}"
        )

    print("[Phase 2] Applying sql/05_indexes_and_benchmarks.sql and running VACUUM ANALYZE...")
    execute_sql_file(SQL_DIR / "05_indexes_and_benchmarks.sql")
    vacuum_analyze()

    after_results: dict[str, dict] = {}
    comparisons: list[dict] = []
    for q_key, q_label, q_sql in _BENCHMARK_QUERIES:
        metrics = _explain_query(q_sql)
        after_results[q_key] = {"label": q_label, **metrics}
        b = before_results[q_key]
        speedup = round(b["execution_time_ms"] / max(metrics["execution_time_ms"], 0.001), 2)
        buf_b = b["total_buffer_blocks"]
        buf_a = metrics["total_buffer_blocks"]
        buf_reduction_pct = round(100.0 * (buf_b - buf_a) / max(buf_b, 1), 2)
        comparisons.append(
            {
                "query_key": q_key,
                "label": q_label,
                "before_ms": b["execution_time_ms"],
                "after_ms": metrics["execution_time_ms"],
                "speedup_x": speedup,
                "before_buffers": buf_b,
                "after_buffers": buf_a,
                "buffer_reduction_pct": buf_reduction_pct,
                "before_nodes": b["scan_nodes"],
                "after_nodes": metrics["scan_nodes"],
            }
        )
        print(
            f"[Phase 2] AFTER  {q_key}: {metrics['execution_time_ms']} ms "
            f"({speedup}x faster), buffers={buf_a} ({buf_reduction_pct}% reduction), "
            f"nodes={metrics['scan_nodes']}"
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    benchmark_payload = {
        "comparisons": comparisons,
        "before": before_results,
        "after": after_results,
    }
    (REPORTS_DIR / "sql_benchmark_results.json").write_text(
        json.dumps(benchmark_payload, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# PostgreSQL Index Optimization Benchmark (`EXPLAIN (ANALYZE, BUFFERS)`)",
        "",
        "| Query Workload | Before (ms) | After (ms) | Speedup | Before Buffers | After Buffers | Buffer Reduction | Primary Plan Change |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparisons:
        before_str = ", ".join(row["before_nodes"][:3])
        after_str = ", ".join(row["after_nodes"][:3])
        md_lines.append(
            f"| {row['label']} | {row['before_ms']:.2f} | {row['after_ms']:.2f} | "
            f"**{row['speedup_x']}x** | {row['before_buffers']:,} | {row['after_buffers']:,} | "
            f"{row['buffer_reduction_pct']:.1f}% | `{before_str}` -> `{after_str}` |"
        )
    (REPORTS_DIR / "sql_benchmark_results.md").write_text(
        "\n".join(md_lines) + "\n",
        encoding="utf-8",
    )
    return benchmark_payload


def run_phase1(mode: str, seed: int, skip_db: bool = False) -> dict:
    pg_version = ""
    if not skip_db:
        pg_version = verify_connection()
        print(f"[Phase 1] Connected to PostgreSQL: {pg_version}")

    t0 = time.perf_counter()
    print(f"[Phase 1] Running simulation (mode={mode}, seed={seed})...")
    dataset = simulate_operations(mode=mode, seed=seed)
    sim_elapsed = round(time.perf_counter() - t0, 2)
    print(f"[Phase 1] Simulation complete in {sim_elapsed}s: {json.dumps(dataset.summary_stats)}")

    result: dict = {
        "simulation_seconds": sim_elapsed,
        "summary_stats": dataset.summary_stats,
    }

    if not skip_db:
        load_stats = load_dataset_to_postgres(dataset)
        db_counts = fetch_db_table_counts()
        result["load_stats"] = load_stats
        result["db_counts"] = db_counts
        print(f"[Phase 1] Bulk COPY load complete: {json.dumps(load_stats)}")
        print(f"[Phase 1] Verified DB row counts: {json.dumps(db_counts)}")

    return result


def run_phase2() -> dict:
    pg_version = verify_connection()
    print(f"[Phase 2] Connected to PostgreSQL: {pg_version}")

    # Capture authentic Before-vs-After EXPLAIN ANALYZE on raw tables first, then build MVs cleanly
    benchmark_payload = _run_index_benchmark()

    for sql_file in [
        "02_data_quality_audit.sql",
        "03_stockout_episodes.sql",
        "04_lost_demand_and_abc_xyz.sql",
    ]:
        t0 = time.perf_counter()
        print(f"[Phase 2] Executing sql/{sql_file}...", flush=True)
        with get_connection(autocommit=False) as conn:
            conn.execute("SET LOCAL work_mem = '128MB';")
            execute_sql_file(SQL_DIR / sql_file, conn=conn)
        print(f"[Phase 2] Completed sql/{sql_file} in {round(time.perf_counter() - t0, 2)}s", flush=True)

    with get_connection(autocommit=True) as conn:
        dq_rows = conn.execute(
            "SELECT check_name, violation_count, status, details FROM dq_audit_results ORDER BY check_id;"
        ).fetchall()
        mv_counts = {
            mv: int(conn.execute(f"SELECT COUNT(*) FROM {mv};").fetchone()[0])
            for mv in [
                "mv_osa_summary",
                "mv_stockout_episodes",
                "mv_sql_lost_demand_hourly",
                "mv_abc_xyz_matrix",
                "mv_working_capital_spoilage",
                "mv_store_daily_kpis",
            ]
        }
        rc_rows = conn.execute(
            """
            SELECT root_cause, COUNT(*), SUM(duration_hrs), SUM(peak_hours_impacted)
            FROM mv_stockout_episodes
            GROUP BY root_cause
            ORDER BY COUNT(*) DESC;
            """
        ).fetchall()
        abc_rows = conn.execute(
            """
            SELECT abc_xyz_segment, COUNT(*), ROUND(SUM(avg_inventory_capital), 2),
                   ROUND(SUM(spoilage_cost), 2), ROUND(SUM(sql_lost_revenue), 2)
            FROM mv_working_capital_spoilage
            GROUP BY abc_xyz_segment
            ORDER BY abc_xyz_segment;
            """
        ).fetchall()

    summary = {
        "dq_audit": [
            {"check_name": r[0], "violations": int(r[1]), "status": r[2], "details": r[3]}
            for r in dq_rows
        ],
        "materialized_view_counts": mv_counts,
        "root_cause_breakdown": [
            {
                "root_cause": r[0],
                "episodes": int(r[1]),
                "duration_hrs": int(r[2]),
                "peak_hours_impacted": int(r[3]),
            }
            for r in rc_rows
        ],
        "abc_xyz_summary": [
            {
                "segment": r[0],
                "store_sku_count": int(r[1]),
                "avg_inventory_capital": float(r[2]),
                "spoilage_cost": float(r[3]),
                "sql_lost_revenue": float(r[4]),
            }
            for r in abc_rows
        ],
        "benchmark": benchmark_payload["comparisons"],
    }
    print(f"[Phase 2] Summary: {json.dumps(summary, indent=2)}")
    return summary


def run_phase3(seed: int = 42, n_bootstrap: int = 1000) -> dict:
    pg_version = verify_connection()
    print(f"[Phase 3] Connected to PostgreSQL: {pg_version}", flush=True)

    t0 = time.perf_counter()
    print(f"[Phase 3] Fitting per-category Negative Binomial GLMs (B={n_bootstrap} bootstrap)...", flush=True)
    glm_result = run_counterfactual_glm(n_bootstrap=n_bootstrap, seed=seed)
    print(f"[Phase 3] GLM & bootstrap finished in {round(time.perf_counter() - t0, 2)}s", flush=True)

    t1 = time.perf_counter()
    print("[Phase 3] Estimating substitution offsets & Anchor-SKU Halo tests...", flush=True)
    sub_halo = analyze_substitution_and_halo(glm_result, seed=seed)
    print(f"[Phase 3] Substitution & Halo analysis finished in {round(time.perf_counter() - t1, 2)}s", flush=True)

    t2 = time.perf_counter()
    print("[Phase 3] Validating against isolated ground truth & persisting estimates...", flush=True)
    results = validate_against_ground_truth(glm_result, sub_halo)
    print(f"[Phase 3] Ground-truth benchmark & persistence finished in {round(time.perf_counter() - t2, 2)}s", flush=True)
    print(f"[Phase 3] Summary: {json.dumps(results, indent=2)}", flush=True)
    return results


def run_phase4(seed: int = 42) -> dict:
    pg_version = verify_connection()
    print(f"[Phase 4] Connected to PostgreSQL: {pg_version}", flush=True)

    t0 = time.perf_counter()
    print("[Phase 4] Running 180-day counterfactual policy replay (Policy A vs B vs C)...", flush=True)
    replay_results = run_policy_replay(seed=seed)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[Phase 4] Policy replay completed in {elapsed}s", flush=True)
    print(
        f"[Phase 4] Policy Summaries: {json.dumps({k: v['summary'] for k, v in replay_results['policies'].items()}, indent=2)}",
        flush=True,
    )
    print(
        f"[Phase 4] Deltas vs Baseline: {json.dumps(replay_results['deltas_vs_baseline'], indent=2)}",
        flush=True,
    )
    return replay_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DarkStore Pulse cross-platform pipeline orchestrator."
    )
    parser.add_argument(
        "--mode",
        choices=["full", "test"],
        default="full",
        help="Execution scale: 'full' (180d, 10 stores, 150 SKUs) or 'test' (14d, 2 stores, 20 SKUs).",
    )
    parser.add_argument(
        "--step",
        choices=["phase1", "phase2", "phase3", "phase4", "all"],
        default="phase1",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Run in-memory simulation only without loading PostgreSQL.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.step in ("phase1", "all"):
        run_phase1(mode=args.mode, seed=args.seed, skip_db=args.skip_db)
    if args.step in ("phase2", "all") and not args.skip_db:
        run_phase2()
    if args.step in ("phase3", "all") and not args.skip_db:
        run_phase3(seed=args.seed)
    if args.step in ("phase4", "all") and not args.skip_db:
        run_phase4(seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
