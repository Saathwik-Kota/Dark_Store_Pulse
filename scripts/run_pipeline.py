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
from src.db import verify_connection  # noqa: E402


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
        choices=["phase1", "all"],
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
