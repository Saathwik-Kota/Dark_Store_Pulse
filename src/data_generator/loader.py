from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

from src.data_generator.simulator import SimulatedDataset
from src.db import ROOT_DIR, execute_sql_file, get_connection

SCHEMA_SQL_PATH = ROOT_DIR / "sql" / "01_schema.sql"


def _copy_dataframe(
    conn: psycopg.Connection,
    table_name: str,
    df: pd.DataFrame,
    chunk_size: int = 250_000,
) -> int:
    """Bulk-load a DataFrame into PostgreSQL via COPY FROM STDIN (CSV)."""
    if df.empty:
        return 0

    cols = ", ".join(df.columns)
    copy_sql = f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '')"
    total_rows = len(df)

    with conn.cursor() as cur:
        with cur.copy(copy_sql) as copy:
            for start in range(0, total_rows, chunk_size):
                chunk = df.iloc[start : start + chunk_size]
                buf = io.StringIO()
                chunk.to_csv(buf, index=False, header=False, na_rep="")
                copy.write(buf.getvalue().encode("utf-8"))
    return total_rows


def load_dataset_to_postgres(
    dataset: SimulatedDataset,
    schema_path: Path = SCHEMA_SQL_PATH,
    target_schema: str | None = None,
) -> dict[str, float | int]:
    """Reset schema and bulk-load all simulated tables using PostgreSQL COPY."""
    t0 = time.perf_counter()

    tables_in_order: list[tuple[str, pd.DataFrame]] = [
        ("dim_dark_stores", dataset.catalog.stores),
        ("dim_suppliers", dataset.catalog.suppliers),
        ("dim_skus", dataset.catalog.skus),
        ("fact_orders", dataset.orders),
        ("fact_order_items", dataset.order_items),
        ("fact_inventory_snapshots", dataset.inventory_snapshots),
        ("fact_replenishment_orders", dataset.replenishment_orders),
        ("fact_oos_app_events", dataset.oos_app_events),
        ("_ground_truth_latent_demand", dataset.ground_truth),
    ]

    row_counts: dict[str, int] = {}
    with get_connection(autocommit=False) as conn:
        if target_schema:
            conn.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                    sql.Identifier(target_schema)
                )
            )
            conn.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(
                    sql.Identifier(target_schema)
                )
            )
        execute_sql_file(schema_path, conn=conn)
        for table_name, df in tables_in_order:
            row_counts[table_name] = _copy_dataframe(conn, table_name, df)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    return {
        "load_seconds": elapsed_sec,
        **row_counts,
    }


def fetch_db_table_counts(target_schema: str | None = None) -> dict[str, int]:
    """Query PostgreSQL directly for exact loaded row counts across all 9 tables."""
    tables = [
        "dim_dark_stores",
        "dim_suppliers",
        "dim_skus",
        "fact_orders",
        "fact_order_items",
        "fact_inventory_snapshots",
        "fact_replenishment_orders",
        "fact_oos_app_events",
        "_ground_truth_latent_demand",
    ]
    counts: dict[str, int] = {}
    with get_connection(autocommit=True) as conn:
        if target_schema:
            conn.execute(
                sql.SQL("SET search_path TO {}").format(sql.Identifier(target_schema))
            )
        for tbl in tables:
            row = conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()
            counts[tbl] = int(row[0]) if row else 0
    return counts
