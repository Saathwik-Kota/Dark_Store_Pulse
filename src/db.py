from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

import psycopg
from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DbConfig:
    host: str
    port: int
    database: str
    user: str
    password: str
    database_url: str | None = None

    @property
    def psycopg_dsn(self) -> str:
        if self.database_url:
            return self.database_url.replace("postgresql+psycopg://", "postgresql://")
        return (
            f"host={self.host} port={self.port} dbname={self.database} "
            f"user={self.user} password={self.password} connect_timeout=10"
        )

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            if self.database_url.startswith("postgresql://"):
                return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
            return self.database_url
        user_q = quote_plus(self.user)
        pw_q = quote_plus(self.password)
        return f"postgresql+psycopg://{user_q}:{pw_q}@{self.host}:{self.port}/{self.database}"


def get_db_config() -> DbConfig:
    load_dotenv(ROOT_DIR / ".env", override=False)
    return DbConfig(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "darkstore_pulse"),
        user=os.getenv("POSTGRES_USER", "darkstore"),
        password=os.getenv("POSTGRES_PASSWORD", "darkstore_dev"),
        database_url=os.getenv("DATABASE_URL") or None,
    )


def get_psycopg_dsn() -> str:
    return get_db_config().psycopg_dsn


def get_sqlalchemy_url() -> str:
    return get_db_config().sqlalchemy_url


def get_engine() -> Engine:
    return create_engine(get_sqlalchemy_url(), pool_pre_ping=True)


@contextmanager
def get_connection(autocommit: bool = False) -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(get_psycopg_dsn(), autocommit=autocommit)
    try:
        yield conn
        if not autocommit:
            conn.commit()
    except Exception:
        if not autocommit:
            conn.rollback()
        raise
    finally:
        conn.close()


def execute_sql_file(sql_path: Path, conn: psycopg.Connection | None = None) -> None:
    sql_text = Path(sql_path).read_text(encoding="utf-8")
    if conn is not None:
        conn.execute(sql_text)
        return
    with get_connection(autocommit=False) as managed_conn:
        managed_conn.execute(sql_text)


def vacuum_analyze(tables: list[str] | None = None) -> None:
    """Run VACUUM ANALYZE (outside a transaction) to update planner stats and Visibility Map."""
    target_tables = tables or [
        "dim_dark_stores",
        "dim_suppliers",
        "dim_skus",
        "fact_orders",
        "fact_order_items",
        "fact_inventory_snapshots",
        "fact_replenishment_orders",
        "fact_oos_app_events",
    ]
    with get_connection(autocommit=True) as conn:
        for tbl in target_tables:
            conn.execute(f"VACUUM ANALYZE {tbl};")


def verify_connection() -> str:
    with get_connection(autocommit=True) as conn:
        row = conn.execute("SELECT version();").fetchone()
    return str(row[0]) if row else ""
