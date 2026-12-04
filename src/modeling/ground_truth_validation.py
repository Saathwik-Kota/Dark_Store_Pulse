from __future__ import annotations

import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.db import ROOT_DIR, get_connection
from src.modeling.counterfactual_glm import CounterfactualGlmResult
from src.modeling.substitution_and_halo import SubstitutionAndHaloResult

REPORTS_DIR = ROOT_DIR / "reports"


def _compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    sum_true = float(np.sum(y_true))
    abs_err = np.abs(y_pred - y_true)
    wape = (float(np.sum(abs_err)) / max(sum_true, 1e-9)) * 100.0
    mae = float(np.mean(abs_err)) if y_true.size > 0 else 0.0
    bias = (float(np.sum(y_pred - y_true)) / max(sum_true, 1e-9)) * 100.0
    return {
        "n_rows": int(y_true.size),
        "true_lost_units": round(sum_true, 2),
        "pred_lost_units": round(float(np.sum(y_pred)), 2),
        "wape_pct": round(wape, 2),
        "mae": round(mae, 4),
        "bias_pct": round(bias, 2),
    }


def _persist_counterfactual_estimates(df: pd.DataFrame) -> int:
    """Create and bulk-COPY fact_counterfactual_estimates into PostgreSQL."""
    ddl = """
    DROP TABLE IF EXISTS fact_counterfactual_estimates CASCADE;
    CREATE TABLE fact_counterfactual_estimates (
        store_id INTEGER NOT NULL REFERENCES dim_dark_stores(store_id),
        sku_id INTEGER NOT NULL REFERENCES dim_skus(sku_id),
        snapshot_ts TIMESTAMPTZ NOT NULL,
        category VARCHAR(40) NOT NULL,
        is_anchor_sku BOOLEAN NOT NULL,
        observed_qty_sold INTEGER NOT NULL,
        sql_lost_units NUMERIC(12, 4) NOT NULL,
        glm_expected_demand NUMERIC(12, 4) NOT NULL,
        glm_lost_units NUMERIC(12, 4) NOT NULL,
        glm_gross_lost_revenue NUMERIC(12, 2) NOT NULL,
        substitution_rate NUMERIC(6, 4) NOT NULL,
        glm_net_lost_revenue NUMERIC(12, 2) NOT NULL,
        PRIMARY KEY (store_id, sku_id, snapshot_ts)
    );
    """
    out_df = df[
        [
            "store_id",
            "sku_id",
            "snapshot_ts",
            "category",
            "is_anchor_sku",
            "observed_qty_sold",
            "sql_lost_units",
            "glm_expected_demand",
            "glm_lost_units",
            "glm_gross_lost_revenue",
            "substitution_rate",
            "glm_net_lost_revenue",
        ]
    ].copy()
    out_df["snapshot_ts"] = pd.to_datetime(out_df["snapshot_ts"], utc=True).dt.strftime(
        "%Y-%m-%d %H:%M:%S+00"
    )

    cols = ", ".join(out_df.columns)
    copy_sql = f"COPY fact_counterfactual_estimates ({cols}) FROM STDIN WITH (FORMAT csv, NULL '')"
    with get_connection(autocommit=False) as conn:
        conn.execute(ddl)
        with conn.cursor() as cur:
            with cur.copy(copy_sql) as copy:
                chunk_size = 100_000
                for start in range(0, len(out_df), chunk_size):
                    buf = io.StringIO()
                    out_df.iloc[start : start + chunk_size].to_csv(buf, index=False, header=False)
                    copy.write(buf.getvalue().encode("utf-8"))
        conn.execute("ANALYZE fact_counterfactual_estimates;")
    return len(out_df)


def validate_against_ground_truth(
    glm_result: CounterfactualGlmResult,
    sub_halo_result: SubstitutionAndHaloResult,
    output_path: Path | None = None,
) -> dict:
    """Benchmark Tier-1 SQL Baseline vs. Tier-2 NegBin GLM against isolated ground truth."""
    sql_and_gt_query = """
    SELECT
        m.store_id,
        m.sku_id,
        m.snapshot_ts,
        m.sql_lost_units::DOUBLE PRECISION AS sql_lost_units,
        gt.true_latent_demand::DOUBLE PRECISION AS true_latent_demand,
        gt.true_lost_units::DOUBLE PRECISION AS true_lost_units,
        gt.is_rain_surge,
        EXTRACT(HOUR FROM m.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_hr
    FROM mv_sql_lost_demand_hourly m
    JOIN _ground_truth_latent_demand gt
        ON gt.store_id = m.store_id
       AND gt.sku_id = m.sku_id
       AND gt.snapshot_ts = m.snapshot_ts;
    """
    with get_connection(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_and_gt_query)
            cols = [d.name for d in cur.description]
            gt_df = pd.DataFrame(cur.fetchall(), columns=cols)

    sub_map = dict(
        zip(
            sub_halo_result.category_substitution["category"],
            sub_halo_result.category_substitution["substitution_rate"],
            strict=True,
        )
    )
    preds = glm_result.oos_predictions.copy()
    preds["substitution_rate"] = preds["category"].map(sub_map).astype(float)
    preds["glm_net_lost_revenue"] = (
        preds["glm_gross_lost_revenue"] * (1.0 - preds["substitution_rate"])
    ).round(2)

    merged = preds.merge(
        gt_df,
        on=["store_id", "sku_id", "snapshot_ts"],
        how="inner",
    )
    if len(merged) != len(preds):
        raise RuntimeError(
            f"Ground-truth alignment mismatch: preds={len(preds)}, merged={len(merged)}"
        )

    persisted_rows = _persist_counterfactual_estimates(merged)

    # Identify category-specific peak hours
    morning_cats = {"Dairy & Eggs", "Fresh Produce", "Bakery"}
    is_peak = (
        (merged["category"].isin(morning_cats) & merged["utc_hr"].between(7, 10))
        | (~merged["category"].isin(morning_cats) & merged["utc_hr"].between(18, 21))
    ).to_numpy(dtype=bool)
    is_rain = merged["is_rain_surge"].to_numpy(dtype=bool)

    y_true = merged["true_lost_units"].to_numpy(dtype=np.float64)
    y_sql = merged["sql_lost_units"].to_numpy(dtype=np.float64)
    y_glm = merged["glm_lost_units"].to_numpy(dtype=np.float64)

    slices = {
        "overall": np.ones(len(merged), dtype=bool),
        "peak_hours": is_peak,
        "rain_surge_days": is_rain,
    }
    benchmark_rows: list[dict] = []
    for slice_name, mask in slices.items():
        if not np.any(mask):
            continue
        sql_m = _compute_error_metrics(y_true[mask], y_sql[mask])
        glm_m = _compute_error_metrics(y_true[mask], y_glm[mask])
        benchmark_rows.append(
            {
                "slice": slice_name,
                "n_rows": sql_m["n_rows"],
                "true_lost_units": sql_m["true_lost_units"],
                "sql_pred_units": sql_m["pred_lost_units"],
                "sql_wape_pct": sql_m["wape_pct"],
                "sql_mae": sql_m["mae"],
                "sql_bias_pct": sql_m["bias_pct"],
                "glm_pred_units": glm_m["pred_lost_units"],
                "glm_wape_pct": glm_m["wape_pct"],
                "glm_mae": glm_m["mae"],
                "glm_bias_pct": glm_m["bias_pct"],
                "wape_improvement_pts": round(sql_m["wape_pct"] - glm_m["wape_pct"], 2),
            }
        )

    # Also compute daily Store-Category aggregated WAPE where Poisson shot noise averages down
    daily_cat = (
        merged.groupby(["store_id", "category", "kpi_date"], as_index=False)
        .agg(
            true_lost_units=("true_lost_units", "sum"),
            sql_lost_units=("sql_lost_units", "sum"),
            glm_lost_units=("glm_lost_units", "sum"),
        )
    )
    sql_dc = _compute_error_metrics(
        daily_cat["true_lost_units"].to_numpy(dtype=np.float64),
        daily_cat["sql_lost_units"].to_numpy(dtype=np.float64),
    )
    glm_dc = _compute_error_metrics(
        daily_cat["true_lost_units"].to_numpy(dtype=np.float64),
        daily_cat["glm_lost_units"].to_numpy(dtype=np.float64),
    )
    benchmark_rows.append(
        {
            "slice": "daily_store_category",
            "n_rows": sql_dc["n_rows"],
            "true_lost_units": sql_dc["true_lost_units"],
            "sql_pred_units": sql_dc["pred_lost_units"],
            "sql_wape_pct": sql_dc["wape_pct"],
            "sql_mae": sql_dc["mae"],
            "sql_bias_pct": sql_dc["bias_pct"],
            "glm_pred_units": glm_dc["pred_lost_units"],
            "glm_wape_pct": glm_dc["wape_pct"],
            "glm_mae": glm_dc["mae"],
            "glm_bias_pct": glm_dc["bias_pct"],
            "wape_improvement_pts": round(sql_dc["wape_pct"] - glm_dc["wape_pct"], 2),
        }
    )

    # Also record actual SQL lost revenue vs GLM totals for executive waterfall
    sql_gross_rev = float(
        merged.assign(
            sql_rev=lambda d: d["sql_lost_units"] * d["unit_price"]
        )["sql_rev"].sum()
    )

    results = {
        "persisted_counterfactual_rows": persisted_rows,
        "glm_diagnostics": [asdict(s) for s in glm_result.category_fit_summaries],
        "bootstrap_totals": {
            **glm_result.bootstrap_totals,
            "net_lost_revenue": {
                "point": sub_halo_result.net_lost_revenue_totals["net_lost_revenue_point"],
                "ci_95_lower": sub_halo_result.net_lost_revenue_totals[
                    "net_lost_revenue_ci_95_lower"
                ],
                "ci_95_upper": sub_halo_result.net_lost_revenue_totals[
                    "net_lost_revenue_ci_95_upper"
                ],
            },
        },
        "sql_baseline_gross_lost_revenue": round(sql_gross_rev, 2),
        "substitution_summary": sub_halo_result.net_lost_revenue_totals,
        "category_breakdown": sub_halo_result.category_substitution.to_dict(orient="records"),
        "anchor_halo_effect": sub_halo_result.halo_summary,
        "ground_truth_benchmark": benchmark_rows,
    }

    target = output_path or (REPORTS_DIR / "modeling_results.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
