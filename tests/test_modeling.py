from __future__ import annotations

import json
import math

import pytest

from src.db import ROOT_DIR, get_connection, verify_connection

REPORTS_DIR = ROOT_DIR / "reports"
MODELING_DIR = ROOT_DIR / "src" / "modeling"


def test_zero_ground_truth_leakage_in_modeling_modules() -> None:
    """Counterfactual GLM and substitution/halo analyzers must never reference ground truth."""
    for fname in ["counterfactual_glm.py", "substitution_and_halo.py"]:
        src_text = (MODELING_DIR / fname).read_text(encoding="utf-8")
        assert "_ground_truth_latent_demand" not in src_text
        assert "true_latent_demand" not in src_text
        assert "true_lost_units" not in src_text
        assert "is_rain_surge" not in src_text


def _require_phase3_outputs() -> dict:
    try:
        verify_connection()
    except Exception as exc:  # pragma: no cover - skips cleanly if DB offline
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    results_path = REPORTS_DIR / "modeling_results.json"
    if not results_path.exists():
        pytest.skip("Phase 3 modeling_results.json not generated yet.")

    with get_connection(autocommit=True) as conn:
        tbl_exists = conn.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name = 'fact_counterfactual_estimates'
            );
            """
        ).fetchone()[0]
    if not tbl_exists:
        pytest.skip("Phase 3 fact_counterfactual_estimates table not created yet.")

    return json.loads(results_path.read_text(encoding="utf-8"))


def test_persisted_counterfactual_estimates_non_negative_and_complete() -> None:
    results = _require_phase3_outputs()
    with get_connection(autocommit=True) as conn:
        row_cnt, bad_cnt = conn.execute(
            """
            SELECT
                COUNT(*),
                COUNT(*) FILTER (
                    WHERE glm_expected_demand < 0
                       OR glm_lost_units < 0
                       OR glm_gross_lost_revenue < 0
                       OR glm_net_lost_revenue < 0
                       OR substitution_rate < 0
                       OR substitution_rate > 1
                )
            FROM fact_counterfactual_estimates;
            """
        ).fetchone()
        mv_cnt = conn.execute("SELECT COUNT(*) FROM mv_sql_lost_demand_hourly;").fetchone()[0]

    assert int(row_cnt) > 0
    assert int(row_cnt) == int(mv_cnt)
    assert int(row_cnt) == int(results["persisted_counterfactual_rows"])
    assert int(bad_cnt) == 0


def test_bootstrap_confidence_interval_ordering_and_wape_bounds() -> None:
    results = _require_phase3_outputs()
    boot = results["bootstrap_totals"]

    for metric in ["lost_units", "gross_lost_revenue", "net_lost_revenue"]:
        block = boot[metric]
        assert math.isfinite(block["point"])
        assert math.isfinite(block["ci_95_lower"])
        assert math.isfinite(block["ci_95_upper"])
        assert 0.0 <= block["ci_95_lower"] <= block["point"] <= block["ci_95_upper"]

    sub_summary = results["substitution_summary"]
    if results["persisted_counterfactual_rows"] > 50_000:
        assert 0.30 <= sub_summary["weighted_substitution_rate"] <= 0.50
    else:
        assert 0.0 <= sub_summary["weighted_substitution_rate"] <= 0.65
    assert sub_summary["net_lost_revenue_point"] <= sub_summary["gross_lost_revenue"]

    halo = results["anchor_halo_effect"]
    if halo.get("matched_treated_hours", 0) > 0:
        assert 0.0 <= halo["order_rate_welch_p"] <= 1.0
        assert 0.0 <= halo["aov_welch_p"] <= 1.0
        assert 0.0 <= halo["hourly_rev_welch_p"] <= 1.0

    bench = {row["slice"]: row for row in results["ground_truth_benchmark"]}
    assert "overall" in bench
    # Hourly unit-level Poisson realizations carry ~75-80% theoretical Bayes floor WAPE
    assert 0.0 < bench["overall"]["glm_wape_pct"] < 90.0
    assert bench["overall"]["glm_wape_pct"] <= bench["overall"]["sql_wape_pct"] + 5.0
    assert abs(bench["overall"]["glm_bias_pct"]) < 25.0
    if "daily_store_category" in bench:
        assert 0.0 < bench["daily_store_category"]["glm_wape_pct"] < 40.0
