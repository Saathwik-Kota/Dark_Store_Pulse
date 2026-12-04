from __future__ import annotations

import json

import nbformat
import pytest

from src.db import ROOT_DIR, verify_connection
from src.optimization.dynamic_rop import (
    compute_capped_order_qty,
    compute_safety_stock_and_rop,
    get_target_service_level,
)
from src.optimization.replay_simulator import run_policy_replay

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "01_executive_eda_and_validation.ipynb"


def test_rop_monotonicity_with_service_level() -> None:
    """Higher target cycle service level must monotonically increase Safety Stock and ROP."""
    levels = [0.85, 0.90, 0.95, 0.98]
    results = [
        compute_safety_stock_and_rop(
            demand_mean_hr=1.25,
            demand_std_hr=1.10,
            lead_time_mean_hrs=14.0,
            lead_time_std_hrs=6.0,
            service_level=alpha,
        )
        for alpha in levels
    ]
    ss_vals = [r[0] for r in results]
    rop_vals = [r[1] for r in results]
    assert ss_vals == sorted(ss_vals)
    assert rop_vals == sorted(rop_vals)
    assert rop_vals[-1] > rop_vals[0]
    assert get_target_service_level("C-Z", is_anchor_sku=True) == 0.98
    assert get_target_service_level("C-Z", is_anchor_sku=False) == 0.85


def test_perishable_shelf_life_cap_and_cz_right_sizing() -> None:
    """Short-life perishables and slow C-Z SKUs must never receive oversized order batches."""
    qty_fresh, cap_fresh = compute_capped_order_qty(
        demand_mean_hr=0.10,
        shelf_life_hrs=48,
        moq_units=12,
        baseline_order_qty=45,
        abc_xyz_segment="C-Y",
    )
    assert cap_fresh is not None
    assert qty_fresh <= cap_fresh
    assert qty_fresh < 12

    qty_cz, cap_cz = compute_capped_order_qty(
        demand_mean_hr=0.06,
        shelf_life_hrs=4320,
        moq_units=48,
        baseline_order_qty=64,
        abc_xyz_segment="C-Z",
    )
    assert cap_cz is None
    assert qty_cz <= 16
    assert qty_cz < 64


def test_deterministic_replay_reproducibility_and_gains() -> None:
    """Policy replay must be deterministic and improve OSA, spoilage, and net profit."""
    try:
        verify_connection()
    except Exception as exc:  # pragma: no cover - skips cleanly if DB offline
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    replay_path = REPORTS_DIR / "policy_replay_results.json"
    if not replay_path.exists():
        pytest.skip("policy_replay_results.json not generated yet.")

    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    pol_a = payload["policies"]["policy_a"]["summary"]
    pol_b = payload["policies"]["policy_b"]["summary"]
    pol_c = payload["policies"]["policy_c"]["summary"]
    d_b = payload["deltas_vs_baseline"]["policy_b_vs_a"]
    d_c = payload["deltas_vs_baseline"]["policy_c_vs_a"]

    assert pol_b["unweighted_osa_pct"] > pol_a["unweighted_osa_pct"]
    assert pol_c["unweighted_osa_pct"] >= pol_b["unweighted_osa_pct"]
    assert pol_b["spoilage_cost"] < pol_a["spoilage_cost"]
    assert pol_c["spoilage_cost"] <= pol_b["spoilage_cost"]
    assert d_b["net_profit_recovery"] > 0
    assert d_c["net_profit_recovery"] >= d_b["net_profit_recovery"]

    # Confirm deterministic reproducibility on lightweight run when in test scale
    if payload["horizon_days"] <= 20:
        tmp_out = REPORTS_DIR / "_tmp_replay_check.json"
        try:
            r2 = run_policy_replay(seed=42, output_path=tmp_out)
            assert r2["policies"]["policy_c"]["summary"] == pol_c
        finally:
            tmp_out.unlink(missing_ok=True)


def test_notebook_and_publication_figures_exist() -> None:
    """Verify executed notebook outputs and all 5 publication-ready figures exist."""
    if not NOTEBOOK_PATH.exists():
        pytest.skip("Executive EDA notebook not generated yet.")

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 5
    assert any(c.outputs for c in code_cells), "Notebook cells must have saved execution outputs"

    expected_figs = [
        "01_stockout_heatmap_store_hour.png",
        "02_root_cause_pareto.png",
        "03_model_validation_wape.png",
        "04_abc_xyz_matrix_tradeoff.png",
        "05_policy_replay_waterfall.png",
    ]
    for fig_name in expected_figs:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 20_000, f"Figure appears empty/corrupt: {fig_path}"
