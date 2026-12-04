from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator.catalog import _SUPPLIER_TEMPLATES
from src.data_generator.config import CATEGORY_SUBSTITUTION_RATES
from src.data_generator.simulator import _add_fifo_lot, _consume_fifo
from src.db import ROOT_DIR, get_connection
from src.optimization.dynamic_rop import build_dynamic_rop_policy

REPORTS_DIR = ROOT_DIR / "reports"


def _load_replay_inputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float]]:
    """Load exact 180-day latent demand trace, initial inventory, and substitution rates."""
    with get_connection(autocommit=False) as conn:
        conn.execute("SET LOCAL work_mem = '128MB';")
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    gt.store_id,
                    gt.sku_id,
                    gt.snapshot_ts,
                    gt.true_latent_demand
                FROM _ground_truth_latent_demand gt
                ORDER BY gt.store_id, gt.sku_id, gt.snapshot_ts;
                """
            )
            gt_rows = cur.fetchall()

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT f.store_id, f.sku_id, f.on_hand_qty
                FROM fact_inventory_snapshots f
                WHERE f.snapshot_ts = (SELECT MIN(snapshot_ts) FROM fact_inventory_snapshots)
                ORDER BY f.store_id, f.sku_id;
                """
            )
            init_rows = cur.fetchall()

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    sk.category,
                    COUNT(*) FILTER (WHERE ev.event_type = 'substituted')::DOUBLE PRECISION
                    / NULLIF(COUNT(*), 0)::DOUBLE PRECISION AS rho_sub
                FROM fact_oos_app_events ev
                JOIN dim_skus sk ON ev.sku_id = sk.sku_id
                GROUP BY sk.category;
                """
            )
            sub_rows = cur.fetchall()

    gt_df = pd.DataFrame(gt_rows, columns=["store_id", "sku_id", "snapshot_ts", "true_latent_demand"])
    init_df = pd.DataFrame(init_rows, columns=["store_id", "sku_id", "init_on_hand"])

    sub_map = dict(CATEGORY_SUBSTITUTION_RATES)
    for cat, rho in sub_rows:
        if rho is not None:
            sub_map[str(cat)] = float(rho)

    return gt_df, init_df["init_on_hand"].to_numpy(dtype=np.int32), gt_df["snapshot_ts"].unique(), sub_map


def _simulate_policy_trace(
    policy_name: str,
    policy_df: pd.DataFrame,
    demand_nt: np.ndarray,
    wall_hours: np.ndarray,
    lt_mult_nt: np.ndarray,
    rop_vec: np.ndarray,
    order_qty_vec: np.ndarray,
    max_open_pos: int,
    sub_map: dict[str, float],
    annual_holding_rate: float = 0.20,
    num_days: int = 180,
) -> dict:
    """Replay exact latent demand & lead-time trace through FIFO warehouse state machine."""
    n_pairs, n_steps = demand_nt.shape
    shelf_life = policy_df["shelf_life_hrs"].to_numpy(dtype=np.int32)
    promised_lt = policy_df["promised_lt_wall_hrs"].to_numpy(dtype=np.float64)
    unit_price = policy_df["unit_price"].to_numpy(dtype=np.float64)
    unit_cost = policy_df["unit_cost"].to_numpy(dtype=np.float64)
    rho_sub = np.array([sub_map.get(c, 0.40) for c in policy_df["category"]], dtype=np.float64)

    # Initial inventory synchronized to realistic steady-state cover under each policy
    max_lots = 20
    lot_qty = np.zeros((n_pairs, max_lots), dtype=np.int32)
    lot_exp_hr = np.zeros((n_pairs, max_lots), dtype=np.int32)
    init_inv = np.maximum(2, np.round(rop_vec + 0.55 * order_qty_vec).astype(np.int32))
    init_inv = np.where(shelf_life <= 72, np.minimum(init_inv, np.maximum(4, order_qty_vec)), init_inv)
    lot_qty[:, 0] = init_inv
    lot_exp_hr[:, 0] = shelf_life

    on_order = np.zeros(n_pairs, dtype=np.int32)
    open_po_cnt = np.zeros(n_pairs, dtype=np.int32)
    pending: dict[int, list[tuple[int, int]]] = defaultdict(list)

    sold_units_n = np.zeros(n_pairs, dtype=np.int64)
    unmet_units_n = np.zeros(n_pairs, dtype=np.int64)
    expired_units_n = np.zeros(n_pairs, dtype=np.int64)
    oos_hours_n = np.zeros(n_pairs, dtype=np.int64)
    on_hand_sum_n = np.zeros(n_pairs, dtype=np.int64)

    store_idx = policy_df["store_id"].to_numpy(dtype=np.int32)
    unique_stores = np.unique(store_idx)
    rack_caps = policy_df.groupby("store_id")["rack_capacity_units"].first().to_dict()
    cold_caps = policy_df.groupby("store_id")["cold_storage_cap"].first().to_dict()
    is_cold = policy_df["storage_type"].isin(["Chilled", "Frozen"]).to_numpy(bool)

    max_rack_util_pct = 0.0
    max_cold_util_pct = 0.0

    for t in range(n_steps):
        cur_wall = int(wall_hours[t])
        if t in pending:
            for p_idx, q_rec in pending.pop(t):
                _add_fifo_lot(lot_qty, lot_exp_hr, p_idx, q_rec, cur_wall + int(shelf_life[p_idx]))
                on_order[p_idx] = max(0, int(on_order[p_idx]) - q_rec)
                open_po_cnt[p_idx] = max(0, int(open_po_cnt[p_idx]) - 1)

        exp_mask = (lot_qty > 0) & (lot_exp_hr <= cur_wall)
        exp_now = (lot_qty * exp_mask).sum(axis=1, dtype=np.int32)
        if np.any(exp_now):
            lot_qty[exp_mask] = 0
        expired_units_n += exp_now

        start_inv = lot_qty.sum(axis=1, dtype=np.int32)
        d_now = demand_nt[:, t]
        sold_now = np.minimum(d_now, start_inv)
        unmet_now = d_now - sold_now

        _consume_fifo(lot_qty, lot_exp_hr, sold_now)
        sold_units_n += sold_now
        unmet_units_n += unmet_now

        end_inv = lot_qty.sum(axis=1, dtype=np.int32)
        oos_hours_n += (end_inv == 0)
        on_hand_sum_n += end_inv

        # Sample peak physical warehouse utilization daily at opening
        if t % 16 == 0:
            for st_id in unique_stores:
                st_mask = store_idx == st_id
                tot_u = int(end_inv[st_mask].sum())
                cold_u = int(end_inv[st_mask & is_cold].sum())
                max_rack_util_pct = max(max_rack_util_pct, 100.0 * tot_u / max(rack_caps[int(st_id)], 1))
                max_cold_util_pct = max(max_cold_util_pct, 100.0 * cold_u / max(cold_caps[int(st_id)], 1))

        if t < n_steps - 6:
            inv_pos = end_inv + on_order
            trig = np.flatnonzero((inv_pos <= rop_vec) & (open_po_cnt < max_open_pos))
            if trig.size > 0:
                for p_idx in trig.tolist():
                    q_ord = int(order_qty_vec[p_idx])
                    act_lt = max(2.0, float(promised_lt[p_idx]) * float(lt_mult_nt[p_idx, t]))
                    arr_step = int(np.searchsorted(wall_hours, cur_wall + act_lt, side="left"))
                    if arr_step < n_steps:
                        pending[arr_step].append((p_idx, q_ord))
                    on_order[p_idx] += q_ord
                    open_po_cnt[p_idx] += 1

    # Aggregate financial and service metrics per Store-SKU, Category, and Store
    margin_unit = unit_price - unit_cost
    avg_on_hand = on_hand_sum_n / float(n_steps)
    avg_inv_cap = avg_on_hand * unit_cost
    holding_cost = avg_inv_cap * annual_holding_rate * (num_days / 365.0)
    spoilage_cost = expired_units_n * unit_cost

    gross_lost_rev = unmet_units_n * unit_price
    net_lost_rev = gross_lost_rev * (1.0 - rho_sub)
    net_lost_margin = unmet_units_n * margin_unit * (1.0 - rho_sub)
    total_demand_n = sold_units_n + unmet_units_n

    res_df = pd.DataFrame(
        {
            "store_id": policy_df["store_id"],
            "store_code": policy_df["store_code"],
            "sku_id": policy_df["sku_id"],
            "category": policy_df["category"],
            "abc_xyz_segment": policy_df["abc_xyz_segment"],
            "oos_hours": oos_hours_n,
            "total_hours": n_steps,
            "sold_units": sold_units_n,
            "unmet_units": unmet_units_n,
            "total_demand_units": total_demand_n,
            "expired_units": expired_units_n,
            "avg_inventory_capital": avg_inv_cap,
            "holding_cost": holding_cost,
            "spoilage_cost": spoilage_cost,
            "gross_lost_revenue": gross_lost_rev,
            "net_lost_revenue": net_lost_rev,
            "net_lost_margin": net_lost_margin,
        }
    )

    unweighted_osa = 100.0 * (1.0 - float(oos_hours_n.sum()) / float(n_pairs * n_steps))
    weighted_osa = 100.0 * float(sold_units_n.sum()) / max(float(total_demand_n.sum()), 1.0)

    cat_summary = (
        res_df.groupby("category", as_index=False)
        .agg(
            oos_hours=("oos_hours", "sum"),
            total_hours=("total_hours", "sum"),
            sold_units=("sold_units", "sum"),
            unmet_units=("unmet_units", "sum"),
            total_demand_units=("total_demand_units", "sum"),
            expired_units=("expired_units", "sum"),
            avg_inventory_capital=("avg_inventory_capital", "sum"),
            holding_cost=("holding_cost", "sum"),
            spoilage_cost=("spoilage_cost", "sum"),
            gross_lost_revenue=("gross_lost_revenue", "sum"),
            net_lost_revenue=("net_lost_revenue", "sum"),
            net_lost_margin=("net_lost_margin", "sum"),
        )
    )
    cat_summary["unweighted_osa_pct"] = (
        100.0 * (1.0 - cat_summary["oos_hours"] / cat_summary["total_hours"])
    ).round(2)
    cat_summary["weighted_osa_pct"] = (
        100.0 * cat_summary["sold_units"] / cat_summary["total_demand_units"].clip(lower=1)
    ).round(2)

    store_summary = (
        res_df.groupby(["store_id", "store_code"], as_index=False)
        .agg(
            oos_hours=("oos_hours", "sum"),
            total_hours=("total_hours", "sum"),
            sold_units=("sold_units", "sum"),
            total_demand_units=("total_demand_units", "sum"),
            avg_inventory_capital=("avg_inventory_capital", "sum"),
            holding_cost=("holding_cost", "sum"),
            spoilage_cost=("spoilage_cost", "sum"),
            net_lost_revenue=("net_lost_revenue", "sum"),
            net_lost_margin=("net_lost_margin", "sum"),
        )
    )
    store_summary["unweighted_osa_pct"] = (
        100.0 * (1.0 - store_summary["oos_hours"] / store_summary["total_hours"])
    ).round(2)

    return {
        "policy": policy_name,
        "summary": {
            "unweighted_osa_pct": round(unweighted_osa, 2),
            "demand_weighted_osa_pct": round(weighted_osa, 2),
            "oos_rate_pct": round(100.0 - unweighted_osa, 2),
            "sold_units": int(sold_units_n.sum()),
            "unmet_units": int(unmet_units_n.sum()),
            "expired_units": int(expired_units_n.sum()),
            "avg_inventory_capital": round(float(avg_inv_cap.sum()), 2),
            "holding_cost": round(float(holding_cost.sum()), 2),
            "spoilage_cost": round(float(spoilage_cost.sum()), 2),
            "gross_lost_revenue": round(float(gross_lost_rev.sum()), 2),
            "net_lost_revenue": round(float(net_lost_rev.sum()), 2),
            "net_lost_margin": round(float(net_lost_margin.sum()), 2),
            "max_rack_util_pct": round(max_rack_util_pct, 2),
            "max_cold_util_pct": round(max_cold_util_pct, 2),
        },
        "by_category": cat_summary.round(2).to_dict(orient="records"),
        "by_store": store_summary.round(2).to_dict(orient="records"),
    }


def run_policy_replay(
    seed: int = 42,
    annual_holding_rate: float = 0.20,
    service_level_overrides: dict[str, float] | None = None,
    lead_time_variance_reduction_pct: float = 0.0,
    output_path: Path | None = None,
) -> dict:
    """Replay 180-day operational history under Policy A, B, and C and compute financial deltas."""
    gt_df, _, unique_ts, sub_map = _load_replay_inputs()
    policy_b = build_dynamic_rop_policy(
        service_level_overrides=service_level_overrides,
        lead_time_variance_reduction_pct=lead_time_variance_reduction_pct,
        remediate_tier3_suppliers=False,
    ).policy_df
    policy_c = build_dynamic_rop_policy(
        service_level_overrides=service_level_overrides,
        lead_time_variance_reduction_pct=lead_time_variance_reduction_pct,
        remediate_tier3_suppliers=True,
    ).policy_df

    n_pairs = len(policy_b)
    n_steps = len(unique_ts)
    num_days = max(1, int(round(n_steps / 16.0)))

    # Align latent demand trace strictly to (store_id, sku_id, snapshot_ts) order
    demand_nt = gt_df["true_latent_demand"].to_numpy(dtype=np.int32).reshape(n_pairs, n_steps)

    ts_idx = pd.DatetimeIndex(unique_ts, tz="UTC") if pd.DatetimeIndex(unique_ts).tz is None else pd.DatetimeIndex(unique_ts)
    wall_hours = ((ts_idx - ts_idx[0]).total_seconds() / 3600.0).to_numpy(dtype=np.int64)

    # Precompute Common Random Number (CRN) supplier lead-time multiplier traces
    rng = np.random.default_rng(seed + 777)
    tiers = policy_b["reliability_tier"].to_numpy()
    cats = policy_b["category"].to_numpy()
    lt_mult_ab = np.ones((n_pairs, n_steps), dtype=np.float64)
    lt_mult_c = np.ones((n_pairs, n_steps), dtype=np.float64)

    chronic_map = {s[0]: s[6] for s in _SUPPLIER_TEMPLATES}
    sup_ids = policy_b["supplier_id"].to_numpy()

    for p_idx in range(n_pairs):
        tier = str(tiers[p_idx])
        is_chronic = chronic_map.get(int(sup_ids[p_idx]), tier == "Tier-3")
        is_snacks = str(cats[p_idx]) == "Snacks & Beverages"
        if is_chronic:
            lt_mult_ab[p_idx] = 1.0 + rng.gamma(shape=2.1, scale=0.60, size=n_steps)
            lt_mult_c[p_idx] = np.clip(rng.normal(0.96, 0.08, size=n_steps), 0.80, 1.25)
        elif tier == "Tier-1":
            draws = rng.uniform(0.88, 1.00, size=n_steps)
            lt_mult_ab[p_idx] = draws
            lt_mult_c[p_idx] = draws
        else:
            draws = np.clip(rng.normal(0.96, 0.08, size=n_steps), 0.80, 1.25)
            lt_mult_ab[p_idx] = draws
            lt_mult_c[p_idx] = draws
        if is_snacks:
            lt_mult_ab[p_idx] = np.minimum(lt_mult_ab[p_idx], 1.0)
            lt_mult_c[p_idx] = np.minimum(lt_mult_c[p_idx], 1.0)

    # Apply dashboard-level optional lead-time variance reduction to Policy B/C
    if lead_time_variance_reduction_pct > 0.0:
        scale = max(0.0, 1.0 - lead_time_variance_reduction_pct / 100.0)
        lt_mult_b = 1.0 + (lt_mult_ab - 1.0) * scale
        lt_mult_c_eff = 1.0 + (lt_mult_c - 1.0) * scale
    else:
        lt_mult_b = lt_mult_ab
        lt_mult_c_eff = lt_mult_c

    rop_a = policy_b["baseline_rop"].to_numpy(dtype=np.int32)
    qty_a = np.maximum(
        policy_b["moq_units"].to_numpy(dtype=np.int32),
        policy_b["baseline_order_qty"].to_numpy(dtype=np.int32),
    )
    rop_b = policy_b["dynamic_rop"].to_numpy(dtype=np.int32)
    qty_b = policy_b["dynamic_order_qty"].to_numpy(dtype=np.int32)
    rop_c = policy_c["dynamic_rop"].to_numpy(dtype=np.int32)
    qty_c = policy_c["dynamic_order_qty"].to_numpy(dtype=np.int32)

    res_a = _simulate_policy_trace(
        "Policy A: Current Static ROP",
        policy_b,
        demand_nt,
        wall_hours,
        lt_mult_ab,
        rop_a,
        qty_a,
        max_open_pos=2,
        sub_map=sub_map,
        annual_holding_rate=annual_holding_rate,
        num_days=num_days,
    )
    res_b = _simulate_policy_trace(
        "Policy B: Dynamic ABC-XYZ ROP + Caps",
        policy_b,
        demand_nt,
        wall_hours,
        lt_mult_b,
        rop_b,
        qty_b,
        max_open_pos=4,
        sub_map=sub_map,
        annual_holding_rate=annual_holding_rate,
        num_days=num_days,
    )
    res_c = _simulate_policy_trace(
        "Policy C: Dynamic ROP + Supplier SLA Fix",
        policy_c,
        demand_nt,
        wall_hours,
        lt_mult_c_eff,
        rop_c,
        qty_c,
        max_open_pos=4,
        sub_map=sub_map,
        annual_holding_rate=annual_holding_rate,
        num_days=num_days,
    )

    def _compute_deltas(base: dict, alt: dict) -> dict:
        bs, als = base["summary"], alt["summary"]
        osa_delta = round(als["unweighted_osa_pct"] - bs["unweighted_osa_pct"], 2)
        w_osa_delta = round(als["demand_weighted_osa_pct"] - bs["demand_weighted_osa_pct"], 2)
        gross_avoided = round(bs["gross_lost_revenue"] - als["gross_lost_revenue"], 2)
        net_rev_avoided = round(bs["net_lost_revenue"] - als["net_lost_revenue"], 2)
        margin_recovered = round(bs["net_lost_margin"] - als["net_lost_margin"], 2)
        inc_holding = round(als["holding_cost"] - bs["holding_cost"], 2)
        spoilage_delta = round(als["spoilage_cost"] - bs["spoilage_cost"], 2)
        net_profit_recovery = round(margin_recovered - spoilage_delta - inc_holding, 2)

        # Category deltas
        b_cat = {r["category"]: r for r in base["by_category"]}
        cat_deltas = []
        for r in alt["by_category"]:
            br = b_cat[r["category"]]
            m_rec = br["net_lost_margin"] - r["net_lost_margin"]
            sp_d = r["spoilage_cost"] - br["spoilage_cost"]
            h_d = r["holding_cost"] - br["holding_cost"]
            cat_deltas.append(
                {
                    "category": r["category"],
                    "osa_delta_pts": round(r["unweighted_osa_pct"] - br["unweighted_osa_pct"], 2),
                    "weighted_osa_delta_pts": round(r["weighted_osa_pct"] - br["weighted_osa_pct"], 2),
                    "net_lost_rev_avoided": round(br["net_lost_revenue"] - r["net_lost_revenue"], 2),
                    "gross_margin_recovered": round(m_rec, 2),
                    "spoilage_delta": round(sp_d, 2),
                    "incremental_holding_cost": round(h_d, 2),
                    "net_profit_recovery": round(m_rec - sp_d - h_d, 2),
                }
            )

        return {
            "osa_pct_change": osa_delta,
            "weighted_osa_pct_change": w_osa_delta,
            "gross_lost_revenue_avoided": gross_avoided,
            "net_lost_revenue_avoided": net_rev_avoided,
            "gross_margin_recovered": margin_recovered,
            "incremental_holding_cost": inc_holding,
            "spoilage_delta": spoilage_delta,
            "spoilage_savings": round(-spoilage_delta, 2),
            "working_capital_delta": round(
                als["avg_inventory_capital"] - bs["avg_inventory_capital"], 2
            ),
            "net_profit_recovery": net_profit_recovery,
            "annualized_net_profit_recovery": round(net_profit_recovery * (365.0 / num_days), 2),
            "by_category_deltas": sorted(
                cat_deltas, key=lambda x: x["net_profit_recovery"], reverse=True
            ),
        }

    # Policy sample summary (avg ROP & order qty changes by segment)
    policy_comparison = (
        policy_b.assign(
            policy_c_rop=policy_c["dynamic_rop"],
            policy_c_qty=policy_c["dynamic_order_qty"],
        )
        .groupby("abc_xyz_segment", as_index=False)
        .agg(
            store_sku_count=("sku_id", "count"),
            avg_baseline_rop=("baseline_rop", "mean"),
            avg_policy_b_rop=("dynamic_rop", "mean"),
            avg_policy_c_rop=("policy_c_rop", "mean"),
            avg_baseline_qty=("baseline_order_qty", "mean"),
            avg_dynamic_qty=("dynamic_order_qty", "mean"),
            target_service_level=("target_service_level", "mean"),
        )
        .round(2)
        .to_dict(orient="records")
    )

    payload = {
        "horizon_days": num_days,
        "annual_holding_rate": annual_holding_rate,
        "policies": {
            "policy_a": res_a,
            "policy_b": res_b,
            "policy_c": res_c,
        },
        "deltas_vs_baseline": {
            "policy_b_vs_a": _compute_deltas(res_a, res_b),
            "policy_c_vs_a": _compute_deltas(res_a, res_c),
        },
        "segment_policy_summary": policy_comparison,
    }

    target = output_path or (REPORTS_DIR / "policy_replay_results.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
