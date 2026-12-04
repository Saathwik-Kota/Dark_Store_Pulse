from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.db import get_connection
from src.modeling.counterfactual_glm import CounterfactualGlmResult


@dataclass(frozen=True)
class SubstitutionAndHaloResult:
    category_substitution: pd.DataFrame
    net_lost_revenue_totals: dict[str, float]
    net_bootstrap_draws: np.ndarray
    halo_summary: dict[str, float | int | str]


def estimate_substitution_rates() -> pd.DataFrame:
    """Estimate intra-category substitution rates from app events and sibling-SKU sales lift."""
    app_sql = """
    SELECT
        sk.category,
        COUNT(*)::BIGINT AS total_oos_events,
        COUNT(*) FILTER (WHERE ev.event_type = 'substituted')::BIGINT AS substituted_events,
        COUNT(*) FILTER (WHERE ev.event_type = 'viewed_oos')::BIGINT AS viewed_oos_events,
        COUNT(*) FILTER (WHERE ev.event_type = 'session_abandoned')::BIGINT AS abandoned_events
    FROM fact_oos_app_events ev
    JOIN dim_skus sk ON ev.sku_id = sk.sku_id
    GROUP BY sk.category
    ORDER BY sk.category;
    """

    sibling_lift_sql = """
    WITH hourly_sales AS (
        SELECT
            o.store_id,
            oi.sku_id,
            date_trunc('hour', o.order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour_ts,
            SUM(oi.qty_sold)::DOUBLE PRECISION AS qty_sold
        FROM fact_order_items oi
        JOIN fact_orders o ON oi.order_id = o.order_id
        WHERE o.order_status <> 'cancelled'
        GROUP BY 1, 2, 3
    ),
    oos_subcats AS (
        SELECT DISTINCT
            f.store_id,
            sk.sub_category,
            f.snapshot_ts
        FROM fact_inventory_snapshots f
        JOIN dim_skus sk ON f.sku_id = sk.sku_id
        WHERE f.on_hand_qty = 0
    ),
    instock_with_sib_flag AS (
        SELECT
            sk.category,
            f.store_id,
            f.sku_id,
            EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_hr,
            COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION) AS qty_sold,
            (os.store_id IS NOT NULL) AS sibling_oos_present
        FROM fact_inventory_snapshots f
        JOIN dim_skus sk ON f.sku_id = sk.sku_id
        LEFT JOIN hourly_sales hs
            ON hs.store_id = f.store_id
           AND hs.sku_id = f.sku_id
           AND hs.hour_ts = f.snapshot_ts
        LEFT JOIN oos_subcats os
            ON os.store_id = f.store_id
           AND os.sub_category = sk.sub_category
           AND os.snapshot_ts = f.snapshot_ts
        WHERE f.on_hand_qty > 0
    ),
    with_norm AS (
        SELECT
            category,
            sibling_oos_present,
            qty_sold / NULLIF(
                AVG(qty_sold) OVER (PARTITION BY store_id, sku_id, utc_hr),
                0.0::DOUBLE PRECISION
            ) AS norm_demand_ratio
        FROM instock_with_sib_flag
    )
    SELECT
        category,
        ROUND(AVG(norm_demand_ratio) FILTER (WHERE sibling_oos_present)::numeric, 4)::DOUBLE PRECISION AS sib_oos_norm_rate,
        ROUND(AVG(norm_demand_ratio) FILTER (WHERE NOT sibling_oos_present)::numeric, 4)::DOUBLE PRECISION AS no_sib_oos_norm_rate
    FROM with_norm
    WHERE norm_demand_ratio IS NOT NULL
    GROUP BY category
    ORDER BY category;
    """

    with get_connection(autocommit=False) as conn:
        conn.execute("SET LOCAL work_mem = '128MB';")
        with conn.cursor() as cur:
            cur.execute(app_sql)
            app_cols = [d.name for d in cur.description]
            app_df = pd.DataFrame(cur.fetchall(), columns=app_cols)
        with conn.cursor() as cur:
            cur.execute(sibling_lift_sql)
            lift_cols = [d.name for d in cur.description]
            lift_df = pd.DataFrame(cur.fetchall(), columns=lift_cols)

    merged = app_df.merge(lift_df, on="category", how="left")
    merged["substitution_rate"] = (
        merged["substituted_events"] / merged["total_oos_events"].clip(lower=1)
    ).round(4)
    merged["substitution_se"] = np.sqrt(
        merged["substitution_rate"]
        * (1.0 - merged["substitution_rate"])
        / merged["total_oos_events"].clip(lower=1)
    ).round(6)
    merged["sibling_sales_lift_pct"] = (
        (
            (merged["sib_oos_norm_rate"] / merged["no_sib_oos_norm_rate"].replace(0.0, np.nan))
            - 1.0
        )
        * 100.0
    ).fillna(0.0).round(2)
    return merged


def estimate_anchor_halo_effect() -> dict[str, float | int | str]:
    """Run matched-strata Welch t-test and Mann-Whitney U test on Anchor-SKU Halo effects."""
    halo_sql = """
    WITH inv_hourly AS (
        SELECT
            f.store_id,
            f.snapshot_ts,
            (f.snapshot_ts AT TIME ZONE 'UTC')::date AS kpi_date,
            EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_hr,
            (EXTRACT(DOW FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT IN (0, 6)) AS is_weekend,
            COUNT(*) FILTER (WHERE sk.is_anchor_sku AND f.on_hand_qty = 0)::INTEGER AS anchor_oos_cnt
        FROM fact_inventory_snapshots f
        JOIN dim_skus sk ON f.sku_id = sk.sku_id
        GROUP BY 1, 2
    ),
    orders_hourly AS (
        SELECT
            store_id,
            date_trunc('hour', order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour_ts,
            COUNT(*) FILTER (WHERE order_status <> 'cancelled')::INTEGER AS completed_orders,
            COUNT(*) FILTER (WHERE order_status = 'cancelled')::INTEGER AS cancelled_orders,
            COALESCE(SUM(basket_total) FILTER (WHERE order_status <> 'cancelled'), 0.0)::DOUBLE PRECISION AS hourly_revenue
        FROM fact_orders
        GROUP BY 1, 2
    ),
    store_med_orders AS (
        SELECT
            store_id,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY completed_orders) AS med_daily_orders
        FROM mv_store_daily_kpis
        GROUP BY store_id
    ),
    store_day_traffic AS (
        SELECT
            d.store_id,
            d.kpi_date,
            d.completed_orders,
            m.med_daily_orders
        FROM mv_store_daily_kpis d
        JOIN store_med_orders m ON m.store_id = d.store_id
    )
    SELECT
        ih.store_id,
        ih.snapshot_ts,
        ih.utc_hr,
        ih.is_weekend::INTEGER AS is_weekend,
        (COALESCE(sdt.completed_orders, 0) > 1.30 * COALESCE(sdt.med_daily_orders, 1.0))::INTEGER AS high_traffic_day,
        ih.anchor_oos_cnt,
        (ih.anchor_oos_cnt > 0) AS anchor_oos_active,
        COALESCE(oh.completed_orders, 0) AS completed_orders,
        COALESCE(oh.cancelled_orders, 0) AS cancelled_orders,
        COALESCE(oh.hourly_revenue, 0.0::DOUBLE PRECISION) AS hourly_revenue,
        CASE
            WHEN COALESCE(oh.completed_orders, 0) > 0
            THEN oh.hourly_revenue / oh.completed_orders
            ELSE NULL
        END AS conditional_aov
    FROM inv_hourly ih
    LEFT JOIN orders_hourly oh
        ON oh.store_id = ih.store_id
       AND oh.hour_ts = ih.snapshot_ts
    LEFT JOIN store_day_traffic sdt
        ON sdt.store_id = ih.store_id
       AND sdt.kpi_date = ih.kpi_date;
    """
    with get_connection(autocommit=False) as conn:
        conn.execute("SET LOCAL work_mem = '128MB';")
        with conn.cursor() as cur:
            cur.execute(halo_sql)
            cols = [d.name for d in cur.description]
            df = pd.DataFrame(cur.fetchall(), columns=cols)

    strata_cols = ["store_id", "is_weekend", "utc_hr", "high_traffic_day"]
    # Keep matched strata containing both Anchor-OOS (treated) and In-Stock (control) hours
    grp_flags = df.groupby(strata_cols)["anchor_oos_active"].agg(["sum", "count"]).reset_index()
    valid_strata = grp_flags[(grp_flags["sum"] > 0) & (grp_flags["sum"] < grp_flags["count"])][strata_cols]
    matched = df.merge(valid_strata, on=strata_cols, how="inner").copy()

    if matched.empty:
        return {
            "matched_treated_hours": 0,
            "matched_control_hours": 0,
            "status": "insufficient_matched_strata",
        }

    # Stratum control baselines for matched comparisons (removes store/hour/weekend confounders)
    matched["total_attempted"] = matched["completed_orders"] + matched["cancelled_orders"]
    matched["cancel_rate_pct"] = np.where(
        matched["total_attempted"] > 0,
        100.0 * matched["cancelled_orders"] / matched["total_attempted"],
        0.0,
    )
    ctrl_only = matched[~matched["anchor_oos_active"]]
    stratum_ctrl = (
        ctrl_only.groupby(strata_cols)
        .agg(
            ctrl_order_mean=("completed_orders", "mean"),
            ctrl_aov_mean=("conditional_aov", "mean"),
            ctrl_rev_mean=("hourly_revenue", "mean"),
            ctrl_cancel_rate_mean=("cancel_rate_pct", "mean"),
        )
        .reset_index()
    )
    matched = matched.merge(stratum_ctrl, on=strata_cols, how="left")

    trt = matched[matched["anchor_oos_active"]]
    ctrl = matched[~matched["anchor_oos_active"]]

    # Order rate test on stratum-centered hourly order counts
    trt_ord_centered = (trt["completed_orders"] - trt["ctrl_order_mean"]).to_numpy(dtype=np.float64)
    ctrl_ord_centered = (ctrl["completed_orders"] - ctrl["ctrl_order_mean"]).to_numpy(dtype=np.float64)

    t_ord, p_ord_welch = stats.ttest_ind(trt_ord_centered, ctrl_ord_centered, equal_var=False)
    u_ord, p_ord_mw = stats.mannwhitneyu(trt_ord_centered, ctrl_ord_centered, alternative="two-sided")

    # Hourly Store Revenue test on stratum-centered store-hour revenue ($)
    trt_rev_centered = (trt["hourly_revenue"] - trt["ctrl_rev_mean"]).to_numpy(dtype=np.float64)
    ctrl_rev_centered = (ctrl["hourly_revenue"] - ctrl["ctrl_rev_mean"]).to_numpy(dtype=np.float64)

    t_rev, p_rev_welch = stats.ttest_ind(trt_rev_centered, ctrl_rev_centered, equal_var=False)
    u_rev, p_rev_mw = stats.mannwhitneyu(trt_rev_centered, ctrl_rev_centered, alternative="two-sided")

    # Conditional AOV test on stratum-centered AOV (for hours with >= 1 completed order)
    trt_aov_df = trt.dropna(subset=["conditional_aov", "ctrl_aov_mean"])
    ctrl_aov_df = ctrl.dropna(subset=["conditional_aov", "ctrl_aov_mean"])
    trt_aov_centered = (trt_aov_df["conditional_aov"] - trt_aov_df["ctrl_aov_mean"]).to_numpy(dtype=np.float64)
    ctrl_aov_centered = (ctrl_aov_df["conditional_aov"] - ctrl_aov_df["ctrl_aov_mean"]).to_numpy(dtype=np.float64)

    t_aov, p_aov_welch = stats.ttest_ind(trt_aov_centered, ctrl_aov_centered, equal_var=False)
    u_aov, p_aov_mw = stats.mannwhitneyu(trt_aov_centered, ctrl_aov_centered, alternative="two-sided")

    # Matched-weighted means and net hourly revenue Halo impact (avoids basket-splitting double count)
    matched_ctrl_order_rate = float(trt["ctrl_order_mean"].mean())
    matched_trt_order_rate = float(trt["completed_orders"].mean())
    order_rate_delta = matched_trt_order_rate - matched_ctrl_order_rate
    order_rate_pct_change = (order_rate_delta / max(matched_ctrl_order_rate, 1e-9)) * 100.0

    matched_ctrl_aov = float(trt_aov_df["ctrl_aov_mean"].mean()) if not trt_aov_df.empty else 0.0
    matched_trt_aov = float(trt_aov_df["conditional_aov"].mean()) if not trt_aov_df.empty else 0.0
    aov_delta = matched_trt_aov - matched_ctrl_aov
    aov_pct_change = (aov_delta / max(matched_ctrl_aov, 1e-9)) * 100.0

    matched_ctrl_hr_rev = float(trt["ctrl_rev_mean"].mean())
    matched_trt_hr_rev = float(trt["hourly_revenue"].mean())
    hr_rev_delta = matched_trt_hr_rev - matched_ctrl_hr_rev
    hr_rev_pct_change = (hr_rev_delta / max(matched_ctrl_hr_rev, 1e-9)) * 100.0

    matched_ctrl_cancel_pct = float(trt["ctrl_cancel_rate_mean"].mean())
    matched_trt_cancel_pct = float(trt["cancel_rate_pct"].mean())

    stratum_trt = (
        trt.groupby(strata_cols)
        .agg(
            n_hrs=("hourly_revenue", "count"),
            trt_rev_mean=("hourly_revenue", "mean"),
            ctrl_rev_mean=("ctrl_rev_mean", "first"),
        )
        .reset_index()
    )
    net_halo_rev_loss = float(
        np.sum(
            stratum_trt["n_hrs"]
            * np.maximum(0.0, stratum_trt["ctrl_rev_mean"] - stratum_trt["trt_rev_mean"])
        )
    )

    pooled_ord_sd = float(
        np.sqrt(0.5 * (np.var(trt_ord_centered, ddof=1) + np.var(ctrl_ord_centered, ddof=1)))
    )
    pooled_aov_sd = float(
        np.sqrt(0.5 * (np.var(trt_aov_centered, ddof=1) + np.var(ctrl_aov_centered, ddof=1)))
    )
    pooled_rev_sd = float(
        np.sqrt(0.5 * (np.var(trt_rev_centered, ddof=1) + np.var(ctrl_rev_centered, ddof=1)))
    )

    return {
        "matched_treated_hours": int(len(trt)),
        "matched_control_hours": int(len(ctrl)),
        "matched_ctrl_orders_per_hr": round(matched_ctrl_order_rate, 3),
        "matched_trt_orders_per_hr": round(matched_trt_order_rate, 3),
        "order_rate_diff_per_hr": round(order_rate_delta, 3),
        "order_rate_pct_change": round(order_rate_pct_change, 2),
        "order_rate_cohens_d": round(float(order_rate_delta / max(pooled_ord_sd, 1e-9)), 4),
        "order_rate_welch_t": round(float(t_ord), 4),
        "order_rate_welch_p": float(p_ord_welch),
        "order_rate_mw_u": round(float(u_ord), 1),
        "order_rate_mw_p": float(p_ord_mw),
        "matched_ctrl_aov": round(matched_ctrl_aov, 2),
        "matched_trt_aov": round(matched_trt_aov, 2),
        "aov_diff": round(aov_delta, 2),
        "aov_pct_change": round(aov_pct_change, 2),
        "aov_cohens_d": round(float(aov_delta / max(pooled_aov_sd, 1e-9)), 4),
        "aov_welch_t": round(float(t_aov), 4),
        "aov_welch_p": float(p_aov_welch),
        "aov_mw_u": round(float(u_aov), 1),
        "aov_mw_p": float(p_aov_mw),
        "matched_ctrl_hourly_rev": round(matched_ctrl_hr_rev, 2),
        "matched_trt_hourly_rev": round(matched_trt_hr_rev, 2),
        "hourly_rev_diff": round(hr_rev_delta, 2),
        "hourly_rev_pct_change": round(hr_rev_pct_change, 2),
        "hourly_rev_cohens_d": round(float(hr_rev_delta / max(pooled_rev_sd, 1e-9)), 4),
        "hourly_rev_welch_t": round(float(t_rev), 4),
        "hourly_rev_welch_p": float(p_rev_welch),
        "hourly_rev_mw_u": round(float(u_rev), 1),
        "hourly_rev_mw_p": float(p_rev_mw),
        "matched_ctrl_cancel_rate_pct": round(matched_ctrl_cancel_pct, 2),
        "matched_trt_cancel_rate_pct": round(matched_trt_cancel_pct, 2),
        "total_halo_incremental_loss": round(net_halo_rev_loss, 2),
    }


def analyze_substitution_and_halo(
    glm_result: CounterfactualGlmResult,
    seed: int = 42,
) -> SubstitutionAndHaloResult:
    """Combine empirical substitution rates with GLM bootstrap draws and test Anchor-SKU Halo."""
    sub_df = estimate_substitution_rates()
    halo_summary = estimate_anchor_halo_effect()

    rng = np.random.default_rng(seed + 101)
    n_bootstrap = len(glm_result.bootstrap_gross_rev_draws)
    net_boot = np.zeros(n_bootstrap, dtype=np.float64)

    sub_lookup = sub_df.set_index("category").to_dict(orient="index")
    cat_rows: list[dict] = []
    total_gross = 0.0
    total_net = 0.0

    for cat, gross_draws in glm_result.bootstrap_category_rev_draws.items():
        info = sub_lookup.get(
            cat,
            {
                "total_oos_events": 0,
                "substituted_events": 0,
                "viewed_oos_events": 0,
                "abandoned_events": 0,
                "sib_oos_norm_rate": 1.0,
                "no_sib_oos_norm_rate": 1.0,
                "substitution_rate": 0.40,
                "substitution_se": 0.05,
                "sibling_sales_lift_pct": 0.0,
            },
        )
        rho = float(info["substitution_rate"])
        se = float(info["substitution_se"])
        rho_draws = np.clip(rng.normal(rho, se, size=n_bootstrap), 0.0, 0.95)
        net_draws_cat = gross_draws * (1.0 - rho_draws)
        net_boot += net_draws_cat

        gross_cat = float(
            glm_result.oos_predictions.loc[
                glm_result.oos_predictions["category"] == cat,
                "glm_gross_lost_revenue",
            ].sum()
        )
        net_cat = gross_cat * (1.0 - rho)
        total_gross += gross_cat
        total_net += net_cat

        cat_rows.append(
            {
                **info,
                "category": cat,
                "gross_lost_revenue": round(gross_cat, 2),
                "substitution_offset_revenue": round(gross_cat - net_cat, 2),
                "net_lost_revenue": round(net_cat, 2),
            }
        )

    cat_out_df = pd.DataFrame(cat_rows).sort_values("net_lost_revenue", ascending=False).reset_index(drop=True)
    net_totals = {
        "gross_lost_revenue": round(total_gross, 2),
        "substitution_offset_revenue": round(total_gross - total_net, 2),
        "weighted_substitution_rate": round((total_gross - total_net) / max(total_gross, 1e-9), 4),
        "net_lost_revenue_point": round(total_net, 2),
        "net_lost_revenue_ci_95_lower": round(float(np.percentile(net_boot, 2.5)), 2),
        "net_lost_revenue_ci_95_upper": round(float(np.percentile(net_boot, 97.5)), 2),
    }

    return SubstitutionAndHaloResult(
        category_substitution=cat_out_df,
        net_lost_revenue_totals=net_totals,
        net_bootstrap_draws=net_boot,
        halo_summary=halo_summary,
    )
