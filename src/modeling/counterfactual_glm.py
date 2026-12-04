from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
import statsmodels.api as sm

from src.db import get_connection

_BASE_FEATURE_CTE = """
WITH hourly_sales AS (
    SELECT
        o.store_id,
        oi.sku_id,
        date_trunc('hour', o.order_ts AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS hour_ts,
        SUM(oi.qty_sold)::DOUBLE PRECISION AS qty_sold,
        AVG(
            CASE
                WHEN sk.unit_price > 0
                THEN GREATEST(0.0, (sk.unit_price - oi.unit_price_paid) / sk.unit_price)
                ELSE 0.0
            END
        )::DOUBLE PRECISION AS avg_disc_pct
    FROM fact_order_items oi
    JOIN fact_orders o ON oi.order_id = o.order_id
    JOIN dim_skus sk ON oi.sku_id = sk.sku_id
    WHERE o.order_status <> 'cancelled'
    GROUP BY 1, 2, 3
),
store_sku_day_disc AS (
    SELECT
        store_id,
        sku_id,
        (hour_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        MAX(avg_disc_pct)::DOUBLE PRECISION AS day_disc_pct
    FROM hourly_sales
    GROUP BY 1, 2, 3
),
snapshot_obs AS (
    SELECT
        f.store_id,
        st.zone_archetype,
        f.sku_id,
        sk.category,
        sk.is_anchor_sku,
        sk.unit_price::DOUBLE PRECISION AS unit_price,
        f.snapshot_ts,
        (f.snapshot_ts AT TIME ZONE 'UTC')::date AS kpi_date,
        EXTRACT(HOUR FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT AS utc_hr,
        (EXTRACT(DOW FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT IN (0, 6)) AS is_weekend,
        (EXTRACT(DAY FROM f.snapshot_ts AT TIME ZONE 'UTC')::SMALLINT BETWEEN 1 AND 5) AS is_payday,
        f.on_hand_qty,
        COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION) AS qty_sold,
        COALESCE(sd.day_disc_pct, 0.0::DOUBLE PRECISION) AS disc_pct
    FROM fact_inventory_snapshots f
    JOIN dim_dark_stores st ON f.store_id = st.store_id
    JOIN dim_skus sk ON f.sku_id = sk.sku_id
    LEFT JOIN hourly_sales hs
        ON hs.store_id = f.store_id
       AND hs.sku_id = f.sku_id
       AND hs.hour_ts = f.snapshot_ts
    LEFT JOIN store_sku_day_disc sd
        ON sd.store_id = f.store_id
       AND sd.sku_id = f.sku_id
       AND sd.kpi_date = (f.snapshot_ts AT TIME ZONE 'UTC')::date
),
with_hr_baseline AS (
    SELECT
        *,
        -- Leave-one-day-out store-SKU-hour uncensored baseline to avoid same-day leakage
        COALESCE(
            (
                SUM(CASE WHEN on_hand_qty > 0 THEN qty_sold ELSE 0.0 END) OVER (
                    PARTITION BY store_id, sku_id, utc_hr
                )
                - SUM(CASE WHEN on_hand_qty > 0 THEN qty_sold ELSE 0.0 END) OVER (
                    PARTITION BY store_id, sku_id, utc_hr, kpi_date
                )
            )
            / NULLIF(
                (
                    COUNT(CASE WHEN on_hand_qty > 0 THEN 1 END) OVER (
                        PARTITION BY store_id, sku_id, utc_hr
                    )
                    - COUNT(CASE WHEN on_hand_qty > 0 THEN 1 END) OVER (
                        PARTITION BY store_id, sku_id, utc_hr, kpi_date
                    )
                )::DOUBLE PRECISION,
                0.0
            ),
            AVG(CASE WHEN on_hand_qty > 0 THEN qty_sold END) OVER (
                PARTITION BY store_id, sku_id
            ),
            0.0
        ) AS lodo_hr_baseline
    FROM snapshot_obs
),
with_traffic_proxy AS (
    SELECT
        *,
        LEAST(
            2.5::DOUBLE PRECISION,
            GREATEST(
                0.5::DOUBLE PRECISION,
                COALESCE(
                    SUM(CASE WHEN on_hand_qty > 0 THEN qty_sold ELSE 0.0 END) OVER (
                        PARTITION BY store_id, kpi_date
                    )
                    / NULLIF(
                        SUM(CASE WHEN on_hand_qty > 0 THEN lodo_hr_baseline ELSE 0.0 END) OVER (
                            PARTITION BY store_id, kpi_date
                        ),
                        0.0
                    ),
                    1.0
                )
            )
        ) AS traffic_proxy
    FROM with_hr_baseline
)
"""


@dataclass(frozen=True)
class GlmFitSummary:
    category: str
    train_obs: int
    grouped_rows: int
    oos_obs: int
    poisson_aic: float
    negbin_aic: float
    poisson_llf: float
    negbin_llf: float
    poisson_dispersion: float
    negbin_alpha: float
    predicted_lost_units: float
    predicted_gross_lost_revenue: float


@dataclass(frozen=True)
class CounterfactualGlmResult:
    oos_predictions: pd.DataFrame
    category_fit_summaries: list[GlmFitSummary]
    bootstrap_totals: dict[str, dict[str, float]]
    bootstrap_units_draws: np.ndarray
    bootstrap_gross_rev_draws: np.ndarray
    bootstrap_category_rev_draws: dict[str, np.ndarray]


def _fetch_grouped_training_and_oos() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load frequency-grouped uncensored observations and OOS rows strictly from operational tables."""
    temp_sql = (
        "CREATE TEMP TABLE tmp_glm_obs ON COMMIT DROP AS "
        + _BASE_FEATURE_CTE
        + """
        SELECT
            store_id,
            zone_archetype,
            sku_id,
            category,
            is_anchor_sku,
            unit_price,
            snapshot_ts,
            kpi_date,
            utc_hr,
            is_weekend::INTEGER AS is_weekend,
            is_payday::INTEGER AS is_payday,
            ROUND(LN(traffic_proxy)::numeric, 2)::DOUBLE PRECISION AS log_traffic_proxy,
            ROUND(disc_pct::numeric, 2)::DOUBLE PRECISION AS disc_pct,
            on_hand_qty,
            qty_sold::INTEGER AS qty_sold
        FROM with_traffic_proxy;
        """
    )
    train_sql = """
        SELECT
            category,
            store_id,
            zone_archetype,
            sku_id,
            utc_hr,
            is_weekend,
            is_payday,
            log_traffic_proxy,
            disc_pct,
            qty_sold,
            COUNT(*)::BIGINT AS freq_weight
        FROM tmp_glm_obs
        WHERE on_hand_qty > 0
        GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10;
    """
    oos_sql = """
        SELECT
            store_id,
            zone_archetype,
            sku_id,
            category,
            is_anchor_sku,
            unit_price,
            snapshot_ts,
            kpi_date,
            utc_hr,
            is_weekend,
            is_payday,
            log_traffic_proxy,
            disc_pct,
            qty_sold AS observed_qty_sold
        FROM tmp_glm_obs
        WHERE on_hand_qty = 0;
    """
    with get_connection(autocommit=False) as conn:
        conn.execute("SET LOCAL work_mem = '128MB';")
        conn.execute(temp_sql)
        with conn.cursor() as cur:
            cur.execute(train_sql)
            train_cols = [desc.name for desc in cur.description]
            train_rows = cur.fetchall()
        with conn.cursor() as cur:
            cur.execute(oos_sql)
            oos_cols = [desc.name for desc in cur.description]
            oos_rows = cur.fetchall()

    train_df = pd.DataFrame(train_rows, columns=train_cols)
    oos_df = pd.DataFrame(oos_rows, columns=oos_cols)
    return train_df, oos_df


def _build_design_matrix(
    df: pd.DataFrame,
    store_levels: list[int],
    sku_levels: list[int],
    hr_levels: list[int],
    arch_levels: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Construct aligned numeric design matrix for train and OOS prediction splits."""
    n = len(df)
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    names: list[str] = ["intercept"]

    # Store fixed effects (drop first level as reference)
    s_vals = df["store_id"].to_numpy()
    for st in store_levels[1:]:
        cols.append((s_vals == st).astype(np.float64))
        names.append(f"store_{st}")

    # SKU fixed effects (drop first level as reference)
    k_vals = df["sku_id"].to_numpy()
    for sk in sku_levels[1:]:
        cols.append((k_vals == sk).astype(np.float64))
        names.append(f"sku_{sk}")

    # Diurnal hour-of-day fixed effects
    h_vals = df["utc_hr"].to_numpy()
    for hr in hr_levels[1:]:
        cols.append((h_vals == hr).astype(np.float64))
        names.append(f"hr_{hr}")

    # Weekend + Archetype x Weekend interactions
    wknd = df["is_weekend"].to_numpy(dtype=np.float64)
    cols.append(wknd)
    names.append("is_weekend")

    arch_vals = df["zone_archetype"].to_numpy()
    for arch in arch_levels[1:]:
        cols.append(((arch_vals == arch).astype(np.float64)) * wknd)
        names.append(f"arch_{arch}_x_wknd")

    # Payday, promo discount, and log store-day traffic proxy
    cols.append(df["is_payday"].to_numpy(dtype=np.float64))
    names.append("is_payday")

    cols.append(df["disc_pct"].to_numpy(dtype=np.float64))
    names.append("disc_pct")

    cols.append(df["log_traffic_proxy"].to_numpy(dtype=np.float64))
    names.append("log_traffic_proxy")

    return np.column_stack(cols), names


def _estimate_negbin_alpha(
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Cameron-Trivedi auxiliary regression estimate of Negative Binomial dispersion alpha."""
    mu_safe = np.maximum(mu, 1e-6)
    aux_y = ((y - mu_safe) ** 2 - y) / mu_safe
    denom = float(np.sum(weights * (mu_safe ** 2)))
    if denom <= 1e-12:
        return 0.05
    numer = float(np.sum(weights * mu_safe * aux_y))
    alpha_est = numer / denom
    return float(np.clip(alpha_est, 0.01, 2.0))


def run_counterfactual_glm(
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> CounterfactualGlmResult:
    """Fit per-category Negative Binomial GLMs on uncensored hours and run clustered bootstrap."""
    train_df, oos_df = _fetch_grouped_training_and_oos()
    if train_df.empty or oos_df.empty:
        raise RuntimeError("Training or OOS dataset is empty; verify Phase 1 & Phase 2 loaded.")

    rng = np.random.default_rng(seed)

    # Global store-day cluster index across all OOS observations
    oos_df = oos_df.copy()
    cluster_keys = list(zip(oos_df["store_id"], oos_df["kpi_date"], strict=True))
    unique_clusters = sorted(set(cluster_keys))
    cluster_to_idx = {k: i for i, k in enumerate(unique_clusters)}
    oos_df["_cluster_idx"] = [cluster_to_idx[k] for k in cluster_keys]
    n_clusters = len(unique_clusters)

    # Pre-sample multinomial cluster weights once for consistent joint bootstrap across categories
    cluster_mult = rng.multinomial(
        n_clusters,
        np.full(n_clusters, 1.0 / n_clusters),
        size=n_bootstrap,
    ).astype(np.float64)  # (n_bootstrap, n_clusters)

    boot_total_units = np.zeros(n_bootstrap, dtype=np.float64)
    boot_total_rev = np.zeros(n_bootstrap, dtype=np.float64)
    boot_cat_rev: dict[str, np.ndarray] = {}

    oos_preds_parts: list[pd.DataFrame] = []
    fit_summaries: list[GlmFitSummary] = []

    categories = sorted(oos_df["category"].unique().tolist())
    for cat in categories:
        tr_cat = train_df[train_df["category"] == cat].reset_index(drop=True)
        oos_cat = oos_df[oos_df["category"] == cat].reset_index(drop=True)

        store_levels = sorted(tr_cat["store_id"].unique().tolist())
        sku_levels = sorted(tr_cat["sku_id"].unique().tolist())
        hr_levels = sorted(tr_cat["utc_hr"].unique().tolist())
        arch_levels = sorted(tr_cat["zone_archetype"].unique().tolist())

        X_tr, _ = _build_design_matrix(tr_cat, store_levels, sku_levels, hr_levels, arch_levels)
        y_tr = tr_cat["qty_sold"].to_numpy(dtype=np.float64)
        w_tr = tr_cat["freq_weight"].to_numpy(dtype=np.float64)

        # 1. Fit Poisson baseline GLM for dispersion diagnostics & AIC comparison
        pois_model = sm.GLM(
            y_tr,
            X_tr,
            family=sm.families.Poisson(),
            freq_weights=w_tr,
        ).fit(cov_type="HC0", maxiter=100)

        pois_disp = float(pois_model.pearson_chi2 / max(pois_model.df_resid, 1))
        alpha_hat = _estimate_negbin_alpha(y_tr, pois_model.mu, w_tr)

        # 2. Fit Negative Binomial GLM with robust sandwich covariance
        nb_model = sm.GLM(
            y_tr,
            X_tr,
            family=sm.families.NegativeBinomial(alpha=alpha_hat),
            freq_weights=w_tr,
        ).fit(cov_type="HC0", maxiter=100)

        # 3. Predict counterfactual demand for every stockout hour in this category
        X_oos, _ = _build_design_matrix(oos_cat, store_levels, sku_levels, hr_levels, arch_levels)
        beta_hat = np.asarray(nb_model.params, dtype=np.float64)
        cov_hat = np.asarray(nb_model.cov_params(), dtype=np.float64)
        # Ensure positive semi-definite covariance matrix for Monte Carlo draws
        cov_sym = 0.5 * (cov_hat + cov_hat.T)
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        cov_psd = eigvecs @ np.diag(np.maximum(eigvals, 0.0)) @ eigvecs.T

        eta_hat = np.clip(X_oos @ beta_hat, -12.0, 6.0)
        mu_hat = np.exp(eta_hat)
        obs_y = oos_cat["observed_qty_sold"].to_numpy(dtype=np.float64)
        prices = oos_cat["unit_price"].to_numpy(dtype=np.float64)
        lost_units = np.maximum(0.0, mu_hat - obs_y)
        gross_lost_rev = lost_units * prices

        oos_cat_out = oos_cat[
            [
                "store_id",
                "sku_id",
                "snapshot_ts",
                "kpi_date",
                "category",
                "is_anchor_sku",
                "unit_price",
                "observed_qty_sold",
            ]
        ].copy()
        oos_cat_out["glm_expected_demand"] = np.round(mu_hat, 4)
        oos_cat_out["glm_lost_units"] = np.round(lost_units, 4)
        oos_cat_out["glm_gross_lost_revenue"] = np.round(gross_lost_rev, 2)
        oos_preds_parts.append(oos_cat_out)

        fit_summaries.append(
            GlmFitSummary(
                category=cat,
                train_obs=int(w_tr.sum()),
                grouped_rows=int(len(tr_cat)),
                oos_obs=int(len(oos_cat)),
                poisson_aic=round(float(pois_model.aic), 2),
                negbin_aic=round(float(nb_model.aic), 2),
                poisson_llf=round(float(pois_model.llf), 2),
                negbin_llf=round(float(nb_model.llf), 2),
                poisson_dispersion=round(pois_disp, 4),
                negbin_alpha=round(alpha_hat, 4),
                predicted_lost_units=round(float(lost_units.sum()), 2),
                predicted_gross_lost_revenue=round(float(gross_lost_rev.sum()), 2),
            )
        )

        # 4. 1000-iteration clustered bootstrap (parameter draws + store-day cluster resampling)
        beta_draws = rng.multivariate_normal(
            mean=beta_hat,
            cov=cov_psd,
            size=n_bootstrap,
            check_valid="ignore",
        )
        delta_beta = beta_draws - beta_hat[None, :]  # (B, p)

        n_oos_cat = len(oos_cat)
        c_idx = oos_cat["_cluster_idx"].to_numpy(dtype=np.int64)
        cluster_proj = sp.csr_matrix(
            (np.ones(n_oos_cat, dtype=np.float64), (c_idx, np.arange(n_oos_cat))),
            shape=(n_clusters, n_oos_cat),
        )

        cat_boot_rev = np.zeros(n_bootstrap, dtype=np.float64)
        batch_size = 100
        for b_start in range(0, n_bootstrap, batch_size):
            b_end = min(n_bootstrap, b_start + batch_size)
            db_batch = delta_beta[b_start:b_end].T  # (p, bs)
            eta_batch = np.clip(eta_hat[:, None] + (X_oos @ db_batch), -12.0, 6.0)
            lost_batch = np.maximum(0.0, np.exp(eta_batch) - obs_y[:, None])
            rev_batch = lost_batch * prices[:, None]

            cl_units = cluster_proj @ lost_batch  # (n_clusters, bs)
            cl_rev = cluster_proj @ rev_batch  # (n_clusters, bs)
            mult_t = cluster_mult[b_start:b_end].T  # (n_clusters, bs)

            u_draw = np.sum(cl_units * mult_t, axis=0)
            r_draw = np.sum(cl_rev * mult_t, axis=0)
            boot_total_units[b_start:b_end] += u_draw
            boot_total_rev[b_start:b_end] += r_draw
            cat_boot_rev[b_start:b_end] = r_draw

        boot_cat_rev[cat] = cat_boot_rev

    oos_predictions = pd.concat(oos_preds_parts, ignore_index=True)

    point_units = float(oos_predictions["glm_lost_units"].sum())
    point_rev = float(oos_predictions["glm_gross_lost_revenue"].sum())

    bootstrap_totals = {
        "lost_units": {
            "point": round(point_units, 2),
            "ci_95_lower": round(float(np.percentile(boot_total_units, 2.5)), 2),
            "ci_95_upper": round(float(np.percentile(boot_total_units, 97.5)), 2),
            "std_error": round(float(np.std(boot_total_units, ddof=1)), 2),
        },
        "gross_lost_revenue": {
            "point": round(point_rev, 2),
            "ci_95_lower": round(float(np.percentile(boot_total_rev, 2.5)), 2),
            "ci_95_upper": round(float(np.percentile(boot_total_rev, 97.5)), 2),
            "std_error": round(float(np.std(boot_total_rev, ddof=1)), 2),
        },
    }

    return CounterfactualGlmResult(
        oos_predictions=oos_predictions,
        category_fit_summaries=fit_summaries,
        bootstrap_totals=bootstrap_totals,
        bootstrap_units_draws=boot_total_units,
        bootstrap_gross_rev_draws=boot_total_rev,
        bootstrap_category_rev_draws=boot_cat_rev,
    )
