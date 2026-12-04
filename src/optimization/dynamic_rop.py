from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd
from scipy.stats import norm

from src.db import get_connection

SERVICE_LEVEL_MAP: dict[str, float] = {
    "A-X": 0.98,
    "A-Y": 0.95,
    "A-Z": 0.90,
    "B-X": 0.95,
    "B-Y": 0.90,
    "B-Z": 0.85,
    "C-X": 0.85,
    "C-Y": 0.85,
    "C-Z": 0.85,
}


def get_target_service_level(abc_xyz_segment: str, is_anchor_sku: bool) -> float:
    """Return tiered target cycle service level (anchors get 98% minimum)."""
    base = SERVICE_LEVEL_MAP.get(abc_xyz_segment, 0.85)
    if is_anchor_sku:
        return max(base, 0.98)
    return base


def compute_safety_stock_and_rop(
    demand_mean_hr: float,
    demand_std_hr: float,
    lead_time_mean_hrs: float,
    lead_time_std_hrs: float,
    service_level: float,
) -> tuple[int, int, float]:
    """Compute exact dynamic Safety Stock, integer ROP, and Z-score."""
    if not (0.50 <= service_level < 1.0):
        raise ValueError(f"Service level must be in [0.50, 1.0), got {service_level}")
    z_val = float(norm.ppf(service_level))
    d_mean = max(0.0, float(demand_mean_hr))
    d_std = max(0.0, float(demand_std_hr))
    l_mean = max(1.0, float(lead_time_mean_hrs))
    l_std = max(0.0, float(lead_time_std_hrs))

    combined_std = math.sqrt(l_mean * (d_std ** 2) + (d_mean ** 2) * (l_std ** 2))
    safety_stock = z_val * combined_std
    rop = max(1, int(math.ceil((d_mean * l_mean) + safety_stock)))
    return int(math.ceil(safety_stock)), rop, round(z_val, 4)


def compute_capped_order_qty(
    demand_mean_hr: float,
    shelf_life_hrs: int,
    moq_units: int,
    baseline_order_qty: int,
    abc_xyz_segment: str,
    operating_hrs_per_day: int = 16,
    fresh_cover_fraction: float = 0.55,
    cz_max_cover_days: float = 10.0,
) -> tuple[int, int | None]:
    """Enforce perishable shelf-life cap and right-size C-tier slow-mover order quantities."""
    d_mean = max(1e-4, float(demand_mean_hr))
    op_fraction = operating_hrs_per_day / 24.0

    # Baseline target replenishment quantity (~2.5 days of demand for steady items)
    target_cover_op_hrs = 2.5 * operating_hrs_per_day
    dynamic_target = max(2, int(round(d_mean * target_cover_op_hrs)))

    shelf_life_cap: int | None = None
    if shelf_life_hrs <= 336:
        # Convert wall-clock shelf life to selling hours and cap batch size below expiry threshold
        selling_hrs_life = shelf_life_hrs * op_fraction
        shelf_life_cap = max(2, int(math.floor(fresh_cover_fraction * selling_hrs_life * d_mean)))
        # For perishables, split-case replenishment overrides bloated static MOQs when needed
        eff_qty = min(max(2, dynamic_target), shelf_life_cap)
        return eff_qty, shelf_life_cap

    # Non-perishable SKUs: right-size slow-moving C-Y / C-Z MOQs to release dead-stock capital
    if abc_xyz_segment in ("C-Y", "C-Z"):
        cz_cap = max(4, int(round(d_mean * operating_hrs_per_day * cz_max_cover_days)))
        eff_qty = min(max(4, dynamic_target), cz_cap, baseline_order_qty)
        return max(2, eff_qty), None

    # Regular A/B non-perishables respect supplier MOQ while preventing excessive over-ordering
    regular_cap = max(moq_units, int(round(d_mean * operating_hrs_per_day * 7.0)))
    return max(moq_units, min(dynamic_target, regular_cap)), None


@dataclass(frozen=True)
class DynamicPolicyTable:
    policy_df: pd.DataFrame
    service_level_overrides: dict[str, float]


def build_dynamic_rop_policy(
    service_level_overrides: dict[str, float] | None = None,
    lead_time_variance_reduction_pct: float = 0.0,
    remediate_tier3_suppliers: bool = False,
) -> DynamicPolicyTable:
    """Compute per Store-SKU dynamic Safety Stock, ROP, and capped order quantities from PostgreSQL."""
    sl_overrides = dict(SERVICE_LEVEL_MAP)
    if service_level_overrides:
        sl_overrides.update(service_level_overrides)

    sql_query = """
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
    demand_stats AS (
        SELECT
            f.store_id,
            f.sku_id,
            COUNT(*) FILTER (WHERE f.on_hand_qty > 0)::INTEGER AS instock_hrs,
            COALESCE(
                AVG(COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION)) FILTER (WHERE f.on_hand_qty > 0),
                0.0::DOUBLE PRECISION
            ) AS demand_mean_hr,
            COALESCE(
                STDDEV_SAMP(COALESCE(hs.qty_sold, 0.0::DOUBLE PRECISION)) FILTER (WHERE f.on_hand_qty > 0),
                0.0::DOUBLE PRECISION
            ) AS demand_std_hr
        FROM fact_inventory_snapshots f
        LEFT JOIN hourly_sales hs
            ON hs.store_id = f.store_id
           AND hs.sku_id = f.sku_id
           AND hs.hour_ts = f.snapshot_ts
        GROUP BY f.store_id, f.sku_id
    ),
    po_stats_sku AS (
        SELECT
            po.store_id,
            po.sku_id,
            COUNT(*)::INTEGER AS po_count,
            AVG(
                GREATEST(
                    1.0,
                    EXTRACT(EPOCH FROM (po.actual_arrival_ts - po.po_created_ts)) / 3600.0 * (16.0 / 24.0)
                )
            )::DOUBLE PRECISION AS emp_lt_mean_op_hrs,
            COALESCE(
                STDDEV_SAMP(
                    GREATEST(
                        1.0,
                        EXTRACT(EPOCH FROM (po.actual_arrival_ts - po.po_created_ts)) / 3600.0 * (16.0 / 24.0)
                    )
                ),
                1.0
            )::DOUBLE PRECISION AS emp_lt_std_op_hrs
        FROM fact_replenishment_orders po
        WHERE po.actual_arrival_ts IS NOT NULL
        GROUP BY po.store_id, po.sku_id
    ),
    sup_lt_stats AS (
        SELECT
            sk.supplier_id,
            AVG(
                GREATEST(
                    1.0,
                    EXTRACT(EPOCH FROM (po.actual_arrival_ts - po.po_created_ts)) / 3600.0 * (16.0 / 24.0)
                )
            )::DOUBLE PRECISION AS sup_lt_mean_op_hrs,
            COALESCE(
                STDDEV_SAMP(
                    GREATEST(
                        1.0,
                        EXTRACT(EPOCH FROM (po.actual_arrival_ts - po.po_created_ts)) / 3600.0 * (16.0 / 24.0)
                    )
                ),
                1.0
            )::DOUBLE PRECISION AS sup_lt_std_op_hrs
        FROM fact_replenishment_orders po
        JOIN dim_skus sk ON po.sku_id = sk.sku_id
        WHERE po.actual_arrival_ts IS NOT NULL
        GROUP BY sk.supplier_id
    )
    SELECT
        abc.store_id,
        abc.store_code,
        abc.zone_archetype,
        st.opening_hr,
        st.closing_hr,
        st.rack_capacity_units,
        st.cold_storage_cap,
        abc.sku_id,
        abc.sku_code,
        abc.sku_name,
        abc.category,
        abc.is_anchor_sku,
        abc.abc_class,
        abc.xyz_class,
        abc.abc_xyz_segment,
        sk.unit_price::DOUBLE PRECISION AS unit_price,
        sk.unit_cost::DOUBLE PRECISION AS unit_cost,
        sk.shelf_life_hrs,
        sk.storage_type,
        sk.supplier_id,
        sup.supplier_name,
        sup.reliability_tier,
        sup.promised_lead_time_hrs::DOUBLE PRECISION AS promised_lt_wall_hrs,
        sup.moq_units,
        sk.baseline_rop,
        sk.baseline_order_qty,
        ds.demand_mean_hr,
        ds.demand_std_hr,
        COALESCE(ps.emp_lt_mean_op_hrs, sls.sup_lt_mean_op_hrs, sup.promised_lead_time_hrs * (16.0 / 24.0)) AS emp_lt_mean_op_hrs,
        COALESCE(ps.emp_lt_std_op_hrs, sls.sup_lt_std_op_hrs, 1.5) AS emp_lt_std_op_hrs
    FROM mv_abc_xyz_matrix abc
    JOIN dim_dark_stores st ON abc.store_id = st.store_id
    JOIN dim_skus sk ON abc.sku_id = sk.sku_id
    JOIN dim_suppliers sup ON sk.supplier_id = sup.supplier_id
    JOIN demand_stats ds ON abc.store_id = ds.store_id AND abc.sku_id = ds.sku_id
    LEFT JOIN po_stats_sku ps ON abc.store_id = ps.store_id AND abc.sku_id = ps.sku_id
    LEFT JOIN sup_lt_stats sls ON sk.supplier_id = sls.supplier_id
    ORDER BY abc.store_id, abc.sku_id;
    """

    with get_connection(autocommit=False) as conn:
        conn.execute("SET LOCAL work_mem = '128MB';")
        with conn.cursor() as cur:
            cur.execute(sql_query)
            cols = [d.name for d in cur.description]
            df = pd.DataFrame(cur.fetchall(), columns=cols)

    if df.empty:
        raise RuntimeError("mv_abc_xyz_matrix is empty; run Phase 2 before Phase 4.")

    lt_var_scale = max(0.0, 1.0 - (lead_time_variance_reduction_pct / 100.0))

    records: list[dict] = []
    for row in df.to_dict(orient="records"):
        op_hrs_day = int(row["closing_hr"] - row["opening_hr"])
        op_frac = op_hrs_day / 24.0
        seg = str(row["abc_xyz_segment"])
        is_anchor = bool(row["is_anchor_sku"])

        # Determine service level using segment + optional dashboard override
        base_alpha = sl_overrides.get(seg, sl_overrides.get(seg[0], 0.85))
        if is_anchor:
            target_alpha = max(base_alpha, sl_overrides.get("A-X", 0.98))
        else:
            target_alpha = base_alpha

        lt_mean = float(row["emp_lt_mean_op_hrs"])
        lt_std = float(row["emp_lt_std_op_hrs"]) * lt_var_scale

        # Policy C: Remediate Tier-3 chronic suppliers to Tier-1/2 SLA lead times
        if remediate_tier3_suppliers and str(row["reliability_tier"]) == "Tier-3":
            lt_mean = float(row["promised_lt_wall_hrs"]) * op_frac * 0.96
            lt_std = max(0.5, float(row["promised_lt_wall_hrs"]) * op_frac * 0.08)

        ss, dyn_rop, z_val = compute_safety_stock_and_rop(
            demand_mean_hr=float(row["demand_mean_hr"]),
            demand_std_hr=float(row["demand_std_hr"]),
            lead_time_mean_hrs=lt_mean,
            lead_time_std_hrs=lt_std,
            service_level=target_alpha,
        )

        # For short-shelf-life perishables under unfixed erratic lead times, guard ROP against massive overstock
        shelf_life = int(row["shelf_life_hrs"])
        if shelf_life <= 168:
            selling_life = shelf_life * op_frac
            max_rop_fresh = max(3, int(math.ceil(0.85 * selling_life * max(float(row["demand_mean_hr"]), 0.05))))
            dyn_rop = min(dyn_rop, max_rop_fresh)

        eff_order_qty, shelf_cap = compute_capped_order_qty(
            demand_mean_hr=float(row["demand_mean_hr"]),
            shelf_life_hrs=shelf_life,
            moq_units=int(row["moq_units"]),
            baseline_order_qty=int(row["baseline_order_qty"]),
            abc_xyz_segment=seg,
            operating_hrs_per_day=op_hrs_day,
        )

        records.append(
            {
                **row,
                "target_service_level": round(target_alpha, 4),
                "z_score": z_val,
                "effective_lt_mean_op_hrs": round(lt_mean, 3),
                "effective_lt_std_op_hrs": round(lt_std, 3),
                "dynamic_safety_stock": ss,
                "dynamic_rop": dyn_rop,
                "dynamic_order_qty": eff_order_qty,
                "perishable_shelf_cap": shelf_cap,
            }
        )

    policy_df = pd.DataFrame(records)
    return DynamicPolicyTable(policy_df=policy_df, service_level_overrides=sl_overrides)
