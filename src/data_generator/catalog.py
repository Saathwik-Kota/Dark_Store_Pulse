from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_generator.config import SimulationConfig


@dataclass(frozen=True)
class GeneratedCatalog:
    stores: pd.DataFrame
    store_metadata: pd.DataFrame
    suppliers: pd.DataFrame
    skus: pd.DataFrame
    sku_metadata: pd.DataFrame


_STORE_TEMPLATES: list[tuple[str, str, str, str, int, int, float]] = [
    ("DS-01", "Indiranagar South Dark Store", "High-Density Residential", "North Metro", 10500, 3200, 1.12),
    ("DS-02", "Whitefield Tech Park Hub", "Tech/Office Corridor", "East Tech", 11000, 3000, 1.08),
    ("DS-03", "Koramangala Residential Node", "High-Density Residential", "South Hub", 10800, 3400, 1.15),
    ("DS-04", "Central Station Express", "Transit/Student Hub", "Central Core", 9200, 2600, 1.05),
    ("DS-05", "Outer Ring Tech Mile", "Tech/Office Corridor", "East Tech", 10600, 2900, 1.02),
    ("DS-06", "HSR Sector 2 Micro-FC", "High-Density Residential", "South Hub", 10200, 3100, 1.06),
    ("DS-07", "University Plaza Hub", "Transit/Student Hub", "North Metro", 9000, 2500, 0.98),
    ("DS-08", "Cyber Gateway Fulfill", "Tech/Office Corridor", "Central Core", 10400, 2800, 1.00),
    ("DS-09", "Jayanagar Family Pantry", "High-Density Residential", "South Hub", 9800, 3000, 0.96),
    ("DS-10", "Metro Interchange Node", "Transit/Student Hub", "North Metro", 9400, 2700, 1.04),
]

# (supplier_id, name, category, promised_lt_hrs, moq_units, reliability_tier, is_chronic_delay_internal)
_SUPPLIER_TEMPLATES: list[tuple[int, str, str, float, int, str, bool]] = [
    (1, "Heritage Dairy Farms", "Dairy & Eggs", 12.0, 12, "Tier-3", True),
    (2, "GreenValley Fresh Co", "Fresh Produce", 14.0, 10, "Tier-3", True),
    (3, "PureCrest Creamery", "Dairy & Eggs", 12.0, 10, "Tier-1", False),
    (4, "Urban Orchard Direct", "Fresh Produce", 14.0, 12, "Tier-2", False),
    (5, "Artisan Oven Guild", "Bakery", 8.0, 8, "Tier-1", False),
    (6, "DailyCrust Bakery", "Bakery", 10.0, 10, "Tier-2", False),
    (7, "SparkBev Distributors", "Snacks & Beverages", 18.0, 12, "Tier-1", False),
    (8, "CrunchTime Snacks", "Snacks & Beverages", 20.0, 14, "Tier-2", False),
    (9, "Metro Refreshments", "Snacks & Beverages", 16.0, 12, "Tier-1", False),
    (10, "GoldenGrain Staples", "Staples", 24.0, 10, "Tier-1", False),
    (11, "PantryCore Foods", "Staples", 26.0, 12, "Tier-2", False),
    (12, "GourmetWorld Imports", "Staples", 36.0, 48, "Tier-2", False),
    (13, "CarePlus Essentials", "Personal Care", 24.0, 8, "Tier-1", False),
    (14, "PureBody Naturals", "Personal Care", 28.0, 10, "Tier-2", False),
    (15, "LuxeCare Specialty", "Personal Care", 36.0, 42, "Tier-2", False),
]

# Subcategory blueprints: (category, sub_category, storage_type, shelf_life_range_hrs, base_price_range)
_SUBCATEGORY_BLUEPRINTS: list[tuple[str, str, str, tuple[int, int], tuple[float, float]]] = [
    ("Dairy & Eggs", "Fresh Milk", "Chilled", (48, 72), (1.80, 3.20)),
    ("Dairy & Eggs", "Eggs", "Chilled", (120, 168), (2.40, 4.50)),
    ("Dairy & Eggs", "Yogurt & Curd", "Chilled", (72, 120), (1.50, 3.60)),
    ("Dairy & Eggs", "Artisan Cheese & Butter", "Chilled", (144, 240), (3.80, 8.90)),
    ("Fresh Produce", "Daily Essentials Veg", "Chilled", (72, 120), (1.20, 2.80)),
    ("Fresh Produce", "Fresh Fruits", "Chilled", (72, 144), (1.80, 4.90)),
    ("Fresh Produce", "Leafy Greens & Herbs", "Chilled", (48, 72), (1.30, 3.40)),
    ("Fresh Produce", "Exotic Produce", "Chilled", (60, 96), (3.50, 7.50)),
    ("Bakery", "Daily Breads", "Ambient", (72, 96), (1.60, 3.40)),
    ("Bakery", "Buns & Breakfast", "Ambient", (72, 96), (1.90, 3.80)),
    ("Bakery", "Artisan Pastries", "Chilled", (48, 72), (2.80, 6.20)),
    ("Snacks & Beverages", "Potato Chips & Crisps", "Ambient", (2160, 4320), (1.40, 3.50)),
    ("Snacks & Beverages", "Carbonated Drinks", "Chilled", (2880, 5760), (1.20, 2.90)),
    ("Snacks & Beverages", "Energy & Iced Tea", "Chilled", (2880, 5760), (1.80, 3.90)),
    ("Snacks & Beverages", "Cookies & Chocolates", "Ambient", (2880, 5760), (1.60, 4.80)),
    ("Snacks & Beverages", "Healthy Nuts & Bars", "Ambient", (2160, 4320), (2.90, 7.20)),
    ("Staples", "Bottled Water", "Ambient", (4320, 8760), (0.90, 2.40)),
    ("Staples", "Rice & Grains", "Ambient", (4320, 8760), (3.20, 9.50)),
    ("Staples", "Cooking Oils & Ghee", "Ambient", (4320, 8760), (4.50, 12.50)),
    ("Staples", "Specialty Sauces & Condiments", "Ambient", (2880, 5760), (3.40, 8.80)),
    ("Personal Care", "Oral & Bath Care", "Ambient", (5760, 8760), (2.50, 6.50)),
    ("Personal Care", "Hygiene & Paper", "Ambient", (5760, 8760), (2.20, 5.90)),
    ("Personal Care", "Niche Skin & Grooming", "Ambient", (4320, 8760), (5.50, 14.50)),
]

_BRANDS = [
    "FreshNest", "UrbanHarvest", "DailyGood", "VelvetPeak",
    "PureRoot", "BiteCraft", "CrispWave", "PrimePantry",
]


def _build_full_sku_specs(rng: np.random.Generator) -> list[dict]:
    """Generate 150 balanced SKUs across 6 categories with explicit operational profiles."""
    category_counts = {
        "Dairy & Eggs": 25,
        "Fresh Produce": 25,
        "Bakery": 20,
        "Snacks & Beverages": 35,
        "Staples": 25,
        "Personal Care": 20,
    }
    subcats_by_cat: dict[str, list[tuple[str, str, str, tuple[int, int], tuple[float, float]]]] = {}
    for bp in _SUBCATEGORY_BLUEPRINTS:
        subcats_by_cat.setdefault(bp[0], []).append(bp)

    anchor_targets = {
        "Dairy & Eggs": 4,
        "Fresh Produce": 4,
        "Bakery": 3,
        "Snacks & Beverages": 2,
        "Staples": 2,
        "Personal Care": 0,
    }

    specs: list[dict] = []
    sku_counter = 1
    for cat, count in category_counts.items():
        bps = subcats_by_cat[cat]
        anchors_left = anchor_targets[cat]
        for idx in range(count):
            bp = bps[idx % len(bps)]
            _, sub_cat, storage, (sl_min, sl_max), (p_min, p_max) = bp

            # Velocity & operational profile assignment
            is_anchor = idx < anchors_left
            is_cz_bloated = idx >= int(count * 0.78)  # bottom ~22% slow specialty C-tier SKUs
            is_fast = is_anchor or (idx < int(count * 0.25))
            is_medium = (not is_fast) and (not is_cz_bloated)

            if is_fast:
                base_rate = float(rng.uniform(0.95, 1.85))
                tier_tag = "fast"
            elif is_medium:
                base_rate = float(rng.uniform(0.30, 0.72))
                tier_tag = "medium"
            else:
                base_rate = float(rng.uniform(0.05, 0.12))
                tier_tag = "slow_bloated"

            # Assign suppliers so Flaw #1 hits fast/medium Dairy & Fresh SKUs via Suppliers 1 & 2
            if cat == "Dairy & Eggs":
                supplier_id = 1 if (idx % 2 == 0 or is_anchor) else 3
            elif cat == "Fresh Produce":
                supplier_id = 2 if (idx % 2 == 0 or is_anchor) else 4
            elif cat == "Bakery":
                supplier_id = 5 if idx % 2 == 0 else 6
            elif cat == "Snacks & Beverages":
                supplier_id = [7, 8, 9][idx % 3]
            elif cat == "Staples":
                supplier_id = 12 if is_cz_bloated else (10 if idx % 2 == 0 else 11)
            else:
                supplier_id = 15 if is_cz_bloated else (13 if idx % 2 == 0 else 14)

            sup_row = next(s for s in _SUPPLIER_TEMPLATES if s[0] == supplier_id)
            promised_lt = sup_row[3]
            moq = sup_row[4]

            price = round(float(rng.uniform(p_min, p_max)), 2)
            margin_pct = float(rng.uniform(0.25, 0.42))
            cost = round(price * (1.0 - margin_pct), 2)
            shelf_life = int(rng.integers(sl_min, sl_max + 1))
            # Round shelf life to clean 12h multiples for realism
            shelf_life = max(48, int(round(shelf_life / 12.0) * 12))

            brand = _BRANDS[(idx + sku_counter) % len(_BRANDS)]
            sku_name = f"{brand} {sub_cat} #{idx + 1:02d}"
            if is_anchor:
                sku_name = f"{brand} Essential {sub_cat} #{idx + 1:02d}"

            # Calibrate baseline static ROP and order quantity with realistic operational flaws
            # Note: 16 operating hrs/day -> promised_lt in wall-clock hrs ~ 0.67 * operating hrs
            eff_lt_op_hrs = promised_lt * (16.0 / 24.0)
            expected_lt_demand = base_rate * eff_lt_op_hrs

            if cat == "Snacks & Beverages" and (is_fast or idx % 3 == 0):
                # Flaw #2: Static flat-average ROP ignoring 2.5x+ evening/weekend peak
                baseline_rop = max(2, int(round(expected_lt_demand * 0.48)))
                baseline_order_qty = max(moq, int(round(base_rate * 36)))
            elif is_cz_bloated:
                # Flaw #3: Excessive MOQs / over-ordering on slow-moving C-tier specialty SKUs
                baseline_rop = max(4, int(round(expected_lt_demand * 2.2 + 4)))
                if shelf_life <= 240:
                    baseline_order_qty = max(moq, int(rng.integers(32, 54)))
                else:
                    baseline_order_qty = max(moq, int(rng.integers(48, 84)))
            elif is_fast:
                # Fast Dairy/Fresh/Bakery/Staples: moderate static ROP (vulnerable to Supplier Delay)
                baseline_rop = max(4, int(round(expected_lt_demand * 1.15 + 3)))
                if shelf_life <= 168:
                    baseline_order_qty = max(moq, int(round(base_rate * 26)))
                else:
                    baseline_order_qty = max(moq, int(round(base_rate * 48)))
            else:
                baseline_rop = max(3, int(round(expected_lt_demand * 1.35 + 3)))
                if shelf_life <= 168:
                    baseline_order_qty = max(moq, int(round(base_rate * 28)))
                else:
                    baseline_order_qty = max(moq, int(round(base_rate * 56)))

            specs.append(
                {
                    "sku_id": sku_counter,
                    "sku_code": f"SKU-{sku_counter:04d}",
                    "sku_name": sku_name,
                    "category": cat,
                    "sub_category": sub_cat,
                    "brand": brand,
                    "is_anchor_sku": is_anchor,
                    "unit_price": price,
                    "unit_cost": cost,
                    "shelf_life_hrs": shelf_life,
                    "storage_type": storage,
                    "supplier_id": supplier_id,
                    "baseline_rop": baseline_rop,
                    "baseline_order_qty": baseline_order_qty,
                    "base_hourly_rate": round(base_rate, 4),
                    "velocity_profile": tier_tag,
                }
            )
            sku_counter += 1
    return specs


def _select_test_subset(full_specs: list[dict]) -> list[dict]:
    """Pick 20 representative SKUs matching the full portfolio velocity mix & flaws."""
    selected: list[dict] = []
    by_cat: dict[str, list[dict]] = {}
    for row in full_specs:
        by_cat.setdefault(row["category"], []).append(row)

    # 20 SKUs across 6 categories: 5 fast (incl. anchors), 11 medium, 4 slow_bloated (~25/55/20%)
    quotas = {
        "Dairy & Eggs": (1, 2, 1),
        "Fresh Produce": (1, 2, 1),
        "Bakery": (1, 1, 0),
        "Snacks & Beverages": (1, 2, 1),
        "Staples": (1, 2, 1),
        "Personal Care": (0, 2, 0),
    }
    for cat, (n_fast, n_med, n_slow) in quotas.items():
        rows = by_cat[cat]
        fast_rows = [r for r in rows if r["velocity_profile"] == "fast"]
        med_rows = [r for r in rows if r["velocity_profile"] == "medium"]
        slow_rows = [r for r in rows if r["velocity_profile"] == "slow_bloated"]
        chosen = fast_rows[:n_fast] + med_rows[:n_med] + slow_rows[:n_slow]
        selected.extend(chosen)

    # Re-index sku_id cleanly 1..20 while preserving supplier_id references
    remapped: list[dict] = []
    for new_id, item in enumerate(selected, start=1):
        copy = dict(item)
        copy["sku_id"] = new_id
        copy["sku_code"] = f"SKU-{new_id:04d}"
        remapped.append(copy)
    return remapped


def generate_catalog(config: SimulationConfig) -> GeneratedCatalog:
    rng = np.random.default_rng(config.seed)

    # 1. Dark stores
    store_rows = []
    for idx, tpl in enumerate(_STORE_TEMPLATES[: config.num_stores], start=1):
        code, name, archetype, cluster, rack_cap, cold_cap, traffic_mult = tpl
        store_rows.append(
            {
                "store_id": idx,
                "store_code": code,
                "store_name": name,
                "zone_archetype": archetype,
                "city_cluster": cluster,
                "rack_capacity_units": rack_cap,
                "cold_storage_cap": cold_cap,
                "opening_hr": config.opening_hr,
                "closing_hr": config.closing_hr,
                "base_traffic_multiplier": traffic_mult,
            }
        )
    stores_df = pd.DataFrame(store_rows)

    # 2. Full SKU spec (generated deterministically first, subsetted cleanly for test mode)
    full_specs = _build_full_sku_specs(rng)
    sku_specs = full_specs if config.mode == "full" else _select_test_subset(full_specs)

    used_supplier_ids = {s["supplier_id"] for s in sku_specs}
    supplier_rows = [
        {
            "supplier_id": sid,
            "supplier_name": name,
            "primary_category": cat,
            "promised_lead_time_hrs": plt_hrs,
            "moq_units": moq,
            "reliability_tier": tier,
            "is_chronic_delayer": is_chronic,
        }
        for sid, name, cat, plt_hrs, moq, tier, is_chronic in _SUPPLIER_TEMPLATES
        if config.mode == "full" or sid in used_supplier_ids
    ]
    suppliers_df = pd.DataFrame(supplier_rows)

    sku_meta_df = pd.DataFrame(sku_specs)

    stores_db = stores_df.drop(columns=["base_traffic_multiplier"])
    suppliers_db = suppliers_df.drop(columns=["is_chronic_delayer"])
    skus_db = sku_meta_df.drop(columns=["base_hourly_rate", "velocity_profile"])

    return GeneratedCatalog(
        stores=stores_db,
        store_metadata=stores_df,
        suppliers=suppliers_db,
        skus=skus_db,
        sku_metadata=pd.merge(
            sku_meta_df,
            suppliers_df[["supplier_id", "promised_lead_time_hrs", "moq_units", "is_chronic_delayer"]],
            on="supplier_id",
            how="left",
        ),
    )
