from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from src.data_generator.catalog import GeneratedCatalog, generate_catalog
from src.data_generator.config import (
    ARCHETYPE_DOW_MULTIPLIERS,
    CATEGORY_SUBSTITUTION_RATES,
    DIURNAL_CURVES,
    SimulationConfig,
    get_simulation_config,
)


@dataclass(frozen=True)
class SimulatedDataset:
    config: SimulationConfig
    catalog: GeneratedCatalog
    orders: pd.DataFrame
    order_items: pd.DataFrame
    inventory_snapshots: pd.DataFrame
    replenishment_orders: pd.DataFrame
    oos_app_events: pd.DataFrame
    ground_truth: pd.DataFrame
    summary_stats: dict[str, float | int]


def _consume_fifo(
    lot_qty: np.ndarray,
    lot_exp_hr: np.ndarray,
    consume_vec: np.ndarray,
) -> None:
    """Deduct sold units across active lots in earliest-expiry FIFO order (in-place)."""
    rem = consume_vec.copy()
    active_rows = np.flatnonzero(rem > 0)
    while active_rows.size > 0:
        sub_qty = lot_qty[active_rows]
        sub_exp = lot_exp_hr[active_rows]
        masked_exp = np.where(sub_qty > 0, sub_exp, 1_000_000_000)
        best_slot = np.argmin(masked_exp, axis=1)
        avail = sub_qty[np.arange(active_rows.size), best_slot]
        take = np.minimum(avail, rem[active_rows])
        lot_qty[active_rows, best_slot] -= take
        rem[active_rows] -= take
        # Guard against zero-inventory infinite loop if ever called on empty slots
        made_progress = take > 0
        active_rows = active_rows[made_progress & (rem[active_rows] > 0)]


def _add_fifo_lot(
    lot_qty: np.ndarray,
    lot_exp_hr: np.ndarray,
    row_idx: int,
    qty: int,
    exp_wall_hr: int,
) -> None:
    """Insert a newly received inventory lot into an empty slot (or merge if full)."""
    empty_slots = np.flatnonzero(lot_qty[row_idx] == 0)
    if empty_slots.size > 0:
        slot = int(empty_slots[0])
        lot_qty[row_idx, slot] = qty
        lot_exp_hr[row_idx, slot] = exp_wall_hr
    else:
        # Merge into the newest existing lot if all 16 lot slots are occupied
        slot = int(np.argmax(lot_exp_hr[row_idx]))
        lot_qty[row_idx, slot] += qty
        lot_exp_hr[row_idx, slot] = max(int(lot_exp_hr[row_idx, slot]), exp_wall_hr)


def simulate_operations(
    mode: str = "full",
    seed: int = 42,
) -> SimulatedDataset:
    config = get_simulation_config(mode=mode, seed=seed)
    catalog = generate_catalog(config)
    rng = np.random.default_rng(config.seed)

    stores_meta = catalog.store_metadata.sort_values("store_id").reset_index(drop=True)
    sku_meta = catalog.sku_metadata.sort_values("sku_id").reset_index(drop=True)

    n_stores = len(stores_meta)
    n_skus = len(sku_meta)
    n_hours_day = config.operating_hours_per_day
    n_days = config.num_days
    n_steps = config.total_operating_hours
    n_pairs = n_stores * n_skus

    # 1. Build deterministic UTC operating-hour calendar spine
    day_offsets = np.repeat(np.arange(n_days, dtype=np.int64), n_hours_day)
    hr_offsets = np.tile(np.arange(n_hours_day, dtype=np.int64), n_days)
    wall_hours = day_offsets * 24 + hr_offsets  # hours since start_ts (06:00 Day 0)
    base_unix = int(config.start_ts.timestamp())
    ts_ns = (base_unix + wall_hours * 3600) * 1_000_000_000
    step_timestamps = pd.to_datetime(ts_ns, utc=True)

    dows = step_timestamps.dayofweek.to_numpy(dtype=np.int64)
    doms = step_timestamps.day.to_numpy(dtype=np.int64)

    # 2. Rain surge days & temporary discounts
    candidate_days = np.arange(min(2, n_days - 1), max(3, n_days - 1))
    rain_days = rng.choice(
        candidate_days,
        size=min(config.num_rain_days, len(candidate_days)),
        replace=False,
    )
    rain_day_mask = np.zeros(n_days, dtype=bool)
    rain_day_mask[rain_days] = True
    rain_day_mult = np.ones(n_days, dtype=np.float64)
    rain_day_mult[rain_days] = rng.uniform(1.48, 1.85, size=len(rain_days))

    is_rain_step = rain_day_mask[day_offsets]
    rain_step_mult = rain_day_mult[day_offsets]

    # Store-SKU-Day discounts (~6% active, max 15% so unit_price_paid > unit_cost always holds)
    promo_active_skd = rng.random((n_stores, n_skus, n_days)) < 0.06
    promo_choices = np.array([0.08, 0.10, 0.12, 0.15], dtype=np.float64)
    promo_pct_skd = np.where(
        promo_active_skd,
        rng.choice(promo_choices, size=(n_stores, n_skus, n_days)),
        0.0,
    )
    promo_pct_skt = promo_pct_skd[:, :, day_offsets]
    promo_mult_skt = np.exp(1.35 * promo_pct_skt)

    # 3. Construct non-homogeneous Poisson demand tensor lambda[S, K, T]
    store_mult = stores_meta["base_traffic_multiplier"].to_numpy(dtype=np.float64)[:, None, None]
    sku_base_rate = sku_meta["base_hourly_rate"].to_numpy(dtype=np.float64)[None, :, None]

    # Diurnal curve per SKU across all T steps: shape (1, K, T)
    sku_diurnal_day = np.vstack(
        [DIURNAL_CURVES[cat] for cat in sku_meta["category"]]
    )  # (K, 16)
    sku_diurnal_t = sku_diurnal_day[:, hr_offsets][None, :, :]  # (1, K, T)

    # Archetype DOW multiplier per Store across all T steps: shape (S, 1, T)
    arch_dow_s = np.vstack(
        [ARCHETYPE_DOW_MULTIPLIERS[arch] for arch in stores_meta["zone_archetype"]]
    )  # (S, 7)
    store_dow_t = arch_dow_s[:, dows][:, None, :]  # (S, 1, T)

    # Payday uplift (days 1..5 of month)
    is_payday_t = (doms >= 1) & (doms <= 5)
    payday_cat_mult = np.where(
        sku_meta["category"].isin(["Dairy & Eggs", "Snacks & Beverages", "Staples"]),
        1.18,
        1.08,
    )[None, :, None]
    payday_mult_kt = np.where(is_payday_t[None, None, :], payday_cat_mult, 1.0)

    lambda_skt = (
        sku_base_rate
        * store_mult
        * sku_diurnal_t
        * store_dow_t
        * payday_mult_kt
        * rain_step_mult[None, None, :]
        * promo_mult_skt
    )
    raw_latent_skt = rng.poisson(lambda_skt).astype(np.int32)

    # 4. Precompute lookup vectors for Store-SKU inventory state machine
    sku_ids = sku_meta["sku_id"].to_numpy(dtype=np.int32)
    store_ids = stores_meta["store_id"].to_numpy(dtype=np.int32)
    unit_prices = sku_meta["unit_price"].to_numpy(dtype=np.float64)
    shelf_life_hrs = np.tile(sku_meta["shelf_life_hrs"].to_numpy(dtype=np.int32), n_stores)
    baseline_rop = np.tile(sku_meta["baseline_rop"].to_numpy(dtype=np.int32), n_stores)
    baseline_order_qty = np.tile(sku_meta["baseline_order_qty"].to_numpy(dtype=np.int32), n_stores)
    moq_units = np.tile(sku_meta["moq_units"].to_numpy(dtype=np.int32), n_stores)
    promised_lt_hrs = np.tile(sku_meta["promised_lead_time_hrs"].to_numpy(dtype=np.float64), n_stores)
    is_chronic_delayer = np.tile(sku_meta["is_chronic_delayer"].to_numpy(dtype=bool), n_stores)
    is_snacks_flaw = np.tile(
        (sku_meta["category"] == "Snacks & Beverages").to_numpy(bool),
        n_stores,
    )
    anchor_k_idx = np.flatnonzero(sku_meta["is_anchor_sku"].to_numpy(bool))
    is_anchor_k = sku_meta["is_anchor_sku"].to_numpy(bool)
    non_anchor_k = ~is_anchor_k
    rho_sub_k = np.array(
        [CATEGORY_SUBSTITUTION_RATES[cat] for cat in sku_meta["category"]],
        dtype=np.float64,
    )

    # Sibling SKU lookup within same sub_category (for intra-category substitution)
    subcat_groups: dict[str, list[int]] = defaultdict(list)
    for k_idx, subcat in enumerate(sku_meta["sub_category"]):
        subcat_groups[str(subcat)].append(k_idx)
    sibling_k_map: list[np.ndarray] = []
    for k_idx, subcat in enumerate(sku_meta["sub_category"]):
        sibs = [j for j in subcat_groups[str(subcat)] if j != k_idx]
        sibling_k_map.append(np.array(sibs, dtype=np.int32))

    # Tier map for supplier lead-time sampling
    sup_tier_map = dict(
        zip(
            catalog.suppliers["supplier_id"],
            catalog.suppliers["reliability_tier"],
            strict=True,
        )
    )
    sku_tier = np.tile(
        np.array([sup_tier_map[sid] for sid in sku_meta["supplier_id"]]),
        n_stores,
    )

    # Initial FIFO inventory (staggered realistically across stores/SKUs)
    max_lots = 16
    lot_qty = np.zeros((n_pairs, max_lots), dtype=np.int32)
    lot_exp_hr = np.zeros((n_pairs, max_lots), dtype=np.int32)
    init_qty = np.maximum(
        2,
        np.round(
            baseline_rop + baseline_order_qty * rng.uniform(0.35, 0.85, size=n_pairs)
        ).astype(np.int32),
    )
    # Cap initial stock on ultra-short shelf life items so Day 1 doesn't cause artificial spike
    init_qty = np.where(
        shelf_life_hrs <= 72,
        np.minimum(init_qty, np.maximum(4, baseline_order_qty)),
        init_qty,
    )
    lot_qty[:, 0] = init_qty
    lot_exp_hr[:, 0] = shelf_life_hrs

    on_order_qty = np.zeros(n_pairs, dtype=np.int32)
    open_po_count = np.zeros(n_pairs, dtype=np.int32)
    pending_arrivals: dict[int, list[tuple[int, int, int]]] = defaultdict(list)

    # Pre-allocated output arrays for snapshot & ground-truth tables
    on_hand_skt = np.zeros((n_stores, n_skus, n_steps), dtype=np.int32)
    expired_skt = np.zeros((n_stores, n_skus, n_steps), dtype=np.int32)
    true_latent_skt = raw_latent_skt.copy()
    true_lost_skt = np.zeros((n_stores, n_skus, n_steps), dtype=np.int32)
    sold_total_skt = np.zeros((n_stores, n_skus, n_steps), dtype=np.int32)
    anchor_oos_st = np.zeros((n_stores, n_steps), dtype=np.int32)
    any_oos_st = np.zeros((n_stores, n_steps), dtype=bool)

    po_records: list[tuple] = []
    app_events: list[tuple] = []
    cancelled_orders: list[tuple] = []

    po_id_seq = 1
    event_id_seq = 1
    cust_base = np.arange(n_stores, dtype=np.int64) * 100_000 + 1

    # 5. Step hour-by-hour across operating timeline
    for t in range(n_steps):
        cur_wall_hr = int(wall_hours[t])
        cur_ts = step_timestamps[t]

        # 5a. Receive replenishment POs scheduled at step t
        if t in pending_arrivals:
            for pair_idx, qty_rec, _po_id in pending_arrivals.pop(t):
                _add_fifo_lot(
                    lot_qty,
                    lot_exp_hr,
                    pair_idx,
                    qty_rec,
                    cur_wall_hr + int(shelf_life_hrs[pair_idx]),
                )
                on_order_qty[pair_idx] = max(0, int(on_order_qty[pair_idx]) - qty_rec)
                open_po_count[pair_idx] = max(0, int(open_po_count[pair_idx]) - 1)

        # 5b. Expire aged FIFO lots
        exp_mask = (lot_qty > 0) & (lot_exp_hr <= cur_wall_hr)
        expired_now = (lot_qty * exp_mask).sum(axis=1, dtype=np.int32)
        if np.any(expired_now):
            lot_qty[exp_mask] = 0
        expired_skt[:, :, t] = expired_now.reshape(n_stores, n_skus)

        # 5c. Start-of-hour on-hand inventory
        start_inv_flat = lot_qty.sum(axis=1, dtype=np.int32)
        start_inv_sk = start_inv_flat.reshape(n_stores, n_skus)

        # Anchor-SKU OOS status per store -> Halo suppression on non-anchor demand
        if anchor_k_idx.size > 0:
            anc_oos_cnt = (start_inv_sk[:, anchor_k_idx] == 0).sum(axis=1, dtype=np.int32)
        else:
            anc_oos_cnt = np.zeros(n_stores, dtype=np.int32)
        anchor_oos_st[:, t] = anc_oos_cnt

        demand_sk = raw_latent_skt[:, :, t].copy()
        for s_idx in range(n_stores):
            n_anc_oos = int(anc_oos_cnt[s_idx])
            if n_anc_oos > 0:
                # 12%..20% basket abandonment suppresses complementary non-anchor items
                halo_keep_prob = max(0.80, 1.0 - (0.11 + 0.03 * (n_anc_oos - 1)))
                demand_sk[s_idx, non_anchor_k] = rng.binomial(
                    demand_sk[s_idx, non_anchor_k], halo_keep_prob
                )
        true_latent_skt[:, :, t] = demand_sk

        # 5d. Fulfill primary demand in FIFO order
        sold_primary_flat = np.minimum(demand_sk.ravel(), start_inv_flat)
        unmet_flat = demand_sk.ravel() - sold_primary_flat
        true_lost_skt[:, :, t] = unmet_flat.reshape(n_stores, n_skus)

        _consume_fifo(lot_qty, lot_exp_hr, sold_primary_flat)
        sold_total_sk = sold_primary_flat.reshape(n_stores, n_skus).copy()

        # 5e. Intra-category brand substitution & OOS app event logging
        unmet_sk = unmet_flat.reshape(n_stores, n_skus)
        oos_s_list, oos_k_list = np.nonzero(unmet_sk > 0)
        if oos_s_list.size > 0:
            any_oos_st[oos_s_list, t] = True
            rem_inv_sk = lot_qty.sum(axis=1, dtype=np.int32).reshape(n_stores, n_skus)
            for s_idx, k_idx in zip(oos_s_list.tolist(), oos_k_list.tolist(), strict=True):
                u_cnt = int(unmet_sk[s_idx, k_idx])
                sibs = sibling_k_map[k_idx]
                in_stock_sibs = [j for j in sibs.tolist() if rem_inv_sk[s_idx, j] > 0]
                n_sub = int(rng.binomial(u_cnt, rho_sub_k[k_idx])) if in_stock_sibs else 0
                n_miss = u_cnt - n_sub

                # Route substituted units to in-stock sibling SKU(s)
                if n_sub > 0 and in_stock_sibs:
                    for _ in range(n_sub):
                        avail_sibs = [j for j in in_stock_sibs if rem_inv_sk[s_idx, j] > 0]
                        if not avail_sibs:
                            n_miss += 1
                            continue
                        sub_j = int(avail_sibs[int(rng.integers(0, len(avail_sibs)))])
                        sub_pair = s_idx * n_skus + sub_j
                        _consume_fifo(
                            lot_qty[sub_pair : sub_pair + 1],
                            lot_exp_hr[sub_pair : sub_pair + 1],
                            np.array([1], dtype=np.int32),
                        )
                        rem_inv_sk[s_idx, sub_j] -= 1
                        sold_total_sk[s_idx, sub_j] += 1
                        cust_id = int(
                            cust_base[s_idx] + rng.integers(0, config.customer_pool_per_store)
                        )
                        ev_ts = cur_ts + timedelta(seconds=int(rng.integers(30, 3550)))
                        app_events.append(
                            (
                                event_id_seq,
                                int(store_ids[s_idx]),
                                int(sku_ids[k_idx]),
                                cust_id,
                                ev_ts,
                                "substituted",
                                int(sku_ids[sub_j]),
                            )
                        )
                        event_id_seq += 1

                # Log non-substituted OOS views and session abandonments
                abandon_prob = 0.58 if is_anchor_k[k_idx] else 0.24
                for _ in range(n_miss):
                    cust_id = int(
                        cust_base[s_idx] + rng.integers(0, config.customer_pool_per_store)
                    )
                    ev_ts = cur_ts + timedelta(seconds=int(rng.integers(30, 3550)))
                    if rng.random() < abandon_prob:
                        ev_type = "session_abandoned"
                        # ~45% of session abandonments leave an explicit cancelled checkout order
                        if rng.random() < 0.45:
                            cancelled_orders.append((int(store_ids[s_idx]), cust_id, ev_ts))
                    else:
                        ev_type = "viewed_oos"
                    app_events.append(
                        (
                            event_id_seq,
                            int(store_ids[s_idx]),
                            int(sku_ids[k_idx]),
                            cust_id,
                            ev_ts,
                            ev_type,
                            None,
                        )
                    )
                    event_id_seq += 1

        sold_total_skt[:, :, t] = sold_total_sk

        # 5f. End-of-hour snapshot balance & reorder policy evaluation
        end_inv_flat = lot_qty.sum(axis=1, dtype=np.int32)
        on_hand_skt[:, :, t] = end_inv_flat.reshape(n_stores, n_skus)

        inv_pos = end_inv_flat + on_order_qty
        # Skip PO creation in final 6 hours to keep clean horizon boundary
        if t < n_steps - 6:
            reorder_mask = (inv_pos <= baseline_rop) & (open_po_count < 2)
            reorder_indices = np.flatnonzero(reorder_mask)
            if reorder_indices.size > 0:
                for pair_idx in reorder_indices.tolist():
                    s_idx = pair_idx // n_skus
                    k_idx = pair_idx % n_skus
                    p_lt = float(promised_lt_hrs[pair_idx])
                    tier = str(sku_tier[pair_idx])

                    if bool(is_chronic_delayer[pair_idx]):
                        # Flaw #1: Chronic supplier delays (mean ~2.25x promised, heavy tail)
                        lt_mult = 1.0 + float(rng.gamma(shape=2.1, scale=0.60))
                    elif tier == "Tier-1":
                        lt_mult = float(rng.uniform(0.88, 1.00))
                    else:
                        # Tier-2: occasional small delays (~15% slight slippage), mostly on-time
                        lt_mult = float(np.clip(rng.normal(0.96, 0.08), 0.80, 1.25))

                    # Keep Snacks & Beverages supplier reliably on-time so weekend stockouts
                    # diagnose cleanly as Static ROP Failure
                    if bool(is_snacks_flaw[pair_idx]):
                        lt_mult = min(lt_mult, 1.0)

                    actual_lt_hrs = max(2.0, p_lt * lt_mult)
                    qty_ord = int(max(moq_units[pair_idx], baseline_order_qty[pair_idx]))

                    exp_ts = cur_ts + timedelta(hours=p_lt)
                    act_wall = cur_wall_hr + actual_lt_hrs
                    arr_step = int(np.searchsorted(wall_hours, act_wall, side="left"))

                    if arr_step < n_steps:
                        act_ts = cur_ts + timedelta(hours=actual_lt_hrs)
                        qty_rec = qty_ord
                        pending_arrivals[arr_step].append((pair_idx, qty_rec, po_id_seq))
                    else:
                        act_ts = None
                        qty_rec = 0

                    po_records.append(
                        (
                            po_id_seq,
                            int(store_ids[s_idx]),
                            int(sku_ids[k_idx]),
                            cur_ts,
                            exp_ts,
                            act_ts,
                            qty_ord,
                            qty_rec,
                        )
                    )
                    on_order_qty[pair_idx] += qty_ord
                    open_po_count[pair_idx] += 1
                    po_id_seq += 1

    # 6. Assemble Orders and Order Items cleanly matching exact sold_total_skt
    orders_rows: list[tuple] = []
    item_order_ids: list[np.ndarray] = []
    item_sku_ids: list[np.ndarray] = []
    item_qtys: list[np.ndarray] = []
    item_prices_paid: list[np.ndarray] = []
    item_discounts: list[np.ndarray] = []

    order_id_seq = 1
    for s_idx in range(n_stores):
        st_id = int(store_ids[s_idx])
        c_base = int(cust_base[s_idx])
        for t in range(n_steps):
            qty_vec = sold_total_skt[s_idx, :, t]
            active_k = np.flatnonzero(qty_vec > 0)
            if active_k.size == 0:
                continue

            cur_ts = step_timestamps[t]
            disc_vec = promo_pct_skt[s_idx, active_k, t]
            q_vals = qty_vec[active_k]

            # Break multi-unit SKU sales into realistic 1-2 unit line chunks for multi-SKU baskets
            n_chunks = np.maximum(1, (q_vals + 1) // 2)
            expanded_k = np.repeat(active_k, n_chunks)
            expanded_disc = np.repeat(disc_vec, n_chunks)

            # Distribute exact quantities across chunks without losing a single unit
            chunk_qtys = np.empty(expanded_k.size, dtype=np.int32)
            pos = 0
            for q_total, nc in zip(q_vals.tolist(), n_chunks.tolist(), strict=True):
                base_q, rem_q = divmod(q_total, nc)
                chunk_qtys[pos : pos + rem_q] = base_q + 1
                chunk_qtys[pos + rem_q : pos + nc] = base_q
                pos += nc

            perm = rng.permutation(expanded_k.size)
            expanded_k = expanded_k[perm]
            expanded_disc = expanded_disc[perm]
            chunk_qtys = chunk_qtys[perm]

            # Anchor-SKU OOS induces smaller top-up baskets (~3.9 vs ~4.8 lines/order)
            target_lines = 3.9 if anchor_oos_st[s_idx, t] > 0 else 4.8
            n_orders = max(1, int(round(expanded_k.size / target_lines)))
            n_orders = min(n_orders, expanded_k.size)

            local_ord_idx = (np.arange(expanded_k.size, dtype=np.int64) * n_orders) // expanded_k.size
            unit_p = unit_prices[expanded_k]
            disc_amt = np.round(unit_p * expanded_disc, 2)
            price_paid = np.round(unit_p - disc_amt, 2)
            line_rev = chunk_qtys * price_paid
            order_totals = np.bincount(local_ord_idx, weights=line_rev, minlength=n_orders)

            ord_ids = np.arange(order_id_seq, order_id_seq + n_orders, dtype=np.int64)
            cust_ids = c_base + rng.integers(0, config.customer_pool_per_store, size=n_orders)
            sec_offsets = rng.integers(10, 3580, size=n_orders)
            has_oos_in_hr = bool(any_oos_st[s_idx, t])

            for o_i in range(n_orders):
                status = "partial_oos" if (has_oos_in_hr and (o_i % 4 == 0)) else "delivered"
                orders_rows.append(
                    (
                        int(ord_ids[o_i]),
                        st_id,
                        int(cust_ids[o_i]),
                        cur_ts + timedelta(seconds=int(sec_offsets[o_i])),
                        status,
                        round(float(order_totals[o_i]), 2),
                    )
                )

            item_order_ids.append(ord_ids[local_ord_idx])
            item_sku_ids.append(sku_ids[expanded_k])
            item_qtys.append(chunk_qtys)
            item_prices_paid.append(price_paid)
            item_discounts.append(disc_amt)
            order_id_seq += n_orders

    # Append cancelled orders from session_abandoned events
    for st_id, cust_id, ev_ts in cancelled_orders:
        orders_rows.append((order_id_seq, st_id, cust_id, ev_ts, "cancelled", 0.0))
        order_id_seq += 1

    orders_df = pd.DataFrame(
        orders_rows,
        columns=["order_id", "store_id", "customer_id", "order_ts", "order_status", "basket_total"],
    )

    all_item_order_ids = np.concatenate(item_order_ids)
    all_item_sku_ids = np.concatenate(item_sku_ids)
    all_item_qtys = np.concatenate(item_qtys)
    all_item_prices = np.concatenate(item_prices_paid)
    all_item_discs = np.concatenate(item_discounts)

    order_items_df = pd.DataFrame(
        {
            "order_item_id": np.arange(1, all_item_order_ids.size + 1, dtype=np.int64),
            "order_id": all_item_order_ids,
            "sku_id": all_item_sku_ids,
            "qty_sold": all_item_qtys,
            "unit_price_paid": all_item_prices,
            "discount_amt": all_item_discs,
        }
    )

    # 7. Vectorized construction of 4.32M snapshot & ground-truth DataFrames
    s_grid = np.repeat(store_ids, n_skus * n_steps)
    k_grid = np.tile(np.repeat(sku_ids, n_steps), n_stores)
    ts_str_step = step_timestamps.strftime("%Y-%m-%d %H:%M:%S+00").to_numpy()
    ts_grid = np.tile(ts_str_step, n_pairs)
    rain_grid = np.tile(is_rain_step, n_pairs)

    inventory_snapshots_df = pd.DataFrame(
        {
            "snapshot_id": np.arange(1, s_grid.size + 1, dtype=np.int64),
            "store_id": s_grid,
            "sku_id": k_grid,
            "snapshot_ts": ts_grid,
            "on_hand_qty": on_hand_skt.ravel(),
            "expired_qty_written_off": expired_skt.ravel(),
        }
    )

    ground_truth_df = pd.DataFrame(
        {
            "store_id": s_grid,
            "sku_id": k_grid,
            "snapshot_ts": ts_grid,
            "true_latent_demand": true_latent_skt.ravel(),
            "true_lost_units": true_lost_skt.ravel(),
            "is_rain_surge": rain_grid,
        }
    )

    replenishment_orders_df = pd.DataFrame(
        po_records,
        columns=[
            "po_id",
            "store_id",
            "sku_id",
            "po_created_ts",
            "expected_arrival_ts",
            "actual_arrival_ts",
            "qty_ordered",
            "qty_received",
        ],
    )

    oos_app_events_df = pd.DataFrame(
        app_events,
        columns=[
            "event_id",
            "store_id",
            "sku_id",
            "customer_id",
            "event_ts",
            "event_type",
            "substituted_sku_id",
        ],
    )
    if not oos_app_events_df.empty:
        oos_app_events_df["substituted_sku_id"] = oos_app_events_df["substituted_sku_id"].astype("Int64")

    oos_rate = float((on_hand_skt == 0).mean())
    summary_stats = {
        "mode": config.mode,
        "stores": int(len(catalog.stores)),
        "suppliers": int(len(catalog.suppliers)),
        "skus": int(len(catalog.skus)),
        "orders": int(len(orders_df)),
        "order_items": int(len(order_items_df)),
        "inventory_snapshots": int(len(inventory_snapshots_df)),
        "replenishment_orders": int(len(replenishment_orders_df)),
        "oos_app_events": int(len(oos_app_events_df)),
        "ground_truth_rows": int(len(ground_truth_df)),
        "overall_oos_rate_pct": round(oos_rate * 100.0, 2),
        "total_units_sold": int(sold_total_skt.sum()),
        "total_expired_units": int(expired_skt.sum()),
        "total_true_lost_units": int(true_lost_skt.sum()),
    }

    return SimulatedDataset(
        config=config,
        catalog=catalog,
        orders=orders_df,
        order_items=order_items_df,
        inventory_snapshots=inventory_snapshots_df,
        replenishment_orders=replenishment_orders_df,
        oos_app_events=oos_app_events_df,
        ground_truth=ground_truth_df,
        summary_stats=summary_stats,
    )
