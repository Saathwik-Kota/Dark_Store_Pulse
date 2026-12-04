# Executive Memorandum — DarkStore Pulse Inventory & Availability Audit

**To:** Vice President of Operations, Quick-Commerce Fulfillment  
**From:** Senior Data Science & Analytics Engineering  
**Subject:** Recovering **\$667.2k** per Half-Year (**\$1.35M Annualized**) via Dynamic Safety Stock Optimization & Perishable Supplier SLA Remediation  
**Scope:** 180 Operating Days (`2026-01-01` – `2026-06-29`) · 10 Dark Stores · 150 SKUs · 4,320,000 Store-SKU-Hours

---

## 1. Executive Summary

Across our 10-store network over the past 180 days, headline unweighted On-Shelf Availability (OSA) stood at **92.01%** (`7.99%` stockout rate across `345,313` store-SKU-hours and `39,578` discrete stockout episodes). However, unweighted availability masks severe revenue and customer-retention damage concentrated in peak hours and high-velocity staples:

* **Direct Counterfactual Revenue Loss:** An uncensored Negative Binomial GLM estimates **`$823,129`** in gross lost demand revenue (`95% CI: $792.3k–$856.3k`). Accounting for empirical intra-category brand substitution (`39.64%` weighted recapture, saving `$326,259`), **net direct lost revenue is `$496,870`** (`95% CI: $478.7k–$516.3k`).
* **Anchor-SKU Halo Erosion:** When essential anchor items (milk, eggs, bread, staple produce) stock out, shoppers fragment baskets (`-19.82%` conditional AOV: `$26.49` to `$21.24`, Welch $p < 10^{-300}$) and abandon checkouts (`1.34%` to `5.01%` cancellation rate), eroding an incremental **`$1,113,910`** in store-hour revenue (`-12.77%` revenue/hr across `21,763` matched store-hours, $p = 6.59 \times 10^{-285}$).
* **Simultaneous Perishable Spoilage Crisis:** While fast-moving categories suffer `17%–19%` stockout rates, static MOQ bloat on slow-moving C-Y/C-Z SKUs drove **`$540,679`** in historical perishable write-offs (`247,007` expired units) — **`92.5%` (`$499,972`)** concentrated in C-Y and C-Z items averaging `15.3` to `29.3` Days of Inventory on Hand (DOH).

**Recommendation:** Deploying our **Dynamic ABC-XYZ Safety Stock & Perishable-Cap Policy (Policy B)** recovers **`$606,101`** in 180-day net profit (`$1.23M` annualized) and lifts demand-weighted OSA by `+7.54` pts. Pairing it with SLA remediation of two chronically late dairy and produce suppliers **(Policy C)** lifts net profit recovery to **`$667,163`** (`$1.35M` annualized), pushes demand-weighted OSA to **`98.85%`**, cuts spoilage by **`87.6%`** (`-$525,875`), and releases **`25.6%`** (`-$25,299`) of average working capital.

---

## 2. Diagnostic Findings: Where & Why We Lose Margin

### A. Root-Cause Attribution (Gaps-and-Islands SQL Engine)
1. **Supplier Lead-Time Delays (`71.2%` of OOS hours | `20,730` episodes | `245,796` hrs | avg `11.86h`):** Driven disproportionately by two `Tier-3` suppliers (*Heritage Dairy Farms* and *GreenValley Fresh Co*) whose deliveries average **`+16.37 hrs` late** compared to `-0.94 hrs` / `-0.75 hrs` for `Tier-1` / `Tier-2` vendors. This leaves `Fresh Produce` at `78.65%` and `Dairy & Eggs` at `81.01%` demand-weighted OSA.
2. **Static ROP Calibration Failures (`28.5%` of OOS hours | `18,707` episodes | `98,521` hrs | avg `5.27h`):** Flat average reorder thresholds miss `2.5x–2.85x` evening (`19:00–21:00 UTC`) and weekend demand surges in `Snacks & Beverages` (`9,364` episodes, `51,438` OOS hours) and `Bakery` (`4,544` episodes).
3. **Acute Demand Shocks (`0.3%` of OOS hours | `141` episodes | `996` hrs):** Extreme localized spikes exceeding trailing 28-day $\mu + 2\sigma$ (primarily during 10 heavy-rain surge days).

### B. The C-Z Dead-Stock & Spoilage Paradox
Portfolio segmentation via the 9-cell **ABC-XYZ Matrix** (using uncensored in-stock daily CV so stockout zeros do not inflate volatility) exposes severe capital misallocation:
* **`A-X` Core Drivers (`623` Store-SKUs):** Hold just `1.59` avg DOH and absorb **`$613,181`** in SQL gross lost revenue due to thin safety buffers.
* **`C-Y` & `C-Z` Slow Movers (`372` Store-SKUs):** Sit at `15.25` and `29.33` avg DOH (`158` flagged above `21` DOH), burning **`$499,972`** in expiry write-offs (`$344,341` in `C-Y`; `$155,631` in `C-Z`) while incurring only `$53,553` in gross lost revenue.

---

## 3. Model Credibility & Ground-Truth Validation

To ensure executive recommendations rest on unbiased demand estimates rather than censored POS averages, we benchmarked **Tier-1 SQL Rolling Seasonal Baselines** against our **Tier-2 Uncensored Negative Binomial GLM** (with store/SKU/hour fixed effects, `zone_archetype × weekend` interactions, payday/promo indicators, and a Leave-One-Day-Out in-stock traffic surge proxy) against isolated latent demand (`_ground_truth_latent_demand`):

| Evaluation Slice | Observations | Tier-1 SQL WAPE | Tier-2 GLM WAPE | WAPE Reduction | GLM MAE | GLM Bias |
|---|---:|---:|---:|---:|---:|---:|
| **Overall Hourly** | `345,313` | `88.71%` | **`78.60%`** | **`-10.11 pts`** | `0.6134` | `+1.71%` |
| **Category Peak Hours** | `87,330` | `72.38%` | **`62.89%`** | **`-9.49 pts`** | `0.8444` | `+0.30%` |
| **Rain-Surge Days** | `34,707` | `80.99%` | **`65.94%`** | **`-15.05 pts`** | `0.8155` | `+7.18%` |
| **Daily Store-Category** | `8,253` | `16.03%` | **`13.65%`** | **`-2.38 pts`** | `4.4560` | `+1.71%` |

*Notes:* At the single-hour Store-SKU cell (`mean = 0.78` units/hr), discrete Poisson arrival variance imposes an irreducible ~75% Bayes WAPE floor; aggregated at operational Store-Category-Day planning granularity, GLM WAPE reaches **`13.65%`** with **`+1.71%`** portfolio bias (`274,101` predicted vs. `269,494` true lost units).

---

## 4. Prioritized 90-Day Rollout Roadmap

1. **Days 1–30 — Immediate Working Capital & Snack ROP Quick Wins (Zero Capex):**
   * Deploy automated SQL/Python **perishable shelf-life batch caps** (`<= 55%` of selling life) across `Bakery`, `Fresh Produce`, and `Dairy & Eggs`, and cut slow-moving C-Y/C-Z replenishment lots to `<= 10` days of cover (`-$20.7k` inventory capital, `-$469.8k` spoilage).
   * Recalibrate static ROPs on evening/weekend `Snacks & Beverages` SKUs (`95%–98%` target CSL for `A-X` & Anchor items), eliminating Friday–Sunday late-evening stockouts.
2. **Days 31–60 — Tier-3 Supplier SLA Remediation & Split-Case Logistics:**
   * Enforce strict 12–14h delivery SLA penalties or dual-source volume away from *Heritage Dairy Farms* and *GreenValley Fresh Co* toward `Tier-1`/`Tier-2` creamery and produce partners, unlocking the incremental **`+$61,062`** Policy C margin + spoilage gain while reducing peak cold-storage utilization from `74.4%` to `63.5%`.
3. **Days 61–90 — Automated Dynamic Safety Stock Loop & Anchor Alerting:**
   * Schedule weekly PostgreSQL materialized-view refreshes (`mv_abc_xyz_matrix`) feeding `dynamic_rop.py` to recalculate $SS = Z_{\alpha}\sqrt{\bar{L}\sigma_D^2 + \bar{D}^2\sigma_L^2}$, plus real-time low-stock alerts when any `is_anchor_sku` item drops below `4` hours of cover.

---

## 5. Verified 180-Day & Annualized Financial ROI (Counterfactual Replay)

*(Simulated deterministically over the exact 180-day latent demand trace and common supplier delay draws; margin recovery uses substitution-adjusted net units; holding cost modeled at `20%` annualized cost of capital.)*

| Financial / Service Metric | Policy A (Current Static) | Policy B (Dynamic ROP + Caps) | Policy C (+ Supplier SLA Fix) | Policy C Net Delta |
|---|---:|---:|---:|---:|
| **Unweighted OSA %** | `92.85%` | `98.38%` | **`98.62%`** | **`+5.77 pts`** |
| **Demand-Weighted OSA %** | `91.04%` | `98.58%` | **`98.85%`** | **`+7.81 pts`** |
| **Gross Lost Revenue** | `$767,419` | `$131,903` | **`$112,179`** | **`-$655,240`** avoided |
| **Net Lost Revenue (Sub-Adj.)** | `$463,032` | `$80,594` | **`$68,153`** | **`-$394,879`** avoided |
| **Net Gross Margin Recovered** | `—` | `+$134,301` | **`+$138,793`** | **`+$138,793`** |
| **Perishable Spoilage Cost** | `$592,997` | `$123,235` | **`$67,122`** | **`-$525,875`** (`-87.6%`) |
| **Avg Inventory Capital** | `$98,967` | `$78,302` | **`$73,669`** | **`-$25,299`** (`-25.6%`) |
| **Holding Cost (180d @ 20%/yr)** | `$9,761` | `$7,723` | **`$7,266`** | **`-$2,495`** saved |
| **180-Day Net Profit Recovery** | `—` | **`+$606,101`** | **`+$667,163`** | **`+$667,163`** |
| **Annualized Net Profit Impact** | `—` | **`+$1,229,038 / yr`** | **`+$1,352,858 / yr`** | **`+$1,352,858 / yr`** |
