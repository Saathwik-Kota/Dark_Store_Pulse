# DarkStore Pulse — Master Implementation Plan

**Project Title:** DarkStore Pulse: Quick-Commerce Dark Store Stockout Detection, Counterfactual Lost-Demand Estimation, and Dynamic Reorder Optimization  
**Target Stack:** PostgreSQL 16 (Docker & local support) · Python 3.11+ (`psycopg` v3, `SQLAlchemy`, `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `plotly`, `matplotlib`, `seaborn`) · Streamlit · Pytest · Ruff · GitHub Actions  
**Execution Modes:** `--mode full` (180 days, 10 stores, 150 SKUs) and `--mode test` (14 days, 2 stores, 20 SKUs)

---

## 1. Executive Problem Statement & Business Questions

Quick-commerce dark stores operate ultra-rapid urban fulfillment (10–20 minute delivery) inside constrained micro-warehouses (`rack_capacity_units`, `cold_storage_cap`). Unlike traditional e-commerce or brick-and-mortar grocery, stockouts in quick commerce create immediate, asymmetric revenue damage:

1. **Censored Demand Observation:** Point-of-sale and order tables record $0$ units sold once `on_hand_qty = 0`, masking true unmet demand during peak windows and weather surges.
2. **Intra-Category Substitution:** Roughly 35–45% of stockouts spill over into sibling brands within the same `sub_category`, meaning naive gross lost-demand counts overstate true net revenue leakage.
3. **Anchor-SKU Halo Abandonment:** Missing essential staple items (`is_anchor_sku = TRUE`, e.g., flagship milk, eggs, bread, staple produce) triggers full-basket cart abandonment or smaller top-up baskets across the entire store.
4. **Inventory Capital Misallocation:** Static Reorder Points (ROPs) and rigid supplier Minimum Order Quantities (MOQs) simultaneously starve high-velocity evening/weekend SKUs while bloating slow-moving C-tier SKUs with excess Days of Inventory on Hand (DOH) and perishable expiry write-offs.

### Core Business Questions

| # | Business Question | Analytical Mechanism | Primary Artifact |
|---|---|---|---|
| **Q1** | What are our true unweighted and demand-weighted On-Shelf Availability (OSA %) rates, discrete stockout episodes, and lost revenue across stores, categories, and operating hours? | Gaps-and-Islands SQL engine (`mv_stockout_episodes`), `mv_store_daily_kpis`, Tier-1/2 counterfactual models | `sql/03_stockout_episodes.sql`, `src/modeling/counterfactual_glm.py` |
| **Q2** | Which root causes drive stockout losses: upstream Supplier Delays, localized Demand Shocks, or Static ROP Failures? | Temporal PO-overlap + 6h pre-stockout velocity z-score SQL classifier | `sql/03_stockout_episodes.sql` |
| **Q3** | How much gross stockout loss is offset by intra-category substitution ($\rho_{\text{sub}}$), and what is the Anchor-SKU Halo penalty on store order rate and AOV? | Sibling sales-lift + `fact_oos_app_events` conversion estimator; matched Welch's t-test & Mann-Whitney U test | `src/modeling/substitution_and_halo.py` |
| **Q4** | Across the 9-cell ABC-XYZ matrix, how much working capital is locked in C-Z dead stock and perishable spoilage versus under-protected A-X/A-Y items? | Uncensored CV & cumulative revenue share window queries + FIFO spoilage accounting | `sql/04_lost_demand_and_abc_xyz.sql` |
| **Q5** | What verified 180-day Net Profit Recovery and OSA uplift come from Dynamic ABC-XYZ ROPs (with shelf-life caps) alone vs. pairing with dairy/fresh supplier SLA remediation? | 3-Policy deterministic 180-day counterfactual replay over latent demand & supplier draws | `src/optimization/dynamic_rop.py`, `src/optimization/replay_simulator.py` |

---

## 2. Architecture & Data Flow

```mermaid
flowchart LR
    Sim["Vectorized Simulator<br/>(Non-Homogeneous Poisson + FIFO)"] -->|PostgreSQL COPY| PG[("PostgreSQL 16<br/>8 Operational Tables +<br/>1 Ground-Truth Table")]
    PG -->|02_data_quality_audit.sql| DQ["DQ Assertions &<br/>OSA Metrics"]
    PG -->|03_stockout_episodes.sql| EP["mv_stockout_episodes<br/>(Gaps-and-Islands + Root Cause)"]
    PG -->|04_lost_demand_and_abc_xyz.sql| MV["Materialized Views<br/>(SQL Baseline, ABC-XYZ,<br/>Working Capital, Daily KPIs)"]
    MV --> GLM["Tier-2 Negative Binomial GLM<br/>+ 1000x Cluster Bootstrap"]
    MV --> SUB["Substitution & Anchor Halo<br/>(Welch t / Mann-Whitney U)"]
    GLM --> VAL["Ground-Truth WAPE Benchmark<br/>(No-Leakage Validation)"]
    PG -.->|Validation Only| VAL
    MV --> OPT["Dynamic ABC-XYZ Safety Stock<br/>+ Shelf-Life Cap Optimizer"]
    OPT --> REP["180-Day Counterfactual Replay<br/>(Policy A vs B vs C)"]
    GLM -->|fact_counterfactual_estimates| PG
    MV --> APP["Streamlit Dashboard &<br/>Executive Consulting Memo"]
    REP --> APP
    VAL --> APP
```

---

## 3. Database Schema Specification (`sql/01_schema.sql`)

All operational tables reside in the `public` schema using UTC `TIMESTAMPTZ` aligned to fixed daily operating hours (`06:00` to `21:00` UTC inclusive = `16` operating hours/day) so calendar-spine reconciliation is deterministic without Daylight Saving Time drift. Secondary indexes are intentionally omitted from `01_schema.sql` (primary keys and foreign-key declarations only) so Phase 2 executes an uncontaminated Before-vs-After `EXPLAIN (ANALYZE, BUFFERS)` benchmark in `05_indexes_and_benchmarks.sql`.

### Entity-Relationship Overview

```mermaid
erDiagram
    dim_dark_stores ||--o{ fact_orders : fulfills
    dim_dark_stores ||--o{ fact_inventory_snapshots : tracks
    dim_dark_stores ||--o{ fact_replenishment_orders : orders
    dim_dark_stores ||--o{ fact_oos_app_events : logs
    dim_suppliers ||--o{ dim_skus : supplies
    dim_skus ||--o{ fact_order_items : sold_in
    dim_skus ||--o{ fact_inventory_snapshots : stocked_in
    dim_skus ||--o{ fact_replenishment_orders : replenished_via
    dim_skus ||--o{ fact_oos_app_events : viewed_or_substituted
    fact_orders ||--|{ fact_order_items : contains
```

### Table-by-Table Column & Constraint Matrix

#### 3.1 `dim_dark_stores`
- **Target Rows:** `10` (full) / `2` (test)
- **Columns:**
  - `store_id` `INTEGER PRIMARY KEY`
  - `store_code` `VARCHAR(16) NOT NULL UNIQUE`
  - `store_name` `VARCHAR(100) NOT NULL`
  - `zone_archetype` `VARCHAR(40) NOT NULL CHECK (zone_archetype IN ('High-Density Residential', 'Tech/Office Corridor', 'Transit/Student Hub'))`
  - `city_cluster` `VARCHAR(40) NOT NULL`
  - `rack_capacity_units` `INTEGER NOT NULL CHECK (rack_capacity_units > 0)`
  - `cold_storage_cap` `INTEGER NOT NULL CHECK (cold_storage_cap > 0 AND cold_storage_cap <= rack_capacity_units)`
  - `opening_hr` `SMALLINT NOT NULL CHECK (opening_hr BETWEEN 0 AND 23)`
  - `closing_hr` `SMALLINT NOT NULL CHECK (closing_hr BETWEEN 1 AND 24 AND closing_hr > opening_hr)`

#### 3.2 `dim_suppliers`
- **Target Rows:** `15` (full) / `6` (test)
- **Columns:**
  - `supplier_id` `INTEGER PRIMARY KEY`
  - `supplier_name` `VARCHAR(100) NOT NULL UNIQUE`
  - `primary_category` `VARCHAR(40) NOT NULL`
  - `promised_lead_time_hrs` `NUMERIC(6,2) NOT NULL CHECK (promised_lead_time_hrs > 0)`
  - `moq_units` `INTEGER NOT NULL CHECK (moq_units >= 1)`
  - `reliability_tier` `VARCHAR(20) NOT NULL CHECK (reliability_tier IN ('Tier-1', 'Tier-2', 'Tier-3'))`

*(Note: No leakage flag indicates chronic delayers; the SQL root-cause engine and optimizer discover lead-time mean and variance purely from `fact_replenishment_orders`.)*

#### 3.3 `dim_skus`
- **Target Rows:** `150` (full) / `20` (test)
- **Columns:**
  - `sku_id` `INTEGER PRIMARY KEY`
  - `sku_code` `VARCHAR(20) NOT NULL UNIQUE`
  - `sku_name` `VARCHAR(120) NOT NULL`
  - `category` `VARCHAR(40) NOT NULL CHECK (category IN ('Dairy & Eggs', 'Fresh Produce', 'Bakery', 'Snacks & Beverages', 'Staples', 'Personal Care'))`
  - `sub_category` `VARCHAR(50) NOT NULL`
  - `brand` `VARCHAR(50) NOT NULL`
  - `is_anchor_sku` `BOOLEAN NOT NULL DEFAULT FALSE`
  - `unit_price` `NUMERIC(10,2) NOT NULL CHECK (unit_price > 0)`
  - `unit_cost` `NUMERIC(10,2) NOT NULL CHECK (unit_cost > 0 AND unit_cost < unit_price)`
  - `shelf_life_hrs` `INTEGER NOT NULL CHECK (shelf_life_hrs > 0)`
  - `storage_type` `VARCHAR(20) NOT NULL CHECK (storage_type IN ('Ambient', 'Chilled', 'Frozen'))`
  - `supplier_id` `INTEGER NOT NULL REFERENCES dim_suppliers(supplier_id)`
  - `baseline_rop` `INTEGER NOT NULL CHECK (baseline_rop >= 0)`
  - `baseline_order_qty` `INTEGER NOT NULL CHECK (baseline_order_qty > 0)`

#### 3.4 `fact_orders`
- **Target Rows:** `~380k–480k` (full) / `~3.5k–6k` (test)
- **Columns:**
  - `order_id` `BIGINT PRIMARY KEY`
  - `store_id` `INTEGER NOT NULL REFERENCES dim_dark_stores(store_id)`
  - `customer_id` `BIGINT NOT NULL`
  - `order_ts` `TIMESTAMPTZ NOT NULL`
  - `order_status` `VARCHAR(20) NOT NULL CHECK (order_status IN ('delivered', 'partial_oos', 'cancelled'))`
  - `basket_total` `NUMERIC(10,2) NOT NULL CHECK (basket_total >= 0)`

#### 3.5 `fact_order_items`
- **Target Rows:** `~1.4M–1.9M` (full) / `~12k–22k` (test)
- **Columns:**
  - `order_item_id` `BIGINT PRIMARY KEY`
  - `order_id` `BIGINT NOT NULL REFERENCES fact_orders(order_id)`
  - `sku_id` `INTEGER NOT NULL REFERENCES dim_skus(sku_id)`
  - `qty_sold` `INTEGER NOT NULL CHECK (qty_sold > 0)`
  - `unit_price_paid` `NUMERIC(10,2) NOT NULL CHECK (unit_price_paid > 0)`
  - `discount_amt` `NUMERIC(10,2) NOT NULL DEFAULT 0 CHECK (discount_amt >= 0)`

#### 3.6 `fact_inventory_snapshots`
- **Target Rows:** `4,320,000` (`10 × 150 × 16 × 180`) in full mode / `8,960` (`2 × 20 × 16 × 14`) in test mode
- **Columns:**
  - `snapshot_id` `BIGINT PRIMARY KEY`
  - `store_id` `INTEGER NOT NULL REFERENCES dim_dark_stores(store_id)`
  - `sku_id` `INTEGER NOT NULL REFERENCES dim_skus(sku_id)`
  - `snapshot_ts` `TIMESTAMPTZ NOT NULL`
  - `on_hand_qty` `INTEGER NOT NULL CHECK (on_hand_qty >= 0)` (end-of-hour balance)
  - `expired_qty_written_off` `INTEGER NOT NULL DEFAULT 0 CHECK (expired_qty_written_off >= 0)`

#### 3.7 `fact_replenishment_orders`
- **Target Rows:** `~35k–75k` (full) / `~200–600` (test)
- **Columns:**
  - `po_id` `BIGINT PRIMARY KEY`
  - `store_id` `INTEGER NOT NULL REFERENCES dim_dark_stores(store_id)`
  - `sku_id` `INTEGER NOT NULL REFERENCES dim_skus(sku_id)`
  - `po_created_ts` `TIMESTAMPTZ NOT NULL`
  - `expected_arrival_ts` `TIMESTAMPTZ NOT NULL CHECK (expected_arrival_ts > po_created_ts)`
  - `actual_arrival_ts` `TIMESTAMPTZ CHECK (actual_arrival_ts IS NULL OR actual_arrival_ts >= po_created_ts)`
  - `qty_ordered` `INTEGER NOT NULL CHECK (qty_ordered > 0)`
  - `qty_received` `INTEGER NOT NULL DEFAULT 0 CHECK (qty_received >= 0)`

#### 3.8 `fact_oos_app_events`
- **Target Rows:** `~150k–350k` (full) / `~800–2,500` (test)
- **Columns:**
  - `event_id` `BIGINT PRIMARY KEY`
  - `store_id` `INTEGER NOT NULL REFERENCES dim_dark_stores(store_id)`
  - `sku_id` `INTEGER NOT NULL REFERENCES dim_skus(sku_id)`
  - `customer_id` `BIGINT NOT NULL`
  - `event_ts` `TIMESTAMPTZ NOT NULL`
  - `event_type` `VARCHAR(24) NOT NULL CHECK (event_type IN ('viewed_oos', 'substituted', 'session_abandoned'))`
  - `substituted_sku_id` `INTEGER REFERENCES dim_skus(sku_id)`
  - Table check: `CHECK ((event_type = 'substituted' AND substituted_sku_id IS NOT NULL AND substituted_sku_id <> sku_id) OR (event_type <> 'substituted' AND substituted_sku_id IS NULL))`

#### 3.9 `_ground_truth_latent_demand` (Isolated Benchmark Table)
- **Target Rows:** `4,320,000` (full) / `8,960` (test)
- **Columns:**
  - `store_id` `INTEGER NOT NULL`
  - `sku_id` `INTEGER NOT NULL`
  - `snapshot_ts` `TIMESTAMPTZ NOT NULL`
  - `true_latent_demand` `INTEGER NOT NULL CHECK (true_latent_demand >= 0)`
  - `true_lost_units` `INTEGER NOT NULL CHECK (true_lost_units >= 0)`
  - `is_rain_surge` `BOOLEAN NOT NULL DEFAULT FALSE`
  - `PRIMARY KEY (store_id, sku_id, snapshot_ts)`

*(Strictly excluded from all SQL views, GLM training, and optimization queries; accessed exclusively by `src/modeling/ground_truth_validation.py` and `src/optimization/replay_simulator.py`.)*

---

## 4. Synthetic Data Generating Process (`src/data_generator/`)

All simulation uses deterministic `np.random.default_rng(seed=42)` and vectorized NumPy stepping across operating hours $t \in \{0, \dots, T-1\}$ ($T = 2,880$ in full mode; $T = 224$ in test mode).

### 4.1 Non-Homogeneous Poisson Latent Demand

For dark store $s$, SKU $i$ (category $c(i)$), and operating hour $t$ (hour-of-day $h(t) \in \{6,\dots,21\}$, day-of-week $w(t)$, day-of-month $d_m(t)$):

$$\lambda_{s,i,t} = \lambda^{\text{base}}_i \cdot M^{\text{store}}_s \cdot M^{\text{diurnal}}_{c(i), h(t)} \cdot M^{\text{wknd}}_{\text{arch}(s), w(t)} \cdot M^{\text{payday}}_{d_m(t)} \cdot M^{\text{rain}}_t \cdot M^{\text{promo}}_{s,i,t}$$

where:
- **Diurnal Curve $M^{\text{diurnal}}_{c,h}$:** `Dairy & Eggs`, `Bakery`, and `Fresh Produce` peak sharply at `07:00–10:00` ($1.9\times\text{–}2.4\times$); `Snacks & Beverages` peak at `19:00–21:00` ($2.2\times\text{–}2.8\times$); `Staples` and `Personal Care` follow moderate evening curves ($1.3\times\text{–}1.6\times$).
- **Store-Archetype Weekend Effect $M^{\text{wknd}}_{\text{arch}, w}$:** `High-Density Residential` surges on Sat–Sun ($1.30\times$) and drops slightly mid-week ($0.92\times$); `Tech/Office Corridor` peaks Mon–Fri ($1.18\times$) and drops on Sat–Sun ($0.58\times$); `Transit/Student Hub` elevates Fri–Sun ($1.22\times$).
- **Payday Uplift $M^{\text{payday}}$:** Days $1\text{–}5$ of each calendar month apply $1.18\times$ demand multiplier across Staples, Dairy, and Snacks.
- **Rain Surge Days $M^{\text{rain}}_t$:** $10$ injected storm/heavy-rain days in the 180-day horizon (and $1$ in the 14-day test fixture) apply a $1.45\times\text{–}1.85\times$ store-wide demand shock.
- **Discount Uplift $M^{\text{promo}}_{s,i,t}$:** Scheduled temporary markdowns ($5\%\text{–}15\%$ discount, bounded strictly so `unit_price_paid > unit_cost`) boost demand elasticity by $e^{1.4 \cdot \text{disc\_pct}}$.
- **Realized Primary Latent Demand:** $D_{s,i,t} \sim \text{Poisson}(\lambda_{s,i,t})$.

### 4.2 Inventory State Machine & FIFO Perishable Batch Aging

At each operating hour $t$ across all $S \times K$ Store-SKU pairs simultaneously:
1. **Replenishment Arrivals:** Any PO with `actual_arrival_ts` falling in $(t-1, t]$ adds `qty_received` as a fresh FIFO lot with remaining life `shelf_life_hrs[i]`.
2. **Primary Fulfillment & Partial Depletion:**
   - $\text{sold\_primary}_{s,i,t} = \min(D_{s,i,t},\; I^{\text{start}}_{s,i,t})$
   - $\text{unmet}_{s,i,t} = D_{s,i,t} - \text{sold\_primary}_{s,i,t}$
   - Consumed units deduct from oldest FIFO lots first.
3. **Intra-Category Brand Substitution (Flaw #4a):**
   - For unmet units $\text{unmet}_{s,i,t} > 0$, each lost unit attempts intra-category substitution with category rate $\rho_{\text{sub}, c(i)} \in [0.35, 0.45]$ to a randomly selected **in-stock** sibling SKU $j$ sharing `(store_id, sub_category)`.
   - Accepted substitutions decrement $j$'s FIFO inventory, register in `fact_order_items` for $j$, and emit `fact_oos_app_events(event_type='substituted', substituted_sku_id=j)`.
   - Unsubstituted misses emit `viewed_oos` or `session_abandoned` (elevated probability when `is_anchor_sku = TRUE`).
4. **Anchor-SKU Halo Suppression (Flaw #4b):**
   - When $\ge 1$ Anchor SKU in store $s$ is OOS at hour $t$, store-level basket conversion drops by $\sim 14\%$ and conditional order basket size shrinks by $\sim 10\%$, realized explicitly during order assembly (`fact_orders` & `fact_order_items`) so both order rate and AOV shift measurably.
5. **FIFO Batch Aging & Spoilage Write-Off:**
   - Every active FIFO lot ages by $1$ operating hour (plus overnight shelf decay scaled cleanly via `shelf_life_hrs`). Any lot reaching age $\ge \text{shelf\_life\_hrs}$ is written off (`expired_qty_written_off`) and removed from on-hand stock.
6. **Reorder Policy Trigger:**
   - Inventory position = $\text{on\_hand}_{s,i,t} + \text{on\_order}_{s,i,t}$. If $\text{inv\_pos} \le \text{baseline\_rop}_{i}$ and no open PO limit is hit, create PO for $\max(\text{moq}_i, \text{baseline\_order\_qty}_i)$ with `expected_arrival_ts = t + promised_lead_time_hrs`.

### 4.3 Four Deliberately Injected Operational Flaws

1. **Unreliable Dairy/Fresh Suppliers (2 of 15 suppliers):** Assigned `reliability_tier = 'Tier-3'` serving Dairy & Eggs and Fresh Produce. Actual lead time follows a right-skewed LogNormal multiplier ($\mathbb{E}[L] \approx 2.1\times L_{\text{promised}}$, heavy tail up to $42\text{ hrs}$), causing recurring `Supplier Delay` stockouts.
2. **Under-Sized Static ROPs on Evening/Weekend Snacks:** High-velocity Snacks & Beverages use flat average `baseline_rop` ignoring $2.5\times\text{–}3.0\times$ Fri–Sun 7–11 PM peaks, triggering `Static ROP Failure` stockouts even when deliveries arrive on time.
3. **MOQ / Over-Ordering Bloat on C-Tier Specialty SKUs:** Slow-moving C-tier SKUs carry oversized supplier `moq_units` and `baseline_order_qty` ($3\text{–}8\times$ shelf-life cover for specialty perishables; $35\text{–}60$ days DOH for slow non-perishables), generating trapped working capital and spoilage write-offs.
4. **Substitution & Anchor-SKU Halo Dynamics:** Calibrated to produce an overall store-SKU-hour OOS rate within **$[6.0\%, 10.0\%]$** (`target ~7.5%–8.5%`), measurable substitution rates ($\sim 35\%\text{–}45\%$), and statistically significant Anchor-SKU Halo AOV/order-rate drops.

---

## 5. SQL Analytics Pipeline DAG (Phase 2)

Executed sequentially via `scripts/run_pipeline.py` using `psycopg` v3:

1. **`sql/02_data_quality_audit.sql`**
   - Reconciles `fact_inventory_snapshots` against a `generate_series` calendar spine of all operating hours across all stores and SKUs (`missing_snapshot_count = 0`).
   - Verifies zero negative stock/write-offs, zero inverted PO timestamps (`actual_arrival_ts < po_created_ts`), zero negative unit margins (`unit_price_paid <= unit_cost`), zero basket total discrepancies, and zero orphaned foreign keys.
   - Computes unweighted OSA % and demand-weighted fill rate per store and category.
2. **`sql/03_stockout_episodes.sql` -> `mv_stockout_episodes`**
   - Multi-CTE **Gaps-and-Islands** pipeline using `LAG(on_hand_qty = 0)` and cumulative conditional `SUM()` over `(store_id, sku_id)` ordered by `snapshot_ts`.
   - Aggregates `episode_id`, `store_id`, `sku_id`, `episode_start_ts`, `episode_end_ts`, `duration_hrs` (operating hours OOS), and `peak_hours_impacted`.
   - **Root-Cause Classifier (Deterministic Priority):**
     1. `'Supplier Delay'`: Open PO created at/before episode start with `actual_arrival_ts > expected_arrival_ts` (or open past `expected_arrival_ts`).
     2. `'Demand Shock'`: Trailing 6-hour pre-stockout sales velocity $> \mu_{28d} + 2\sigma_{28d}$ (minimum historical window guard).
     3. `'Static ROP Failure'`: Normal demand and on-time supplier delivery.
3. **`sql/04_lost_demand_and_abc_xyz.sql` -> Analytical Materialized Views**
   - `mv_sql_lost_demand_hourly`: Trailing 4-week same-DOW same-hour **in-stock** (`on_hand_qty > 0`) moving average multiplied by `store_day_traffic_multiplier` (ratio of in-stock SKU sales on that store-day to their trailing expected baseline, clamped to `[0.5, 2.5]`). Lost units = $\max(0, \hat{D}_{\text{SQL}} - \text{qty\_sold})$.
   - `mv_abc_xyz_matrix`: Per `(store_id, sku_id)` cumulative revenue share (`A`: $\le 80\%$, `B`: $80\text{–}95\%$, `C`: $> 95\%$) crossed with **uncensored** daily demand CV (`X`: $\text{CV} < 0.5$, `Y`: $0.5 \le \text{CV} \le 1.0$, `Z`: $\text{CV} > 1.0$) using in-stock days only so stockouts do not bias demand volatility classification.
   - `mv_working_capital_spoilage`: Store-SKU and category DOH, inventory capital locked in C-Z slow movers, `spoilage_cost = expired_qty_written_off * unit_cost`, and `stockout_lost_margin`.
   - `mv_store_daily_kpis`: Store-day rollup powering fast dashboard filtering.
4. **`sql/05_indexes_and_benchmarks.sql`**
   - Benchmarks core Gaps-and-Islands and hourly rolling-baseline queries with `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` **BEFORE** secondary indexes.
   - Builds composite covering B-Tree indexes on `(store_id, sku_id, snapshot_ts)` (with `INCLUDE (on_hand_qty, expired_qty_written_off)`), partial OOS index `WHERE on_hand_qty = 0`, and covering indexes on `fact_orders`, `fact_order_items`, `fact_replenishment_orders`, and `fact_oos_app_events`.
   - Runs `ANALYZE` and re-captures **AFTER** execution plans, writing exact speedup and buffer-read comparisons to `reports/sql_benchmark_results.md` and `reports/sql_benchmark_results.json`.

---

## 6. Statistical Modeling & Validation Formulas (Phase 3)

### 6.1 Tier-2 Counterfactual Negative Binomial GLM (`src/modeling/counterfactual_glm.py`)

Trained **exclusively** on uncensored hours (`on_hand_qty > 0`) per category $c$ (with Poisson comparison on AIC, Log-Likelihood, and Pearson dispersion $\chi^2 / \text{df}$):

$$\log \mu_{s,i,t} = \beta_0 + \gamma_s + \delta_i + \theta_{h(t)} + \phi_{\text{arch}(s), \text{wknd}(t)} + \beta_{\text{pay}}\mathbb{I}(\text{payday}_t) + \beta_{\text{disc}} d_{s,i,t} + \beta_{\text{surge}} \log(\text{traffic\_proxy}_{s, d(t)})$$

where $\text{traffic\_proxy}_{s, d(t)}$ is computed solely from **in-stock** SKUs on store-day $(s, d)$ relative to trailing in-stock baseline (zero ground-truth leakage). For every stockout hour (`on_hand_qty = 0`):

$$\widehat{\text{LostUnits}}_{s,i,t} = \max\left(0,\; \hat{\mu}_{s,i,t} - y^{\text{obs}}_{s,i,t}\right), \qquad \widehat{\text{GrossLostRev}}_{s,i,t} = \widehat{\text{LostUnits}}_{s,i,t} \times p_i$$

**1,000-Iteration Clustered Bootstrap:** Resamples the $S \times D$ store-day clusters ($1,800$ clusters in full mode) with replacement paired with coefficient covariance draws $\beta^{(b)} \sim \mathcal{N}(\hat{\beta}, \hat{\Sigma}_{\text{cluster}})$ across $B=1,000$ replicates to yield empirical 95% confidence intervals ($2.5\text{th}$–$97.5\text{th}$ percentiles) for lost units, gross lost revenue, and net lost revenue.

### 6.2 Substitution & Anchor-SKU Halo Analysis (`src/modeling/substitution_and_halo.py`)

- **Substitution Rate ($\hat{\rho}_{\text{sub}, c}$):** Estimated per category from `fact_oos_app_events` conversion ratios and cross-checked against observed sibling-SKU hourly demand lift during peer stockouts:
  $$\widehat{\text{NetLostRev}} = \sum_{c} \widehat{\text{GrossLostRev}}_c \times (1 - \hat{\rho}_{\text{sub}, c})$$
- **Anchor-SKU Halo Hypothesis Test:** Stratified comparison of matched `(store_id, is_weekend, hour_of_day)` intervals with $\ge 1$ Anchor SKU OOS vs. $0$ Anchor SKUs OOS (controlling for rain-surge days) across **Hourly Order Rate** and **Conditional AOV**, evaluated via **Welch's two-sample t-test** and **Mann-Whitney U test** (reporting exact $t$/$U$ statistics, two-sided p-values, effect sizes, and incremental basket-abandonment revenue loss).

### 6.3 Ground-Truth Validation (`src/modeling/ground_truth_validation.py`)

Evaluates Tier-1 SQL Baseline vs. Tier-2 NegBin GLM against `_ground_truth_latent_demand.true_lost_units` across **(a) Overall**, **(b) Peak Hours**, and **(c) Rain-Surge Days**:

$$\text{WAPE} = \frac{\sum |\hat{L} - L^{\text{true}}|}{\sum L^{\text{true}}} \times 100\%, \qquad \text{MAE} = \frac{1}{N_{\text{OOS}}} \sum |\hat{L} - L^{\text{true}}|, \qquad \text{Bias \%} = \frac{\sum (\hat{L} - L^{\text{true}})}{\sum L^{\text{true}}} \times 100\%$$

Persists predictions into PostgreSQL (`fact_counterfactual_estimates`) and structured metrics into `reports/modeling_results.json`.

---

## 7. Prescriptive Dynamic ROP Optimizer & 180-Day Replay (Phase 4)

### 7.1 Dynamic Safety Stock & Perishable Shelf-Life Caps (`src/optimization/dynamic_rop.py`)

Using empirical uncensored hourly demand $(\bar{D}_{s,i}, \sigma_{D,s,i})$ and empirical supplier lead time in operating hours $(\bar{L}_{s,i}, \sigma_{L,s,i})$ from `fact_replenishment_orders`:

$$SS_{s,i} = Z_{\alpha(s,i)} \cdot \sqrt{\bar{L}_{s,i} \cdot \sigma_{D,s,i}^2 + \bar{D}_{s,i}^2 \cdot \sigma_{L,s,i}^2}, \qquad ROP_{s,i} = \left\lceil (\bar{D}_{s,i} \cdot \bar{L}_{s,i}) + SS_{s,i} \right\rceil$$

**Tiered Cycle Service Levels ($\alpha$):**
- `A-X` & `Anchor SKUs`: $\alpha = 98\%$ ($Z = 2.0537$)
- `A-Y`, `B-X`: $\alpha = 95\%$ ($Z = 1.6449$)
- `A-Z`, `B-Y`: $\alpha = 92\%$ ($Z = 1.4051$)
- `B-Z`, `C-X`, `C-Y`: $\alpha = 88\%$ ($Z = 1.1750$)
- `C-Z`: $\alpha = 85\%$ ($Z = 1.0364$)

**Perishable Cap & C-Z Right-Sizing:**
- Order quantity capped for perishables (`shelf_life_hrs <= 336`): $Q_{s,i}^{\text{cap}} = \max(1, \lfloor 0.70 \cdot \text{shelf\_life\_hrs}_i \cdot \bar{D}_{s,i} \rfloor)$ and bounded by store `rack_capacity_units` / `cold_storage_cap`.
- C-Z slow movers replace bloated static order quantities with lot-right-sized quantities capped at $\le 14$ operating days of expected demand (respecting MOQ in Policy B, and lot-split/renegotiated MOQ where applicable in Policy B/C).

### 7.2 3-Policy 180-Day Counterfactual Replay (`src/optimization/replay_simulator.py`)

Replays the exact historical latent demand trace and supplier lead-time draws under:
- **Policy A:** Current Static ROP & Static Order Qty.
- **Policy B:** Dynamic ABC-XYZ ROP + Perishable Shelf-Life Caps & C-Z Right-Sizing.
- **Policy C:** Policy B + Remediating the 2 Chronic Dairy/Fresh Suppliers ($\sigma_L$ and $\bar{L}$ aligned to Tier-2 Standard SLA).

Outputs category- and store-level **OSA % Delta, Lost Revenue Avoided, Gross Margin Recovered, Incremental Holding Cost** ($20\%$ annualized carrying cost on average inventory value), **Perishable Spoilage Delta, and Net Profit Recovery** to `reports/policy_replay_results.json`.

---

## 8. Phase-by-Phase Execution Checklist & Verification Gates

| Phase | Deliverables | Mandatory Verification Gate |
|---|---|---|
| **Phase 0** *(Current)* | `implementation.md` | Plan covers ER schema, DGP math, SQL DAG, GLM/bootstrap, Dynamic ROP, and phase gates. User replies `"continue"`. |
| **Phase 1** | `.gitignore`, `LICENSE`, `.env.example`, `requirements.txt`, `pyproject.toml`, `docker-compose.yml`, `src/db.py`, `sql/01_schema.sql`, `src/data_generator/*`, `scripts/run_pipeline.py`, `tests/test_data_generator.py` | DB tables populated via bulk `COPY` in `--mode test` and `--mode full`; exact row counts (~4.32M snapshots), OOS rate in `[6%, 10%]`, all pytest generator checks pass. |
| **Phase 2** | `sql/02_data_quality_audit.sql`, `03_stockout_episodes.sql`, `04_lost_demand_and_abc_xyz.sql`, `05_indexes_and_benchmarks.sql`, `reports/sql_benchmark_results.{md,json}`, `tests/test_sql_integrity.py` | 0 DQ violations, all MVs populated, ABC-XYZ counts verified, authentic Before-vs-After `EXPLAIN (ANALYZE, BUFFERS)` speedup recorded, all SQL pytest checks pass. |
| **Phase 3** | `src/modeling/{counterfactual_glm,substitution_and_halo,ground_truth_validation}.py`, `reports/modeling_results.json`, `fact_counterfactual_estimates`, `tests/test_modeling.py` | Zero ground-truth leakage, 1,000x bootstrap 95% CIs valid, Welch t / Mann-Whitney U halo p-values computed, Tier-2 GLM outperforms Tier-1 SQL on WAPE across Overall/Peak/Rain, pytest passes. |
| **Phase 4** | `src/optimization/{dynamic_rop,replay_simulator}.py`, `reports/policy_replay_results.json`, `notebooks/01_executive_eda_and_validation.ipynb`, 5 PNG figures in `reports/figures/`, `tests/test_optimization.py` | Monotonic ROP & shelf-life caps verified, deterministic Policy A/B/C replay deltas persisted, notebook executes top-to-bottom exporting 5 high-DPI figures, pytest passes. |
| **Phase 5** | `dashboard/app.py`, `docs/executive_memo.md`, `.github/workflows/ci.yml`, `README.md` | Full `pytest` & `ruff` clean, Streamlit 4-page app boots error-free, all metrics match `reports/*.json`, zero code copyright banners, strict GitHub metadata hygiene verified. |
