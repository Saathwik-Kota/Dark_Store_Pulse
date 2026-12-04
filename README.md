# DarkStore Pulse

**Quick-Commerce Dark Store Stockout Detection, Counterfactual Lost-Demand Estimation, and Dynamic Reorder Optimization**

DarkStore Pulse is an end-to-end PostgreSQL 16 + Python Data Science & Operations Research platform that detects censored inventory stockouts across urban micro-fulfillment dark stores, quantifies true substitution-adjusted lost demand and Anchor-SKU basket erosion, and proves **\$667,163** in 180-day Net Profit Recovery (**\$1.35M annualized**) via dynamic safety stock optimization.

---

## Verified Headline Results (180 Operating Days · 4.32M Store-SKU-Hours)

| KPI / Financial Metric | Verified Output | Methodology & Source |
|---|---:|---|
| **Baseline Availability (OSA)** | **92.01%** unweighted (`7.99%` OOS) | `mv_osa_summary` across `4,320,000` Store-SKU-hours (`6/6` DQ checks `0` violations) |
| **Gross Counterfactual Loss** | **\$823,129** (`95% CI: $792.3k–$856.3k`) | Uncensored per-category Negative Binomial GLM + `1,000x` store-day clustered bootstrap |
| **Net Lost Revenue (Sub-Adj.)** | **\$496,870** (`95% CI: $478.7k–$516.3k`) | Net of `39.64%` (`$326,259`) intra-category brand substitution (`fact_oos_app_events`) |
| **Anchor-SKU Halo Erosion** | **\$1,113,910** (`-12.77%` store rev/hr) | Matched-strata Welch t ($p < 10^{-300}$) & Mann-Whitney U ($p = 6.59 \times 10^{-285}$); `-19.82%` AOV |
| **Root-Cause Concentration** | **71.2%** Supplier Delay · **28.5%** Static ROP | Gaps-and-Islands SQL classifier over `39,578` episodes (`345,313` OOS hrs) |
| **Model Accuracy Gain** | **-15.05 pts WAPE** on Rain-Surge Days | Tier-2 GLM (`65.94%`) vs. Tier-1 SQL (`80.99%`); Daily Store-Category WAPE **`13.65%`** |
| **SQL Index Tuning Speedup** | **Up to 4.81x faster · 99.5% fewer buffers** | `EXPLAIN (ANALYZE, BUFFERS)` Before vs. After covering & partial OOS indexes |
| **Policy C Net Profit Recovery** | **+\$667,163** (`+\$1.35M / yr` annualized) | 180-day replay: `+7.81 pts` weighted OSA (`98.85%`), `-87.6%` spoilage, `-25.6%` capital |

---

## System Architecture

```mermaid
flowchart LR
    Sim["Vectorized Simulator<br/>Non-Homogeneous Poisson + FIFO"] -->|Bulk COPY 11.4M rows| PG[("PostgreSQL 16<br/>8 Operational Tables +<br/>Isolated Ground Truth")]
    PG -->|02_data_quality_audit.sql| DQ["6 DQ Assertions +<br/>Unweighted/Weighted OSA"]
    PG -->|03_stockout_episodes.sql| EP["mv_stockout_episodes<br/>Gaps-and-Islands + Root Cause"]
    PG -->|04_lost_demand_and_abc_xyz.sql| MV["Materialized Views<br/>SQL Baseline · ABC-XYZ · DOH"]
    MV --> GLM["Negative Binomial GLM<br/>+ 1,000x Cluster Bootstrap"]
    MV --> HALO["Substitution & Anchor Halo<br/>Welch t & Mann-Whitney U"]
    GLM --> VAL["Ground-Truth WAPE Benchmark<br/>fact_counterfactual_estimates"]
    PG -.->|Benchmark Only| VAL
    MV --> OPT["Dynamic ABC-XYZ ROP<br/>+ Shelf-Life Caps"]
    OPT --> REP["180-Day Counterfactual Replay<br/>Policy A vs. B vs. C"]
    MV --> APP["4-Page Streamlit + Plotly<br/>Executive & What-If App"]
    VAL --> APP
    REP --> APP
```

---

## Diagnostic & Prescriptive Visual Findings

### Spatio-Temporal Stockouts & Root-Cause Attribution
![Stockout Heatmap by Archetype and Hour](reports/figures/01_stockout_heatmap_store_hour.png)
![Stockout Root-Cause Pareto](reports/figures/02_root_cause_pareto.png)

### Ground-Truth Validation & Portfolio Tradeoffs
![Tier-1 SQL vs Tier-2 NegBin GLM WAPE](reports/figures/03_model_validation_wape.png)
![ABC-XYZ Matrix and Category Tradeoff](reports/figures/04_abc_xyz_matrix_tradeoff.png)

### 180-Day Policy Replay Waterfall
![180-Day Net Profit Recovery Waterfall](reports/figures/05_policy_replay_waterfall.png)

---

## SQL Engineering & Query Tuning

All analytical metrics are served from PostgreSQL materialized views (`sql/02`–`04`), featuring:
* **UTC Calendar-Spine Reconciliation (`02_data_quality_audit.sql`):** `generate_series` spine check verifying `0` missing or duplicate Store-SKU-hours across `4,320,000` snapshots.
* **$O(1)$ Inverse Moving-Sum Variance (`03_stockout_episodes.sql`):** Replaces $O(N \cdot W)$ sliding `STDDEV_SAMP` frames over 448 operating hours (`1.93B` numeric ops) with $O(1)$ `DOUBLE PRECISION` `SUM(x)` / `SUM(x^2)` / `COUNT` window frames inside a multi-CTE Gaps-and-Islands pipeline (`LAG()` + conditional cumulative `SUM()`).
* **Uncensored ABC-XYZ Volatility (`04_lost_demand_and_abc_xyz.sql`):** Computes daily demand Coefficient of Variation strictly on in-stock operating days (`instock_hrs >= 8`) so stockout zeros never misclassify steady A-X items as erratic Z-tier items.

### `EXPLAIN (ANALYZE, BUFFERS)` Before vs. After Index Benchmark (`sql/05_indexes_and_benchmarks.sql`)

| Query Workload | Before (ms) | After (ms) | Speedup | Before Buffers | After Buffers | Buffer Drop | Primary Plan Shift |
|---|---:|---:|---:|---:|---:|---:|---|
| Store 1 OOS Gaps-and-Islands (`idx_inv_oos_partial`) | `167.55` | **`34.84`** | **4.81x** | `31,855` | **`149`** | **99.5%** | `Seq Scan + Gather Merge` → `Index Only Scan` |
| Stores 1–2 Ordered Stream Gaps-and-Islands | `657.04` | **`342.31`** | **1.92x** | `31,765` | **`4,260`** | **86.6%** | `Seq Scan + Sort` → `Index Only Scan` |
| Store 1 Rolling Baseline & Sales Join | `350.44` | **`92.84`** | **3.77x** | `52,595` | **`12,745`** | **75.8%** | `Seq Scan + Hash` → `Index Only + Bitmap Index Scan` |

---

## Project Structure

```text
darkstore-pulse/
├── .github/workflows/ci.yml                 # Postgres 16 CI pipeline (ruff, --mode test, pytest)
├── .streamlit/config.toml                   # Dual light/dark BI dashboard theme configuration
├── sql/
│   ├── 01_schema.sql                        # 8 operational tables + isolated _ground_truth_latent_demand
│   ├── 02_data_quality_audit.sql            # Calendar-spine audit + unweighted/weighted OSA %
│   ├── 03_stockout_episodes.sql             # Gaps-and-Islands mv_stockout_episodes + root-cause classifier
│   ├── 04_lost_demand_and_abc_xyz.sql       # SQL rolling baseline, ABC-XYZ matrix, working capital & KPIs
│   └── 05_indexes_and_benchmarks.sql        # Composite covering & partial OOS indexes + ANALYZE
├── src/
│   ├── db.py                                # psycopg v3 + SQLAlchemy connection manager
│   ├── data_generator/                      # Vectorized Poisson + FIFO simulator & PostgreSQL COPY loader
│   ├── modeling/                            # NegBin GLM, 1000x cluster bootstrap, substitution, Anchor Halo, WAPE
│   └── optimization/                        # Dynamic ABC-XYZ Safety Stock/ROP optimizer & 180-day CRN replay
├── scripts/run_pipeline.py                  # Cross-platform CLI (--mode test|full, --step phase1..4|all)
├── notebooks/01_executive_eda_and_validation.ipynb
├── dashboard/app.py                         # 4-page Streamlit + Plotly interactive app & What-If simulator
├── docs/executive_memo.md                   # 2-page VP-of-Operations consulting readout
├── reports/                                 # Verified JSON/MD outputs and 300-DPI PNG figures
└── tests/                                   # Pytest suites (generator, SQL integrity, modeling, optimization)
```

---

## Quickstart

### 1. Environment & PostgreSQL 16 Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
docker compose up -d
```

### 2. Run Full Production-Scale Pipeline (`180 days · 10 stores · 150 SKUs`)
```bash
python scripts/run_pipeline.py --mode full --step all
```
*(Or run `--mode test --step all` for the fast 14-day, 2-store, 20-SKU CI fixture.)*

### 3. Launch Interactive 4-Page Dashboard & Tests
```bash
streamlit run dashboard/app.py
pytest
ruff check .
```

See [docs/executive_memo.md](docs/executive_memo.md) for the full VP-of-Operations executive readout.
