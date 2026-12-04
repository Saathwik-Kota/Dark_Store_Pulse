# PostgreSQL Index Optimization Benchmark (`EXPLAIN (ANALYZE, BUFFERS)`)

| Query Workload | Before (ms) | After (ms) | Speedup | Before Buffers | After Buffers | Buffer Reduction | Primary Plan Change |
|---|---:|---:|---:|---:|---:|---:|---|
| Gaps-and-Islands Stockout Episode Extraction (Store 1 OOS Slice) | 167.55 | 34.84 | **4.81x** | 31,855 | 149 | 99.5% | `Aggregate, Gather Merge, Seq Scan(fact_inventory_snapshots)` -> `Aggregate, Index Only Scan(idx_inv_oos_partial), Sort` |
| Full Store-SKU Ordered Gaps-and-Islands Transition Scan (Stores 1-2) | 657.04 | 342.31 | **1.92x** | 31,765 | 4,260 | 86.6% | `Aggregate, Seq Scan(fact_inventory_snapshots), Sort` -> `Aggregate, Index Only Scan(idx_inv_store_sku_ts), Subquery Scan` |
| Rolling 4-Week Seasonal Baseline & Sales Join (Store 1, 14-Day Window) | 350.44 | 92.84 | **3.77x** | 52,595 | 12,745 | 75.8% | `Aggregate, Gather, Hash` -> `Aggregate, Bitmap Heap Scan(fact_orders), Bitmap Index Scan(idx_orders_store_ts)` |
