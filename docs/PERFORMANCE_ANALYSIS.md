# Tier B Live-DB Performance Analysis (50,000 Entities)

This document breaks down the live PostgreSQL 16 + ClickHouse 24.11 Tier B benchmark numbers reported in [`BENCHMARKS.md`](../BENCHMARKS.md) (`--warmup 1 --repeats 3` on Docker Desktop / Windows 11) and explains **why** each stage takes the time it does, along with the concrete production optimization path.

---

## 1. Latency Breakdown (`full` Profile — 50,000 Entities, 1 Decision Hour)

| Stage | Measured p50 | Measured p95 | Share of E2E |
|---|---:|---:|---:|
| Policy compute (`evaluate_policy`, 50k entities) | **1.32 s** | 1.60 s | ~0.7% |
| ClickHouse `bid_decision_log` batch insert (50k rows) | **1.81 s** | 2.13 s | ~1.0% |
| ClickHouse feature read + decode (30d window, 50k entities) | **109.41 s** | 123.49 s | ~62.1% |
| Python feature aggregation, audit serialization & orchestration | **~63.65 s** | ~57.88 s | ~36.1% |
| **Total Synchronous `POST /v1/bidding/run` E2E** | **176.19 s** | **185.10 s** | **100%** |

**Key takeaway:** The core bidding math (`1.32 s`) and ClickHouse write path (`1.81 s`) take **3.13 seconds combined**. Over **98%** of the 176.19 s end-to-end runtime is spent transferring raw 30-day hourly rows out of ClickHouse into Python (`109.41 s`) and performing Python-side feature aggregation, Pydantic audit-row construction, and SHA-256 verification (`~63.65 s`).

---

## 2. Why ClickHouse Feature Read + Decode Takes 109.4 Seconds

1. **Raw 30-Day Hourly Row Transfer (36,000,000 Rows Over HTTP):**
   - `ClickHouseRepository.read_hourly_telemetry_arrays(snapshot_id, hour_ts - 30d, hour_ts)` fetches every raw hourly row in the trailing 30-day lookback window:
     \[
     50{,}000\text{ entities} \times 30\text{ days} \times 24\text{ hours} = 36{,}000{,}000\text{ hourly rows}
     \]
   - Rather than aggregating the 30-day window inside ClickHouse, the current implementation streams all 36M rows over the `clickhouse-connect` HTTP interface across Docker Desktop's localhost bridge on Windows and decodes them into Python/NumPy arrays.
2. **Design Trade-off (Exact Replay Parity vs. Pushdown):**
   - Fetching raw hourly arrays was originally chosen so that single-hour execution (`build_feature_batch`) and multi-day observational replay (`ReplayFeatureStepper`) share the exact same in-memory feature logic and bit-identical `float64` / checksum semantics.
   - At `tiny` (60 entities) or `demo` (2,000 entities) scale this is fast; at `full` (50,000 entities × 30 days = 36M rows) it becomes strictly network- and decode-bound.

---

## 3. Why the Remaining ~63.6 Seconds Is Python / API Orchestration Overhead

Inside `POST /v1/bidding/run` (`execute_bidding_hour` in `src/adquant/bidding/engine.py`), the ~63.6 s delta beyond raw read + compute + insert comes from four deterministic steps:

1. **In-Memory 30-Day Rolling Aggregation & Hierarchy Rollups (`src/adquant/bidding/features.py`):**
   - Grouping and summing 36M hourly rows in Python/NumPy across entity `(campaign_id, search_term)`, `cluster_id`, `sku_id`, and dataset-wide totals, plus aligning operational snapshots and prior-hour bids.
2. **50,000 Pydantic Audit Record Constructions (`BidDecisionRow`):**
   - `eval_res.records` materializes 50,000 full mathematical audit records (posterior `alpha0`/`beta0`, `selected_cvr`, all 4 guardrail stage before/after bids, `triggered_reasons`, `bypassed_constraints`) as validated Pydantic models before batch insertion.
3. **Deterministic SHA-256 Checksum & Post-Write Verification:**
   - Hashing all 50,000 `BidDecisionRow` records (`compute_decision_checksum`) and executing a ClickHouse post-insert count verification query before committing `status = 'completed'` in PostgreSQL `run_registry`.
4. **PostgreSQL Lock & Snapshot Verification Round-Trips:**
   - Verifying the sealed snapshot, acquiring the `uq_run_registry_single_active` execution lock, and committing the completed run metadata.

---

## 4. Production Optimization Path (Target: < 5 Seconds E2E for 50k Entities)

To bring `POST /v1/bidding/run` from `176.2 s` down to `< 5 s` at 50k-entity scale without changing any mathematical or audit guarantees:

1. **Push 30-Day Aggregations into ClickHouse SQL (720× Less Network Transfer):**
   - Replace the 36M-row raw hourly fetch with a parameterized ClickHouse `GROUP BY campaign_id, search_term` query (plus `GROUP BY cluster_id` and `GROUP BY sku_id` CTEs) over `[decision_hour - 30d, decision_hour)`.
   - Transfers **50,000 pre-aggregated rows** instead of **36,000,000 raw hourly rows**, reducing the `109.4 s` read + decode to **~0.3–1.0 s**.
2. **Pre-Aggregated ClickHouse Materialized Views (`SummingMergeTree`):**
   - Maintain daily/hourly rollups in a `SummingMergeTree` materialized view for instant 30-day window lookups and sub-50 ms profitability/anomaly queries.
3. **Columnar Batch Insert (Bypass Per-Row Pydantic Validation):**
   - Construct `BidDecisionRow` columns directly as NumPy / Arrow arrays from `evaluate_policy()` and pass them straight to `clickhouse-connect`'s columnar `insert()`, eliminating the ~60 s Python object-creation and serialization overhead.
