# adquant — Reproducible Benchmarks

Generated at: `2026-12-08T09:08:57Z`

## Hardware & Environment

- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (`12` logical cores)
- **System RAM:** `31.7 GiB`
- **Python:** `3.12.16`
- **NumPy:** `2.5.5`
- **Execution Environment:** Local synthetic in-memory benchmark mode (no live PostgreSQL/ClickHouse Docker containers attached; `audit_persist_ms` measures in-memory SHA-256 digest serialization rather than ClickHouse network I/O).

## Workload Summary

| Tier | Profile | Entities | Hours | Decisions / Policy | Policies | Mode | Cache | Reps | Feature Load (ms) | Decode/Array (ms) | Policy Compute (ms) | Diff (ms) | Audit Digest (ms) | Total (ms) | Throughput (dec/s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hour_full_50k` | `full` | 50,000 | 1 | 50,000 | 1 | `full_audit_records_in_memory` | `warm` | 1 | 1,401.82 | 46.98 | 757.93 | 2.68 | 0.93 | 2,210.35 | 22,620.9 | 201.96 |
| `replay_30d_demo_1_44m` | `demo` | 2,000 | 720 | 1,440,000 | 2 | `vectorized_in_memory_no_db` | `warm` | 1 | 48.70 | 0.37 | 1,490.88 | 13.39 | 17.59 | 1,577.29 | 1,825,911.2 | 201.96 |
| `replay_30d_full_36m` | `full` | 50,000 | 720 | 36,000,000 | 2 | `vectorized_in_memory_no_db` | `warm` | 1 | 1,260.02 | 6.75 | 39,893.08 | 155.81 | 393.37 | 41,759.54 | 1,724,157.0 | 201.96 |
| `replay_90d_full_108m` | `full` | 50,000 | 2,160 | 108,000,000 | 2 | `vectorized_in_memory_no_db` | `warm` | 1 | 1,343.26 | 6.97 | 89,863.00 | 375.51 | 1,196.39 | 92,927.84 | 2,324,384.1 | 201.96 |

## Honest Reporting Notes

- **Zero Workload Shrinking:** Every workload tier executes the full stated entity-hour count (`50,000` for 1-hour full, `1,440,000` decisions/policy for 30-day `demo`, `36,000,000` decisions/policy for 30-day `full`, and `108,000,000` decisions/policy for 90-day `full`).
- **Storage I/O Boundary:** Because this benchmark run executed without live Docker PostgreSQL/ClickHouse instances, `feature_load_ms` and `audit_persist_ms` measure in-memory fixture setup and binary SHA-256 digesting. End-to-end wall-clock times against live ClickHouse will additionally include columnar read/write I/O latency.
- **Determinism & dtype:** All numerical pipelines execute strictly in `float64` with deterministic `PCG64` seeding and half-up integer-cent rounding.

## Reproduction Command

```bash
uv run python scripts/benchmark.py --tiers one_hour_full_50k replay_30d_demo_1_44m replay_30d_full_36m replay_90d_full_108m --repeats 1 --cache-state warm --write-md BENCHMARKS.md
```
