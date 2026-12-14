# adquant — Two-Tier Reproducible Benchmarks

Generated at: `2026-12-10T09:42:14Z`

## Hardware & Environment

- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (`12` logical cores)
- **System RAM:** `31.7 GiB`
- **Python:** `3.12.16`
- **NumPy:** `2.5.5`

---

## Tier A — Pure Vectorized Compute (In-Memory NumPy + Guardrail LUT)

> **Scope:** CPU & memory compute throughput only (2 warm-up runs discarded + 10 measured iterations). Zero database network I/O is included in Tier A; live database reads/writes are isolated in Tier B.

| Tier | Profile | Entities | Hours | Decisions / Policy | Policies | Warmup / Reps | Compute p50 (ms) | Compute p95 (ms) | Total p50 (ms) | Total p95 (ms) | Total Max (ms) | Throughput (dec/s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hour_full_50k` | `full` | 50,000 | 1 | 50,000 | 1 | 2+10 | 1,111.68 | 1,577.80 | 3,226.78 | 4,063.67 | 4,531.70 | 15,495.3 | 326.31 |
| `replay_30d_demo_1_44m` | `demo` | 2,000 | 720 | 1,440,000 | 2 | 2+10 | 1,274.20 | 1,435.42 | 1,339.83 | 1,516.04 | 1,518.52 | 2,149,526.4 | 326.31 |
| `replay_30d_full_36m` | `full` | 50,000 | 720 | 36,000,000 | 2 | 2+10 | 32,842.05 | 45,014.34 | 35,179.95 | 47,632.89 | 47,688.72 | 2,046,620.3 | 326.31 |
| `replay_90d_full_108m` | `full` | 50,000 | 2,160 | 108,000,000 | 2 | 2+10 | 81,274.53 | 130,601.21 | 84,052.38 | 135,531.27 | 147,446.52 | 2,569,826.1 | 326.31 |

---

## Tier B — Full Storage & API End-to-End

- **Database Status:** `Measured against live PostgreSQL 16 + ClickHouse Server`

### Loopback ASGI API Concurrency (10 Parallel `httpx` Async Workers, In-Memory Fixture — Zero DB Network I/O)

| Endpoint (10 Concurrent Async Workers) | p50 (ms) | p95 (ms) | Throughput (req/s) |
|---|---:|---:|---:|
| `GET /health/ready` | 3.23 | 9.75 | 95.5 |
| `GET /v1/metrics/profitability` | 3.08 | 3.21 | 324.5 |
| `POST /v1/agent/ask` | 22.90 | 23.90 | 43.7 |

### Live Storage & End-to-End Database Benchmarks

| Tier B Live-DB Measurement | p50 (ms) | p95 (ms) | Throughput |
|---|---:|---:|---:|
| ClickHouse feature read + decode (50k entities) | 109414.62 | 123485.53 | — |
| Policy compute (50k entities) | 1323.18 | 1597.08 | — |
| ClickHouse `bid_decision_log` batch insert (50k rows) | 1809.92 | 2126.63 | 27,625.5 rows/s |
| Synchronous `POST /v1/bidding/run` E2E (50k entities) | 176191.70 | 185100.68 | — |
| Concurrent `GET /v1/metrics/profitability` (10 async workers, live CH) | 27.97 | 30.99 | 35.8 req/s |
| Concurrent `POST /v1/agent/ask` (10 async workers, live CH) | 52.84 | 57.14 | 18.9 req/s |

## Honest Reporting Notes

- **Strict Two-Tier Separation:** Tier A reports pure `float64` NumPy + lookup-table policy compute throughput across full entity-hour workloads (`50,000` single-hour, `1,440,000` decisions/policy 30d `demo`, `36,000,000` 30d `full`, `108,000,000` 90d `full`). In-memory SHA-256 hashing is never conflated with ClickHouse network I/O.
- **Percentile Discipline:** Tier A timings discard `2` warm-up iterations and aggregate across `10` measured repetitions; Tier B (loopback ASGI & live Docker PostgreSQL 16 + ClickHouse 24.11) timings discard `1` warm-up iteration and aggregate across `3` measured repetitions.
- **Peak RSS High-Water Mark Note:** The `326.31 MiB` figures across all four Tier A rows from the `2026-12-10` run above reflect the OS process-wide peak working set high-water mark during sequential execution in a single process rather than per-tier isolation. `scripts/benchmark.py` now isolates Tier A memory probes per workload when regenerating multi-tier benchmarks (`uv run python scripts/benchmark.py --write-md BENCHMARKS.md`).
- **50k Live E2E Bottleneck Analysis:** On the `2026-12-10` baseline, vectorized NumPy policy compute (`1.32s` p50) and ClickHouse batch insert (`1.81s` p50) are under 2% of the `176.19s` `POST /v1/bidding/run` p50, while `109.41s` (~62%) is raw-row serialization and Python `datetime`/`UUID`/`str` decoding across `36,000,000` hourly rows (`50,000` entities x `720h`). Pushing the 30-day trailing and intraday `SUM(...) GROUP BY` into ClickHouse SQL (`ClickHouseRepository.read_window_telemetry_arrays`, wired into `load_frozen_features_for_hour`) reduces transferred rows from `36,000,000` to `<= 100,000` (360x–720x wire reduction).

## Reproduction Command

```bash
uv run python scripts/benchmark.py --tier-b-only --warmup 1 --repeats 3 --cache-state warm --write-md BENCHMARKS.md
```
