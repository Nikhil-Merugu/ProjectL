# adquant — Two-Tier Reproducible Benchmarks

Generated at: `2026-12-09T06:45:47Z`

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

- **Database Status:** `not_run_on_host (PostgreSQL 5432 / ClickHouse 8123 not listening)`

### Loopback ASGI API Concurrency (10 Parallel `httpx` Async Workers, In-Memory Fixture — Zero DB Network I/O)

| Endpoint (10 Concurrent Async Workers) | p50 (ms) | p95 (ms) | Throughput (req/s) |
|---|---:|---:|---:|
| `GET /health/ready` | 6.01 | 8.94 | 116.4 |
| `GET /v1/metrics/profitability` | 7.69 | 10.74 | 130.0 |
| `POST /v1/agent/ask` | 34.43 | 50.21 | 29.3 |

### Live Storage & End-to-End Database Benchmarks

| Tier B Live-DB Metric | Status on This Host |
|---|---|
| ClickHouse feature read + decode (50k entities) | `not_run_on_host` (`127.0.0.1:8123` not listening) |
| Policy compute inside E2E pipeline (50k entities) | `not_run_on_host` (see Tier A for isolated compute p50/p95) |
| ClickHouse `bid_decision_log` batch insert (50k rows) | `not_run_on_host` (`127.0.0.1:8123` not listening) |
| Synchronous `POST /v1/bidding/run` E2E (50k entities) | `not_run_on_host` (`127.0.0.1:5432` / `8123` not listening) |
| Concurrent `GET /v1/metrics/profitability` + `POST /v1/agent/ask` (live DB) | `not_run_on_host` (lock-isolation & parallel Decimal consistency verified in `tests/integration/test_phase11_production_validation.py`) |

Run live Tier B storage & API benchmarks once PostgreSQL 16 + ClickHouse are running:

```bash
docker compose up -d
uv run adquant migrate
uv run adquant seed --profile full --seed 42
uv run python scripts/benchmark.py --tier-b-only --warmup 2 --repeats 10 --write-md BENCHMARKS.md
```

## Honest Reporting Notes

- **Strict Two-Tier Separation:** Tier A reports pure `float64` NumPy + lookup-table policy compute throughput across full entity-hour workloads (`50,000` single-hour, `1,440,000` decisions/policy 30d `demo`, `36,000,000` 30d `full`, `108,000,000` 90d `full`). In-memory SHA-256 hashing is never conflated with ClickHouse network I/O.
- **Percentile Discipline:** All reported p50 (median), p95, and max timings discard 2 warm-up iterations and aggregate across 10 measured repetitions.

## Reproduction Command

```bash
uv run python scripts/benchmark.py --tier-b-only --warmup 2 --repeats 10 --cache-state warm --write-md BENCHMARKS.md
```
