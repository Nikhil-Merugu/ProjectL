# adquant — System Architecture

## 1. Architecture Status

Authoritative baseline architecture (aligned with [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md)).

Preserves the PostgreSQL/ClickHouse split while incorporating frozen operational snapshots, an explicit entity universe for sparse telemetry, run lifecycle control, and shared transport-independent application services.

## 2. System Context

Clients:

- CLI (`adquant`).
- REST consumers.
- MCP-compatible AI clients (`stdio` and Streamable HTTP).

Services:

- FastAPI control-plane & analytics API (synchronous execution for Phase 1–10 initial release).
- FastMCP read-only analytics server.

Storage:

- PostgreSQL 16 for mutable operational control-plane state (SKUs, campaigns, immutable policies, snapshots, run registry).
- ClickHouse for append-only sparse telemetry, entity universe, frozen hourly decision inputs, decision audit, and replay reports.

No external advertising-platform adapter, background worker queue (Redis/Celery/Kafka), or custom web frontend is included in the initial release.

## 3. Component Diagram

```text
CLI / REST
    |
    v
Bidding Application Services (single active execution lock)
    |
    +--> PostgreSQL repositories (runs, policies, snapshots)
    +--> ClickHouse feature repository (entity universe + sparse telemetry + hourly_decision_inputs)
    +--> Pure estimator + policy + guardrails (float64, PCG64)
    +--> ClickHouse audit & report repository
    +--> Run verification (row count & canonical checksum)

REST / MCP (stdio & Streamable HTTP)
    |
    v
Analytics Application Services (read-only)
    |
    +--> Entity, date, and ambiguity validation
    +--> Fixed parameterized semantic queries (Decimal aggregation)
    +--> Attribution and 14-day same-hour anomaly services
    +--> Typed result models

Generator
    |
    +--> PostgreSQL SKUs, campaigns, v1/v2 policies, snapshot manifest
    +--> ClickHouse entity universe, sparse hourly telemetry, hourly_decision_inputs, shocks
```

## 4. Package Structure

```text
adquant/
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── uv.lock
├── .env.example
├── docs/
│   └── decisions.md
├── migrations/
│   ├── postgres/
│   └── clickhouse/
├── src/adquant/
│   ├── config.py
│   ├── cli.py
│   ├── errors.py
│   ├── db/
│   │   ├── postgres.py
│   │   ├── clickhouse.py
│   │   └── migrate.py
│   ├── simulator/
│   │   └── generator.py
│   ├── bidding/
│   │   ├── models.py
│   │   ├── features.py
│   │   ├── estimator.py
│   │   ├── guardrails.py
│   │   ├── policy.py
│   │   ├── engine.py
│   │   └── dry_run.py
│   ├── metrics/
│   │   ├── models.py
│   │   └── semantic_layer.py
│   ├── mcp/
│   │   ├── validators.py
│   │   └── server.py
│   └── api/
│       └── main.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evals/
├── scripts/
│   └── benchmark.py
├── BENCHMARKS.md
└── README.md
```

## 5. Responsibility Boundaries

### 5.1 Transport Layer

REST, CLI, and MCP:

- Parse inputs and validate transport schemas.
- Enforce single-active-execution lock (`409` on concurrent execution for REST).
- Invoke shared application services.
- Serialize outputs (`stdout` kept clean for JSON/MCP `stdio`; diagnostics to `stderr`).

They must not duplicate bidding or financial calculations.

### 5.2 Application Services

Responsibilities:

- Resolve immutable policy and entity identity (`(campaign_id, search_term)` literal strings).
- Validate sealed snapshot coverage and warm-up intervals.
- Coordinate repositories without per-keyword SQL queries.
- Execute pure computation and verify persisted audit counts/checksums.
- Manage run lifecycle (`pending -> running -> completed | failed`).
- Map domain failures to structured error envelopes.

### 5.3 Pure Bidding Layer

Inputs:

- Immutable policy configuration.
- Frozen `float64` numeric feature arrays ordered by `(campaign_id, search_term)`.
- Explicit `numpy.random.Generator(PCG64(...))` seeded from a stable cryptographic digest of `(root_seed, snapshot_id, decision_hour)` (never Python's `hash()`).

Outputs:

- Decisions (`raw_bid_cents`, `pre_round_bid_cents`, half-up integer `final_bid_cents`).
- Mathematical inputs (`expected_contribution_per_click_cents`, posterior params, `aov_source`, `prior_source`).
- Ordered guardrail traces, bypassed constraints, and deterministic primary reason.

Restrictions:

- No database access, wall-clock reads, environment reads, UUID generation, or mutation of caller arrays.

### 5.4 Repository Layer

Responsibilities:

- Typed batch reads and writes.
- Fixed ClickHouse SQL templates with typed parameters (`{campaign_id:UUID}`) and separate credentials for **ingestion**, **analytics reads**, and **administrative migrations**.
- Bounded batch insertion and streaming/bounded feature reads.
- Transaction boundaries in PostgreSQL.

## 6. Recommendation Flow (`POST /v1/bidding/run` / CLI)

1. Receive explicit UTC hour-aligned `decision_hour`, `policy_version`, `campaign_ids`, and `random_seed`.
2. Acquire single-active-execution lock (return `409` if another execution is active) and check `Idempotency-Key`.
3. Validate sealed snapshot coverage (`30`-day trailing window `< H` + entity universe + `hourly_decision_inputs`).
4. Register run (`pending` -> `running`) in PostgreSQL before computation.
5. Load frozen features in bounded batch queries (no per-keyword queries).
6. Reject entities with invalid financials (`price_cents <= 0` or `margin_fraction <= 0`) or `daily_budget_cents == 0` from actionable bidding with structured failure outcomes.
7. Estimate CVR (`(sku_id, cluster_id)` with fallback chain), compute raw bid, apply guardrails with safety precedence, and round half-up to integer cents.
8. Persist audit chunks to ClickHouse.
9. Verify persisted row count and canonical checksum.
10. Mark run `completed` in PostgreSQL (a client disconnect or partial write never marks `completed`).

## 7. Observational Replay Flow (`POST /v1/dry-run` / CLI)

1. Validate `baseline` and `candidate` immutable policy versions, sealed snapshot, `[start_ts, end_ts)` interval (`<= 90` days), and `30`-day warm-up history.
2. Acquire single-active-execution lock (`409` on conflict for REST; CLI recommended for large replays).
3. Load entity universe, sparse telemetry, and frozen operational inputs in fixed `(campaign_id, search_term)` order.
4. Initialize independent `previous_bid` arrays for baseline and candidate from stored deterministic `initial_bid_cents` (`[30, 150]`).
5. Loop over evaluation hours `H` in `[start_ts, end_ts)`: evaluate both policies using only observations strictly `< H` and update each policy's `previous_bid = final_bid_cents`. No DB queries inside the hour loop.
6. Persist both decision sets (`is_dry_run=1`), verify counts/checksums, generate deterministic diff + top 20 divergences, persist report, and return `projection_status = "unavailable"`.

## 8. Analytics Flow (REST / MCP)

1. Parse typed request (converting inclusive date-only MCP inputs to end-exclusive UTC `[start_ts, end_ts)`).
2. Validate entities, bounds (`<= 90` days), and thresholds.
3. Execute fixed parameterized read-only ClickHouse queries using the analytics-read credential.
4. Aggregate financial totals with `decimal.Decimal` (null on zero denominator; no zero-filling unknown entities).
5. For `explain_bid_change`, enforce unique decision match or refuse with `AMBIGUOUS_ATTRIBUTION`.
6. For `detect_spend_anomalies`, evaluate 14-day same-UTC-hour reference baselines (`>= 7` observations, population std dev, positive z-score `> 2.5`) and join matching audit reasons as non-causal context without multiplying spend.

## 9. Run Lifecycle and Cross-Database Consistency

States: `pending`, `running`, `completed`, `failed`.

1. PostgreSQL registers the run before execution begins.
2. ClickHouse receives deterministic audit chunks.
3. Service verifies persisted row count and canonical checksum.
4. PostgreSQL marks the run `completed` (or `failed` with `error_code` on failure/interruption).
5. Uncertain inserts are reconciled against ClickHouse before any retry; incomplete runs cannot be compared.

## 10. Snapshot and Sparse Telemetry Model

A sealed snapshot fixes:

- Profile (`tiny`, `demo`, or `full`), `seed`, and coverage `[warmup_start_ts, eval_end_ts)`.
- Complete **entity universe** (`(campaign_id, search_term)`), ensuring zero-activity entities always receive decisions.
- Sparse `hourly_search_metrics` (inactive hours omitted; treated as `0` only inside sealed coverage).
- Frozen `hourly_decision_inputs` (historical price, costs, margin, inventory, avg daily sales, budget, status, initial bid) plus recorded shock schedules and checksum.

## 11. Determinism Model

Canonical ordering: `(decision_hour, campaign_id, search_term)`.

Canonical comparison excludes `run_id`, `request_id`, ingestion timestamps, and operational timings. Baseline and candidate recursive `previous_bid` states remain deterministic within each policy trajectory.

## 12. Deployment Model

Docker Compose services (all local ports bound to `127.0.0.1`):

- `postgres` (PostgreSQL 16 with persistent volume and healthcheck).
- `clickhouse` (ClickHouse with persistent volume and healthcheck).
- `migrate` (one-shot SQL migrations completing before API/MCP readiness).
- `api` (FastAPI service).
- `mcp` (FastMCP Streamable HTTP service, `transport="http"`).

MCP `stdio` runs as a separate client-launched process (`adquant mcp --transport stdio`) sharing the exact same tool and application service layer.
