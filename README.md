# adquant

**Deterministic hourly algorithmic bidding, observational policy replay, and auditable financial analytics engine.**

> **Important Scope Statement:** `adquant` is a local **research and recommendation engine** modeled on an Amazon Sponsored Products-style domain (USD only). It is **not** an integrated Amazon/Meta live bid-execution platform and performs zero external advertising mutations.

---

## Prerequisites & Environment Setup

- **Python:** `3.12+` (`.python-version` pinned to `3.12`)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Data Plane (for full live-stack mode):** Docker + Docker Compose (or native PostgreSQL 16.6 + ClickHouse 24.11)

Copy `.env.example` to `.env` if customizing local loopback settings (all defaults bind strictly to `127.0.0.1` with synthetic-data-only credentials):

| Setting | Default (`.env.example`) | Purpose |
|---|---|---|
| `ADQUANT_MODE` | `local` | Loopback synthetic mode (`remote` requires `ADQUANT_REMOTE_AUTH_TOKEN`) |
| `ADQUANT_DEFAULT_SEED` | `42` | Deterministic `PCG64` root seed |
| `ADQUANT_PG_DSN` | `postgresql://adquant_app:adquant_app@127.0.0.1:5432/adquant` | Control-plane runtime role |
| `ADQUANT_PG_MIGRATE_DSN` | `postgresql://adquant_migrate:adquant_migrate@127.0.0.1:5432/adquant` | Control-plane DDL migration role |
| `ADQUANT_CH_HOST` / `PORT` | `127.0.0.1` / `8123` | ClickHouse HTTP interface |
| `ADQUANT_CH_INGEST_USER` | `adquant_ch_ingest` | Analytical write/ingest role |
| `ADQUANT_CH_ANALYTICS_USER` | `adquant_ch_analytics_ro` | Strict read-only analytics & MCP role |
| `ADQUANT_API_HOST` / `PORT` | `127.0.0.1` / `8000` | FastAPI REST service |
| `ADQUANT_MCP_HOST` / `PORT` | `127.0.0.1` / `8001` | FastMCP Streamable HTTP service |

Install dependencies:

```bash
uv sync --locked
```

---

## Three-Command Quickstart (Live Docker Stack)

```bash
# 1. Start PostgreSQL 16, ClickHouse 24.11, run one-shot SQL migrations, and boot API + MCP
docker compose up -d

# 2. Seed and seal the deterministic demo dataset (10 SKUs, 40 campaigns, 2,000 entities,
#    30 eval + 30 warm-up days anchored at 2026-06-01T00:00:00Z, seed=42, immutable v1 & v2)
uv run adquant seed

# 3. Run recursive observational policy replay (v1 vs v2) and inspect the deterministic diff
uv run adquant dry-run --baseline v1 --candidate v2
```

### Zero-Docker Walkthrough (No Containers Required)

Reviewers without Docker can execute the complete 10-step demonstration in memory against the real FastAPI app, FastMCP client, and deterministic simulator:

```bash
uv run python scripts/demo_walkthrough.py --mode in-memory --profile tiny
```

---

## Architecture & Public Contracts

### Dual-Plane Storage Separation
- **PostgreSQL 16 (Control Plane — `migrations/postgres/001_init.sql`):**
  Stores `skus`, `campaigns`, immutable `policies` (`v1` & `v2`, protected by trigger `trg_policies_immutable`), immutable sealed `snapshots` (`trg_snapshots_sealed_immutable`), and `run_registry` (enforcing a DB-level single-active-job lock `uq_run_registry_single_active`).
- **ClickHouse 24.11 (Analytics & Audit Plane — `migrations/clickhouse/001_init.sql`):**
  Stores `entity_universe`, sparse `hourly_telemetry`, frozen hourly `operational_snapshots`, `snapshot_shocks`, `bid_decision_log` (stage-by-stage mathematical & guardrail traces), and `replay_reports`. All analytical queries use `{param:Type}` binding and native-grain CTE pre-aggregation to prevent join multiplication.

### Pure Vectorized Bidding & Guardrail Pipeline (`src/adquant/bidding/`)
1. **Hierarchical Beta-Binomial CVR (`estimator.py`):** 30-day trailing window (`[H-30d, H)`), 4-tier fallback (`(sku_id, cluster_id)` -> `sku_id` -> dataset-wide -> `0.05`) clamped to `[1e-6, 0.999999]`, `posterior_mean` default or deterministic `PCG64` `thompson_sampling`.
2. **Value-Based Raw Bid (`policy.py`):** `raw_bid_cents = selected_cvr * aov_cents * margin_fraction * target_profit_factor` with strict invalid-financial-input rejection.
3. **Safety Guardrail Pipeline (`guardrails.py`):** `Raw bid -> Inventory (soft <14d, emergency <3d) -> Budget pacing (>1.25x expected fraction -> 0.85x dampener) -> Delta limits (±20%) -> Absolute bounds [10, 500] cents -> Half-up integer cent rounding`. Emergency inventory and triggered budget breakers bypass the lower delta limit; every bypassed constraint and triggered reason is recorded in execution order.

### REST API Routes (`src/adquant/api/main.py`)
- `POST /v1/bidding/run` — Synchronous single-hour bid recommendation & audit persistence (`409 EXECUTION_CONFLICT` if a job is active).
- `POST /v1/dry-run` — Synchronous observational policy replay returning `DryRunDiffReport` (`projection_status: "unavailable"`).
- `GET /v1/metrics/profitability` — Exact `Decimal` ACOS, ROAS, effective CPC, and historical-margin contribution profit (`tacos_status: "unavailable"`).
- `GET /v1/attribution/explain` — Exact stored decision trace reconstruction (`409 AMBIGUOUS_ATTRIBUTION` on multi-match collisions).
- `GET /v1/metrics/anomalies` — 14-day same-UTC-hour population-stddev anomaly detection (`> 2.5σ`, positive deviations only) with non-causal audit context.
- `GET /v1/dry-run/compare` — Deterministic comparison of two completed, compatible dry-run policy runs (`409 INCOMPATIBLE_RUNS` otherwise).
- `GET /health/live` & `GET /health/ready` — Liveness and dual-database schema readiness probes.

### Read-Only FastMCP Tools (`src/adquant/mcp/server.py`)
Exposes **exactly 4 read-only tools** over `stdio` (`adquant mcp --transport stdio`, stderr-only logging) and Streamable HTTP (`adquant mcp --transport http`, remote bearer auth when `ADQUANT_MODE=remote`):
1. `get_campaign_profitability`
2. `explain_bid_change`
3. `detect_spend_anomalies`
4. `compare_policy_dry_run`

### CLI Commands (`src/adquant/cli.py`)
`migrate`, `seed`, `run`, `dry-run`, `profitability`, `explain-bid`, `anomalies`, `mcp`.

---

## Quality Gates & Benchmarks

```bash
uv run ruff check .
uv run mypy --strict src/
uv run pytest -v
```

Measured scale benchmarks (`one_hour_full_50k`, `replay_30d_demo_1_44m`, `replay_30d_full_36m`, and `replay_90d_full_108m` up to **108,000,000 decisions/policy**) and exact reproduction commands are documented in [BENCHMARKS.md](BENCHMARKS.md).

---

## Known Limitations & Release Boundaries

All initial-release boundaries are deliberate and enforced in code (see [docs/decisions.md](docs/decisions.md)):

1. **Observational Replay Only (No Counterfactual Model):** `DryRunDiffReport` always returns `projected_spend_delta_cents: null`, `projected_profit_delta_cents: null`, `projection_status: "unavailable"`, and `projection_reason: "Observational replay has no counterfactual outcome model"`. Historical clicks and conversions do not respond to replayed bids.
2. **TACOS Unavailable:** `ProfitabilityResult` always returns `tacos: null` and `tacos_status: "unavailable"` because non-ad-attributed organic store revenue is out of scope.
3. **Recommendation-Only & Manual Execution:** No external Amazon/Meta ad-platform API mutations, no external credentials, and no automatic cron scheduler are included in this release.
4. **Bernoulli Synthetic Conversion Model:** Synthetic telemetry enforces `0 <= orders <= clicks` (0 or 1 conversion per click), documented as a synthetic simplification.
5. **Deterministic RNG Envelope:** `PCG64` random-stream bit-identity holds within the pinned Python, NumPy, and OS environment documented in [BENCHMARKS.md](BENCHMARKS.md).
6. **Live-Container Integration Tests:** Database-backed integration tests (`tests/integration/test_data_plane.py`, `test_seed_tiny.py`, `test_phase5_db_execution.py`) automatically skip when Docker PostgreSQL/ClickHouse are unreachable and run automatically when `docker compose up -d` is active.
