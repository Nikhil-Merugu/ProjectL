# adquant — Development Roadmap (10-Phase Baseline)

Source of truth: [Below is the adquant implementation baseline.docx](file:///c:/Users/mnikhil/Desktop/ProjectL/Below%20is%20the%20adquant%20implementation%20baseline.docx) and [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md).

## 1. Execution Rules

- Follow the 10-phase build order cleanly from `Phase 1` through `Phase 10`.
- All blocking decisions (`C01–C22`) are recorded in [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md); do not invent alternative business fallbacks.
- Every phase must pass `uv run ruff check .`, `uv run mypy --strict src/`, and `uv run pytest` before advancing.
- Never claim blocked capabilities (`projected profitability`, `TACOS`, live external bid updates) as implemented.

Task status values: `TODO` | `IN_PROGRESS` | `BLOCKED` | `DONE`

---

## Phase 1 — Foundation (`T02`)

**Goal:** Repository scaffolding, package configuration, typed settings, CLI skeleton, quality checks, and aligned documentation.

- **Files:** `pyproject.toml`, `uv.lock`, `.env.example`, `src/adquant/config.py`, `src/adquant/cli.py`, `src/adquant/errors.py`, `docs/decisions.md`.
- **Actions:**
  - Configure `src/` layout and register `adquant` console entry point (`argparse`).
  - Pin Python 3.12+ dependencies (`fastapi`, `pydantic`, `pydantic-settings`, `psycopg[binary]`, `psycopg-pool`, `clickhouse-connect`, `fastmcp`, `numpy`, `scipy`, `ruff`, `mypy`, `pytest`, `httpx`, `pandas`).
  - Implement typed startup settings validating DB credentials (including separate ClickHouse roles: migration, ingestion, analytics read-only) and rejecting invalid configs.
- **Done when:** Package installs via `uv`, `adquant --help` works, configuration tests pass, and `ruff` / `mypy --strict` / `pytest` exit `0`.

---

## Phase 2 — Data Plane (`T03`, `T04`, `T05`)

**Goal:** Docker Compose stack, ordered migrations, typed repositories, entity universe, snapshots, and run registry.

- **Files:** `Dockerfile`, `docker-compose.yml`, `migrations/postgres/`, `migrations/clickhouse/`, `src/adquant/db/migrate.py`, `src/adquant/db/postgres.py`, `src/adquant/db/clickhouse.py`.
- **Actions:**
  - Configure `postgres`, `clickhouse`, one-shot `migrate`, `api` (initial health-only bootstrap), and `mcp` HTTP services on `127.0.0.1` with persistent volumes and `service_healthy` / `service_completed_successfully` gating.
  - Implement PostgreSQL schema (`skus`, `campaigns`, `policies`, `snapshots`, `runs`) with constraints and `AsyncConnectionPool(..., open=False)` lifespan management.
  - Implement ClickHouse schema (`snapshot_entities`, sparse `hourly_search_metrics`, `hourly_decision_inputs`, `snapshot_shocks`, `bid_decision_log`, `dry_run_reports`) using `{param:Type}` parameterized templates and bounded batch ingestion.
- **Done when:** Clean-volume and restart Docker boot succeed, failed migrations block readiness, and real-DB round-trip/quoting/constraint integration tests pass.

---

## Phase 3 — Tiny Dataset (`T06`, `T07` — `tiny` profile)

**Goal:** Deterministic `tiny` generator (`3` SKUs, `6` campaigns, `60` entities, `7` eval days + `30` warm-up days, eval start `2026-06-01T00:00:00Z`, root seed `42`).

- **Files:** `src/adquant/simulator/generator.py`.
- **Actions:**
  - Generate stable UUIDs, literal `(campaign_id, search_term)` entity universe, initial bids (`[30, 150]` cents), `v1` and `v2` seeded policies, sparse telemetry (`0 <= orders <= clicks`), 70% thin-data entities (`< 10` clicks in every 30-day window), seasonality, and recorded shocks.
  - Seal snapshot with integrity checksum and safe rerun behavior.
- **Done when:** Repeated generation produces identical canonical data, thin-data invariant holds independently, and shocks/seasonality are verifiable.

---

## Phase 4 — Mathematics (`T08`, `T09`, `T10`, `T11`)

**Goal:** Pure vectorized bidding mathematics (`float64`, `PCG64`), guardrails, and policy composition.

- **Files:** `src/adquant/bidding/models.py`, `estimator.py`, `guardrails.py`, `policy.py`.
- **Actions:**
  - Implement `(sku_id, cluster_id)` trailing 30-day prior with 4-step fallback (`cluster -> SKU -> dataset -> 0.05`, clamped `[0.000001, 0.999999]`), `posterior_mean`, and `PCG64` Thompson Sampling seeded via stable digest of `(root_seed, snapshot_id, decision_hour)`.
  - Implement `raw_bid_cents`, `expected_contribution_per_click_cents`, `Inventory -> Budget -> Delta -> Absolute Bounds -> Half-Up Integer Rounding` pipeline with safety precedence exceptions and deterministic primary reason priority.
  - Reject nonpositive price/margin and `daily_budget_cents == 0` with non-actionable structured outcomes.
- **Done when:** Independent numerical fixtures, boundary tests, and emergency-vs-delta precedence tests pass with zero DB/clock access.

---

## Phase 5 — Audited Execution (`T12`, `T13`)

**Goal:** Frozen historical feature loading, recommendation engine, audit persistence, and run checksum verification.

- **Files:** `src/adquant/bidding/features.py`, `src/adquant/bidding/engine.py`.
- **Actions:**
  - Load entity universe, sparse trailing `< H` telemetry, and `hourly_decision_inputs` in bounded batch queries (no per-keyword queries).
  - Persist `runs` lifecycle (`pending -> running -> completed | failed`), stream `bid_decision_log` chunks (`raw_bid_cents`, `pre_round_bid_cents`, `final_bid_cents`, `aov_source`, `prior_source`, traces), and verify row counts/checksums before completion.
- **Done when:** Every `tiny`-dataset decision can be reconstructed from its stored audit record and future-data injection cannot alter earlier decisions.

---

## Phase 6 — Replay (`T14`)

**Goal:** Recursive baseline/candidate observational replay and deterministic comparison.

- **Files:** `src/adquant/bidding/dry_run.py`.
- **Actions:**
  - Evaluate `baseline` and `candidate` from identical `initial_bid_cents` with independent recursive `previous_bid = final_bid_cents` trajectories over `[start_ts, end_ts)`.
  - Persist both runs (`is_dry_run=1`), compute deterministic diff, guardrail histograms, top 20 divergences, and explicit `projection_status: "unavailable"`.
- **Done when:** Identical policies produce zero divergence, production state is unchanged, and repeated runs produce identical canonical outputs.

---

## Phase 7 — Analytics (`T16`, `T17`, `T18`)

**Goal:** `decimal.Decimal` semantic metrics, bid attribution, 14-day same-hour anomaly detection, and shared validators.

- **Files:** `src/adquant/metrics/models.py`, `src/adquant/metrics/semantic_layer.py`, `src/adquant/mcp/validators.py`.
- **Actions:**
  - Implement `ACOS`, `ROAS`, `Effective CPC`, and historical-margin `Contribution profit` (`null` on zero denominator; distinct unknown vs no-observation states).
  - Implement `explain_bid_change` with optional `campaign_id`/`run_id` and `AMBIGUOUS_ATTRIBUTION` refusal.
  - Implement 14-day same-UTC-hour anomaly detection (`>= 7` valid refs, population std dev, `z > 2.5`, zero-variance undefined, non-multiplying audit reason context).
- **Done when:** Independent `Decimal` ground-truth fixtures pass and ambiguous/invalid queries fail explicitly.

---

## Phase 8 — Interfaces (`T19`, `T20`)

**Goal:** Complete synchronous REST API, CLI commands, and FastMCP `stdio` + Streamable HTTP server.

- **Files:** `src/adquant/api/main.py`, `src/adquant/mcp/server.py`, `src/adquant/cli.py`.
- **Actions:**
  - Implement `POST /v1/bidding/run`, `POST /v1/dry-run` (with single-active-job `409` conflict lock and `Idempotency-Key`), `GET /v1/metrics/profitability`, and `/health/*`.
  - Expose the 4 read-only MCP tools over `stdio` and Streamable HTTP (`transport="http"`).
- **Done when:** Real HTTP and MCP (`stdio` + Streamable HTTP) client tests pass and REST/MCP/CLI results match.

---

## Phase 9 — Scale and Hardening (`T15`, `T21`, `T22`)

**Goal:** `demo` (`2,000` entities / `30` days) and `full` (`50,000` entities / `90` days) profiles, failure/recovery tests, 34+ adversarial evaluations, and benchmarks.

- **Files:** `scripts/benchmark.py`, `BENCHMARKS.md`, `tests/evals/`, `tests/integration/`.
- **Actions:**
  - Run separate benchmarks for 1-hour 50k repricing, 30-day replay, and 90-day replay (reporting query, decode, compute, diff, write, end-to-end timings, peak memory, versions, and hardware).
  - Execute 34+ distinct adversarial evaluation cases (10 formula, 10 attribution fidelity, 14 adversarial/refusal) plus interrupted-run and DB outage tests.
- **Done when:** Measured benchmark evidence exists, failure recovery passes, and all 34+ eval cases pass.

---

## Phase 10 — Presentation and Release (`T23`)

**Goal:** Finalize `README.md`, quickstart, demonstration script, CI gates, and limitations.

- **Files:** `README.md`, `BENCHMARKS.md`, CI workflow config.
- **Actions:** Verify clean-checkout three-command quickstart and rehearse the full demonstration proof:
  1. Start services (`docker compose up -d`).
  2. Seed `demo` dataset (`v1`: `M=20, factor=0.80`; `v2`: `M=40, factor=0.70`).
  3. Compare `v1` and `v2`, inspect a large divergence, and explain its exact guardrail trace.
  4. Repeat comparison and prove canonical equality.
  5. Query profitability via MCP and demonstrate a refused ambiguous attribution request.
  6. Present measured benchmarks and explain the observational replay limitation (`projection_status: "unavailable"`).
- **Done when:** Another engineer can reproduce the entire demonstration and all quality gates from a clean checkout.
