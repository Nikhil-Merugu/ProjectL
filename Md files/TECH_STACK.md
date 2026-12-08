# adquant — Technology Stack

## 1. Selection Status

Authoritative baseline stack (aligned with [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md)).

Exact dependency and container image versions must be pinned in `pyproject.toml`, `uv.lock`, and `docker-compose.yml` during Phase 1–2. Do not use floating production dependency versions.

## 2. Runtime and Arithmetic

| Technology | Purpose |
|---|---|
| Python 3.12+ | Application services, CLI, and `decimal.Decimal` financial metrics |
| NumPy | Vectorized `float64` bidding math and `PCG64` seeded RNG |
| SciPy | Statistical utilities where required (e.g., seasonality verification) |

Contracts:

- Use `float64` for bidding arrays and intermediate mathematical calculations.
- Use `decimal.Decimal` for financial metric aggregation and documented rounding.
- Round final recommended bids to integer cents using **nearest cent, half up**.
- Observed money fields (`price_cents`, `spend_cents`, `revenue_cents`, `final_bid_cents`) are integer amounts and must never be silently downcast to `float32`.

## 3. API and Validation

| Technology | Purpose |
|---|---|
| FastAPI | Synchronous REST endpoints, single-execution lock, and health checks |
| Pydantic v2 | Request, response, immutable policy, and structured error validation |
| pydantic-settings | Typed environment configuration loaded at startup |

API handlers invoke shared application services and must not duplicate bidding or financial formulas.

## 4. Databases and Credentials

### 4.1 PostgreSQL 16

Purpose:

- `skus` (current catalog state and stored generated `margin_pct`).
- `campaigns`.
- `policies` (immutable versioned configurations).
- `snapshots` (sealed dataset manifests and coverage metadata).
- `runs` (run lifecycle, single-execution coordination, idempotency, expected counts/checksums).

Driver:

- `psycopg` v3 and `psycopg_pool` (`AsyncConnectionPool(..., open=False)` managed in service lifespan).

### 4.2 ClickHouse

Purpose:

- Complete entity universe per snapshot.
- Sparse `hourly_search_metrics`.
- Frozen `hourly_decision_inputs` (historical operational state & initial bids).
- Append-only `bid_decision_log`.
- `dry_run_reports`.

Client & Security:

- `clickhouse-connect` (using pinned release async/sync factories without blocking async event loops).
- Fixed SQL templates with server-side typed parameters (`WHERE campaign_id = {campaign_id:UUID}`).
- Separate credentials configured for:
  1. **Ingestion** (seed / audit writes).
  2. **Analytics reads** (read-only MCP & metrics queries).
  3. **Administrative migrations** (DDL setup).
- No database query may execute inside a per-keyword or per-hour simulation loop.

## 5. MCP

| Technology | Purpose |
|---|---|
| FastMCP | Read-only analytics server exposing exactly 4 business tools |

Required transports (one shared tool layer):

- `stdio` (`adquant mcp --transport stdio`, diagnostics to `stderr` only).
- Streamable HTTP (`transport="http"`, not legacy SSE).

## 6. CLI

Console entry point: `adquant` (Python `argparse`, no extra CLI framework needed).

Required commands:

- `adquant seed [--profile tiny|demo|full] [--seed 42]`
- `adquant dry-run [--baseline v1] [--candidate v2] [--start-ts ...] [--end-ts ...]`
- `adquant bidding run --decision-hour ... --policy v1`
- `adquant mcp --transport stdio|http`
- `adquant benchmark [--profile ...]`

CLI is the recommended interface for large 30-day and 90-day replay workloads.

## 7. Packaging and Infrastructure

| Technology | Purpose |
|---|---|
| `uv` | Dependency management, lockfile (`uv.lock`), and command execution |
| Docker | Reproducible pinned service images |
| Docker Compose | Local `postgres`, `clickhouse`, one-shot `migrate`, `api`, and `mcp` HTTP services |
| SQL migrations | Ordered, repeatable schema management |

Rules:

- Migrations must complete (`service_completed_successfully`) before `api` and `mcp` become ready.
- Local ports bind to `127.0.0.1`.
- Synthetic seeding is an explicit command (`adquant seed`), never an automatic boot side effect.

## 8. Testing and Quality Gates

| Technology | Purpose |
|---|---|
| `pytest` | Unit, real-DB integration, REST, MCP transport, and 34+ adversarial evals |
| `Ruff` | Linting and formatting |
| `mypy --strict` | Strict static type checking on `src/` |
| `Decimal` / NumPy / Pandas | Independent ground-truth fixtures |
| HTTPX / FastAPI TestClient | Real REST interface verification |
| FastMCP Client | Real `stdio` and Streamable HTTP transport verification |

Mandatory checks (all must exit `0`):

```bash
uv run ruff check .
uv run mypy --strict src/
uv run pytest
```

## 9. Not Selected

Do not introduce in the initial release:

- React, Vue, or any frontend framework.
- Redis, Celery, or Kafka.
- Vector databases or LLM orchestration frameworks.
- Kubernetes or external observability platforms.

## 10. Reproducibility Metadata

Every run records:

- Python, NumPy, SciPy, and database client versions.
- Code revision or container image digest.
- RNG bit generator (`PCG64`), root seed (`42`), and digest-based hour-seed derivation.
- Immutable policy configuration digest.
- Sealed snapshot ID and coverage checksum.
- `(campaign_id, search_term)` canonical ordering and `float64` dtype contract.
