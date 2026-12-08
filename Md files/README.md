# adquant

## Deterministic Advertising Bidding and Auditable Analytics

adquant is a local Python research system for margin-aware advertising bid recommendations, observational policy replay, and read-only financial analytics (Amazon Sponsored Products-style synthetic simulation, USD only).

It combines:

- `(sku_id, cluster_id)` Beta-Binomial CVR shrinkage with deterministic fallback.
- Deterministic safety guardrails (`Inventory -> Budget -> Delta -> Absolute Bounds -> Half-Up Integer Rounding`).
- Append-only decision audit (`raw_bid_cents`, `pre_round_bid_cents`, `final_bid_cents`, `expected_contribution_per_click_cents`).
- Observational policy replay on frozen snapshots with independent recursive previous-bid trajectories.
- `decimal.Decimal` financial metrics and 14-day same-UTC-hour anomaly detection.
- Synchronous REST, CLI, and read-only FastMCP (`stdio` and Streamable HTTP) interfaces.

## Project Status

Authoritative implementation baseline (see [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md)).

No repository implementation, deployment, or benchmark result is claimed until verified by automated tests.

Initial release boundaries:

- **Recommendation-only:** calculates and records bids; does not update external ad platforms.
- **Observational replay:** `projected profitability` is explicitly unavailable (`"Observational replay has no counterfactual outcome model"`).
- **No total-revenue source:** `TACOS` is explicitly unavailable.
- **Local synthetic-data mode:** no custom dashboard, no automatic scheduling, no remote hosting acceptance.

## Main Capabilities

### Bidding & Guardrails

- Trailing 30-day `(sku_id, cluster_id)` CVR prior (`cluster -> SKU -> dataset -> 0.05`, clamped `[0.000001, 0.999999]`), `posterior_mean`, and optional `PCG64` Thompson Sampling.
- Margin-aware value-based raw bid rule (`selected_cvr * aov_cents * margin_fraction * target_profit_factor`).
- Safety-precedence guardrails where emergency inventory (`< 3` days) and triggered budget pacing breakers (`> 1.25 * (utc_hour / 24)`) cannot be reversed by the lower delta limit (`±20%`), followed by `[10, 500]` bounds and half-up integer cent rounding.
- Seeded immutable policies: `v1` (`M=20`, `target_profit_factor=0.80`) and `v2` (`M=40`, `target_profit_factor=0.70`).

### Observational Replay

- Sparse hourly telemetry paired with a separate `snapshot_entities` universe (`(campaign_id, search_term)` literal strings) so zero-activity entities always receive decisions.
- Independent recursive `previous_bid` state for baseline and candidate starting from deterministic `[30, 150]`-cent `initial_bid_cents`.
- Persisted `is_dry_run=1` runs, guardrail histograms, bid-delta summaries, and top 20 divergences.

### Analytics & MCP

- Fixed `decimal.Decimal` formulas (`ACOS`, `ROAS`, `Effective CPC`, historical-margin `Contribution profit`) returning `null` on zero denominators.
- 14-day same-UTC-hour spend/CPC anomaly detection (`>= 7` reference observations, population std dev, `z > 2.5`, audit reasons labeled as non-causal context).
- Read-only FastMCP tools (`stdio` and `transport="http"`):
  - `get_campaign_profitability`
  - `explain_bid_change` (supports optional `campaign_id`/`run_id`, refuses ambiguity with `AMBIGUOUS_ATTRIBUTION`)
  - `detect_spend_anomalies`
  - `compare_policy_dry_run`

## Technology Stack

Python 3.12+, FastAPI, Pydantic v2, `pydantic-settings`, PostgreSQL 16 (`psycopg` v3 / `psycopg_pool`), ClickHouse (`clickhouse-connect`), FastMCP, NumPy (`float64`, `PCG64`), SciPy, Docker Compose, `uv`, `pytest`, Ruff, `mypy --strict`. See [TECH_STACK.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/TECH_STACK.md).

## Quickstart (Planned Three-Command Flow)

Prerequisites: Docker with Compose, `uv`, and `.env` copied from [.env.example](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/.env.example).

```bash
docker compose up -d
uv run adquant seed --profile demo
uv run adquant dry-run --baseline v1 --candidate v2
```

Dataset profiles (`+30` warm-up days, eval start `2026-06-01T00:00:00Z`, seed `42`, `70%` thin-data entities):

- `tiny`: 3 SKUs, 6 campaigns, 60 entities, 7 evaluation days
- `demo`: 10 SKUs, 40 campaigns, 2,000 entities, 30 evaluation days
- `full`: 50 SKUs, 200 campaigns, 50,000 entities, 90 evaluation days

## REST API

- `POST /v1/bidding/run` (synchronous; single-active-job lock, `409` on conflict)
- `POST /v1/dry-run` (synchronous; single-active-job lock; CLI recommended for large replays)
- `GET /v1/metrics/profitability`
- `GET /health/live`
- `GET /health/ready`

See [API_DOCUMENTATION.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/API_DOCUMENTATION.md).

## Development Checks

```bash
uv run ruff check .
uv run mypy --strict src/
uv run pytest
```

## Documentation

- [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md) — Authoritative approved contracts (`C01–C22`).
- [PRD.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/PRD.md) — Product requirements.
- [DESIGN.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/DESIGN.md) — Interaction and presentation guidelines.
- [TECH_STACK.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/TECH_STACK.md) — Technology and dependency rules.
- [TASKS.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/TASKS.md) — 10-phase development roadmap.
- [ARCHITECTURE.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/ARCHITECTURE.md) — Component boundaries and flows.
- [DATABASE_SCHEMA.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/DATABASE_SCHEMA.md) — PostgreSQL and ClickHouse schemas.
- [API_DOCUMENTATION.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/API_DOCUMENTATION.md) — REST and MCP contracts.
- [USER_FLOWS.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/USER_FLOWS.md) — User journeys.
- [ACCEPTANCE_CRITERIA.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/ACCEPTANCE_CRITERIA.md) — Release gates.
