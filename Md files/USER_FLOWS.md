# adquant — User Journeys

## 1. Scope

These journeys cover CLI, synchronous REST, and read-only MCP (`stdio` and Streamable HTTP) interactions for the initial local research release (`USD` only, Amazon Sponsored Products-style synthetic data, no custom web dashboard).

## 2. Journey A — Developer Starts the Local Environment and Seeds Data

Actor: Engineering operator or developer.

Preconditions:

- Docker with Compose and `uv` installed.
- `.env` copied from `.env.example`.

Flow:

1. Run `docker compose up -d`.
2. `postgres` and `clickhouse` start and pass health checks.
3. One-shot `migrate` applies PostgreSQL and ClickHouse SQL migrations (`service_completed_successfully`).
4. `api` and `mcp` HTTP services become ready (`GET /health/ready` returns `200`).
5. Run `uv run adquant seed --profile demo` (or `tiny` / `full`).
6. Generator creates SKUs, campaigns, seeded immutable `v1` and `v2` policies, entity universe, sparse hourly telemetry (with 30-day warm-up before `2026-06-01T00:00:00Z`), frozen `hourly_decision_inputs`, deterministic initial bids (`[30, 150]` cents), and recorded inventory/CPC shocks.
7. Snapshot is sealed with integrity checksum and printed to output.

Failures:

- Invalid config fails startup explicitly; migration failure keeps `api`/`mcp` unready; duplicate seed reruns follow safe refuse/resume manifest behavior; incomplete seeding leaves snapshot unsealed.

## 3. Journey B — Researcher Compares Policies (`v1` vs `v2`)

Actor: Quantitative researcher.

Flow:

1. Run `uv run adquant dry-run --baseline v1 --candidate v2` (or `POST /v1/dry-run` for smaller profiles; CLI recommended for `full` 30/90-day replays).
2. Service resolves sealed snapshot and interval (defaulting to the seeded fixture interval when dates are omitted) and checks `30`-day warm-up coverage.
3. Baseline and candidate initialize identical `initial_bid_cents` and evaluate in fixed `(campaign_id, search_term)` order using only observations strictly `< H`.
4. Both policies maintain independent recursive `previous_bid` trajectories (`prev_bid = final_bid_cents` of `H-1`).
5. Both decision runs are persisted (`is_dry_run=1`), verified by row count and checksum, and compared.
6. Report returns entity/decision/changed counts, guardrail histograms, bid-delta summary, top 20 divergences, and `projection_status: "unavailable"` (`"Observational replay has no counterfactual outcome model"`).

Failures:

- Unknown policy (`404`), unsealed snapshot or missing warm-up coverage (`409`/`422`), concurrent active job on REST (`409 EXECUTION_IN_PROGRESS`), or failed audit write (run marked `failed`, never `completed`).

## 4. Journey C — Operator Generates Hourly Recommendations

Actor: Engineering operator or approved local REST/CLI client.

Flow:

1. Submit `POST /v1/bidding/run` (or `adquant bidding run`) with UTC hour-aligned `decision_hour`, `policy_version`, `snapshot_id`, `campaign_ids`, and `random_seed`.
2. Service acquires single-execution lock and checks `Idempotency-Key`.
3. Service loads frozen `30`-day trailing features `< decision_hour` and effective operational inputs in one bounded read.
4. Entities with `price_cents <= 0`, `margin_fraction <= 0`, or `daily_budget_cents == 0` receive non-actionable structured failure outcomes; eligible entities compute CVR posterior, raw bid, guardrails in safety precedence order, and half-up integer cent `final_bid_cents`.
5. Audit records are persisted to ClickHouse, verified by count and checksum, and the run is marked `completed`. No external ad platforms are mutated.

## 5. Journey D — Analyst Reviews Campaign Profitability

Actor: Advertising analyst.

Entry points: `GET /v1/metrics/profitability` or MCP `get_campaign_profitability`.

Flow:

1. Supply `campaign_id` and dates/timestamps (MCP inclusive calendar dates convert internally to `[start_ts, end_ts)` UTC, max 90 days).
2. Service executes parameterized read-only query and aggregates spend, attributed revenue, clicks, `ACOS`, `ROAS`, `Effective CPC`, and historical-margin `contribution_profit_cents` using `decimal.Decimal`.
3. Known campaigns with zero observations return `no_observations: true` and `null` ratios; zero denominators return `null` with `insufficient_data: true`; unknown campaigns return `404` / not-found error.

## 6. Journey E — Analyst Explains a Bid Change

Actor: Advertising analyst.

Flow:

1. Call MCP `explain_bid_change(sku_id, search_term, decision_hour, campaign_id=None, run_id=None)` (`search_term` preserved literally).
2. If exactly one stored decision matches, return `prev_bid_cents`, `raw_bid_cents`, `pre_round_bid_cents`, `final_bid_cents`, `expected_contribution_per_click_cents`, `aov_cents` (`aov_source`), `margin_fraction`, `prior_source`, posterior params, primary `reason_code`, ordered `triggered_reason_codes`, `bypassed_constraints`, and `math_trace_json`.
3. If multiple decisions match (across campaigns or runs) and no selector resolves them, refuse with `AMBIGUOUS_ATTRIBUTION`.

## 7. Journey F — Analyst Detects Spend and CPC Anomalies

Actor: Advertising analyst.

Flow:

1. Call MCP `detect_spend_anomalies(start_date, end_date, z_score_threshold=2.5)`.
2. For each `(campaign_id, hour)`, compare spend and effective CPC against the **same UTC hour over the previous 14 days** (excluding target hour), requiring `>= 7` valid observations (zero-click hours excluded from CPC reference), using population std dev (`ddof=0`) and flagging positive deviations `> z_score_threshold`.
3. Zero-variance baselines return explicit `undefined_statistic: true` (`z_score: null`); insufficient baselines (`< 7` refs) return explicit `insufficient_baseline: true`.
4. Matching audit `reason_code`s are joined without multiplying spend totals and explicitly labeled as **context—not proof of causation**; missing audit rows return unattributed status.

## 8. Journey G — Analyst Compares Existing Dry Runs

Actor: Quantitative researcher or analyst.

Flow:

1. Call MCP `compare_policy_dry_run(baseline_run_id, candidate_run_id)`.
2. Service verifies both runs exist, are `completed`, are dry runs, and share compatible `snapshot_id`, interval, entity universe, and initial state.
3. Returns deterministic comparison report with `projection_status: "unavailable"`. Incompatible or incomplete runs return explicit conflict/not-found errors.

## 9. Journey H — Operator Investigates a Failed Run

Actor: Engineering operator.

Flow:

1. Inspect `runs` table / logs for `run_id`, `status = 'failed'`, `error_code`, `expected_decision_rows`, and `persisted_decision_rows`.
2. Reconcile any partial ClickHouse rows before retrying; partial or disconnected runs are never marked `completed`.
