# adquant — API Specifications

## 1. Status

Authoritative baseline REST and MCP contracts (aligned with [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md)).

## 2. General Conventions

- JSON request/response bodies; no `NaN` or `Infinity` in JSON.
- UUID identifiers where specified (`campaign_id`, `run_id`, `snapshot_id`).
- Currency: **USD only**. Observed monetary amounts and `final_bid_cents` in integer cents; intermediate bids in `float64` cents (`*_cents`).
- Ratios (`acos`, `roas`, `margin_fraction`, `cvr_*`) returned as fractions/ratios, never display percentages.
- Timestamps: ISO 8601 UTC (`[start_ts, end_ts)` end-exclusive).
- Date-only MCP parameters: inclusive calendar dates converted internally to `[start_date 00:00:00Z, (end_date + 1 day) 00:00:00Z)`.
- Unknown entities return explicit errors, never zero-valued metrics.

## 3. Execution Mode and Access Scope

- **Local demo mode:** Services bind to `127.0.0.1`. Remote hosting and external auth providers are outside initial release acceptance.
- **Synchronous execution:** `POST /v1/bidding/run` and `POST /v1/dry-run` execute synchronously and allow **one active execution job at a time** (returning `409 EXECUTION_IN_PROGRESS` when another execution is active). Use the `adquant` CLI for large 30-day or 90-day replay jobs.
- **Disconnect safety:** A client disconnect or interrupted write must never mark a partial run `completed`.

## 4. Idempotency

Header on execution routes: `Idempotency-Key: <caller-generated-key>`

- Same key + same canonical request: return existing completed run result (or `409` if still active).
- Same key + different canonical request: return `409 IDEMPOTENCY_CONFLICT`.

## 5. Error Format

```json
{
  "error": {
    "code": "UNKNOWN_CAMPAIGN",
    "message": "The requested campaign does not exist.",
    "details": {
      "campaign_id": "<uuid>"
    },
    "retryable": false,
    "request_id": "<request-id>"
  }
}
```

### Status Mapping

| HTTP status | Meaning |
|---|---|
| `200` | Successful read or completed synchronous execution |
| `404` | Unknown entity, snapshot, or run |
| `409` | Concurrent execution active, ambiguous attribution, incompatible runs, unsealed snapshot, or idempotency conflict |
| `422` | Invalid request schema, non-hour-aligned timestamp, inverted/excessive (>90d) range, or nonfinite numeric input |
| `503` | Required database/migration dependency unavailable |

## 6. `POST /v1/bidding/run`

Generate and persist hourly recommendations without mutating external advertising platforms.

### Request

```json
{
  "decision_hour": "2026-06-01T12:00:00Z",
  "policy_version": "v1",
  "snapshot_id": "<uuid>",
  "campaign_ids": ["11111111-1111-1111-1111-111111111111"],
  "random_seed": 42
}
```

### Validation

- `decision_hour` must be UTC and hour-aligned (`minute=0, second=0, microsecond=0`).
- `policy_version` must exist; `snapshot_id` must be `sealed` with complete 30-day trailing history `< decision_hour`.
- `campaign_ids` must exist; zero-budget campaigns and nonpositive price/margin items produce non-actionable failure outcomes rather than valid bids.

### Response

```json
{
  "run_id": "<uuid>",
  "status": "completed",
  "execution_mode": "recommendation_only",
  "policy_version": "v1",
  "snapshot_id": "<uuid>",
  "decision_hour": "2026-06-01T12:00:00Z",
  "entities_evaluated": 2000,
  "decisions_persisted": 2000,
  "non_actionable_count": 0,
  "decision_checksum": "<checksum>",
  "primary_reason_histogram": {
    "OPTIMAL_REPRICE": 1400,
    "DELTA_CAP_UP": 400,
    "INVENTORY_THROTTLE": 200
  },
  "triggered_reason_histogram": {
    "OPTIMAL_REPRICE": 1400,
    "DELTA_CAP_UP": 450,
    "INVENTORY_THROTTLE": 200
  }
}
```

## 7. `POST /v1/dry-run`

Run synchronous observational policy replay and comparison on a frozen sealed snapshot (CLI recommended for 30-day/90-day `full` workloads).

### Request

```json
{
  "baseline_policy_version": "v1",
  "candidate_policy_version": "v2",
  "start_ts": "2026-06-01T00:00:00Z",
  "end_ts": "2026-07-01T00:00:00Z",
  "snapshot_id": "<uuid>",
  "random_seed": 42
}
```

### Validation

- `[start_ts, end_ts)` must be UTC, hour-aligned, valid (`start_ts < end_ts`), and `<= 90` days.
- `snapshot_id` must be `sealed` and cover `[start_ts - 30 days, end_ts)`.
- Both policies must exist; baseline and candidate start from identical stored `initial_bid_cents` and maintain independent recursive `previous_bid` trajectories.

### Response

```json
{
  "comparison_run_id": "<uuid>",
  "baseline_run_id": "<uuid>",
  "candidate_run_id": "<uuid>",
  "status": "completed",
  "snapshot_id": "<uuid>",
  "replay_mode": "observational_hourly",
  "entities_evaluated": 2000,
  "decision_rows_per_policy": 1440000,
  "changed_decisions": 48000,
  "baseline_reason_histogram": {
    "OPTIMAL_REPRICE": 1200000
  },
  "candidate_reason_histogram": {
    "OPTIMAL_REPRICE": 1150000
  },
  "bid_delta_summary": {
    "mean_delta_cents": -3.25,
    "min_delta_cents": -120.0,
    "max_delta_cents": 85.0
  },
  "projection_status": "unavailable",
  "projection_reason": "Observational replay has no counterfactual outcome model",
  "projected_spend_delta_cents": null,
  "projected_profit_delta_cents": null,
  "projected_acos_shift": null,
  "projected_tacos_shift": null,
  "top_divergences": [
    {
      "decision_hour": "2026-06-01T12:00:00Z",
      "campaign_id": "<uuid>",
      "sku_id": "SKU-001",
      "search_term": "example term",
      "prev_bid_cents": 100.0,
      "baseline_final_bid_cents": 100,
      "candidate_final_bid_cents": 120,
      "bid_delta_cents": 20,
      "cvr_posterior": 0.08,
      "baseline_reason_code": "OPTIMAL_REPRICE",
      "candidate_reason_code": "DELTA_CAP_UP"
    }
  ],
  "timings": {
    "compute_seconds": 0.0,
    "end_to_end_seconds": 0.0
  }
}
```

Counts and timings above are schema illustrations, not benchmark claims. Operational timings are excluded from deterministic comparisons.

## 8. `GET /v1/metrics/profitability`

### Query Parameters

- `campaign_id`: UUID, required.
- `start_ts`: UTC ISO 8601 timestamp, required (inclusive).
- `end_ts`: UTC ISO 8601 timestamp, required (exclusive, `<= 90` days).

### Response (`decimal.Decimal`-backed aggregation)

```json
{
  "campaign_id": "<uuid>",
  "start_ts": "2026-06-01T00:00:00Z",
  "end_ts": "2026-07-01T00:00:00Z",
  "currency": "USD",
  "spend_cents": 5000,
  "revenue_cents": 20000,
  "clicks": 100,
  "contribution_profit_cents": 3000,
  "acos": 0.25,
  "roas": 4.0,
  "effective_cpc_cents": 50.0,
  "insufficient_data": false,
  "no_observations": false,
  "undefined_metrics": [],
  "metric_version": "v1",
  "snapshot_id": "<uuid>"
}
```

Undefined ratios (e.g., `revenue_cents == 0` -> `acos: null`, `spend_cents == 0` -> `roas: null`, `clicks == 0` -> `effective_cpc_cents: null`) return `null` with `insufficient_data: true` and the metric names listed in `undefined_metrics`.

## 9. Health Endpoints

- `GET /health/live`: `200 {"status": "alive"}`
- `GET /health/ready`: `200 {"status": "ready"}` when PostgreSQL, ClickHouse, and schema migrations are healthy; `503` otherwise (never exposing connection strings or credentials).

## 10. MCP Tools (Read-Only, `stdio` and Streamable HTTP)

### 10.1 `get_campaign_profitability`

- **Inputs:** `campaign_id` (UUID string), `start_date` (`YYYY-MM-DD`), `end_date` (`YYYY-MM-DD`).
- **Semantics:** Both dates inclusive UTC; converted internally to `[start_date 00:00:00Z, (end_date + 1 day) 00:00:00Z)`, max 90 days.
- **Output:** Identical metric formulas and fields as `GET /v1/metrics/profitability`.

### 10.2 `explain_bid_change`

- **Required inputs:** `sku_id`, `search_term` (literal string, never trimmed/lowercased), `decision_hour` (UTC ISO 8601 hour).
- **Optional disambiguation inputs:** `campaign_id`, `run_id`.
- **Output:** Exact matching decision (`run_id`, `snapshot_id`, `policy_version`, `prev_bid_cents`, `raw_bid_cents`, `pre_round_bid_cents`, `final_bid_cents`, `expected_contribution_per_click_cents`, `aov_cents`, `aov_source`, `margin_fraction`, `prior_source`, posterior inputs, `reason_code`, ordered `triggered_reason_codes`, `bypassed_constraints`, and full `math_trace_json`).
- **Ambiguity:** If multiple decisions match without disambiguation, refuse with `AMBIGUOUS_ATTRIBUTION`.

### 10.3 `detect_spend_anomalies`

- **Inputs:** `start_date`, `end_date`, `z_score_threshold` (default `2.5`, must be finite and `> 0`).
- **Baseline Algorithm:** Per `(campaign_id, hour)` in `[start_date, end_date]`:
  - Reference window: **same UTC hour over the previous 14 days** (excluding target hour).
  - Minimum sample count: **>= 7 valid reference observations** (zero-click hours excluded from effective CPC reference set).
  - Statistics: **population standard deviation** (`ddof=0`).
  - Flag rule: **positive deviations only** (`z_score > z_score_threshold`).
  - Zero variance (`std == 0`): return explicit undefined-statistic status (`z_score: null`, `undefined_statistic: true`).
- **Attribution Context:** Join all matching audit `reason_code`s for `(campaign_id, hour)` without multiplying spend/CPC totals, explicitly labeled as **context—not proof of causation**. Missing audit records return explicit unattributed status.

### 10.4 `compare_policy_dry_run`

- **Inputs:** `baseline_run_id` (UUID), `candidate_run_id` (UUID).
- **Validation:** Both runs exist, are `completed`, are dry runs, and share compatible `snapshot_id`, interval, entity universe, and initial state (otherwise `409` / structured error).
- **Output:** Deterministic comparison report matching `POST /v1/dry-run` report fields (`projection_status: "unavailable"`, `projection_reason: "Observational replay has no counterfactual outcome model"`).
