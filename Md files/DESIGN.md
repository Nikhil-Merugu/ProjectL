# adquant — UI/UX and Interaction Guidelines

## 1. Scope

The initial release has no custom web frontend.

Its user interfaces are:

- CLI commands (`adquant`).
- Synchronous REST responses and OpenAPI documentation.
- Read-only MCP tools (`stdio` and Streamable HTTP).
- Structured reports and logs.

A browser dashboard is deferred and outside initial acceptance.

## 2. Design Principles

### 2.1 Auditability Before Convenience

Every financial result must identify:

- Entity (`campaign_id`, or `(campaign_id, search_term)`).
- Reporting interval (`[start_ts, end_ts)` UTC).
- Units (`USD`, cents, fractions/ratios).
- Data availability (`insufficient_data`, `no_observations`, `undefined_metrics`).
- Metric version and `snapshot_id`.

Every bid explanation must identify the exact `(run_id, decision_hour, campaign_id, search_term)` decision being explained.

### 2.2 No Misleading Defaults

Never display or substitute:

- Null ratios as zero.
- Unknown entities as zero-spend campaigns.
- Unavailable projections as estimated results (`0` or invented elasticity).
- Ambiguous decisions as a single selected row (`LIMIT 1`).
- Current PostgreSQL SKU/campaign state as historical state.
- CPC as initial `previous_bid`.

### 2.3 Separate Facts from Estimates

Reports must distinguish:

1. **Observed historical metrics** (e.g., spend, revenue, clicks, historical contribution profit).
2. **Deterministic policy decisions** (e.g., `raw_bid_cents`, `pre_round_bid_cents`, `final_bid_cents`, guardrail traces).
3. **Model-dependent projections** (`projection_status: "unavailable"`, `projection_reason: "Observational replay has no counterfactual outcome model"`).

### 2.4 Progressive Detail

For a bid explanation:

1. Previous (`prev_bid_cents`), pre-round (`pre_round_bid_cents`), and final (`final_bid_cents`) bid, plus delta.
2. Primary reason (`reason_code`).
3. Ordered `triggered_reason_codes` and `bypassed_constraints`.
4. CVR posterior (`prior_source`, `cluster_cvr`, `posterior_alpha`, `posterior_beta`), AOV (`aov_source`), margin (`margin_fraction`), and `expected_contribution_per_click_cents`.
5. Full `math_trace_json` and policy/snapshot/run identity.

## 3. CLI Guidelines

### 3.1 General Behavior

Commands must:

- Print resolved policy versions (`v1`, `v2`, etc.), snapshot ID, profile, and UTC `[start_ts, end_ts)` interval.
- State explicitly whether the run is `observational_hourly` dry-run or `recommendation_only`.
- Return nonzero exit codes on failure.
- Support clean JSON stdout output (routing human progress/diagnostics to `stderr`).

### 3.2 Dry-Run Summary

Recommended human-readable output:

```text
adquant policy comparison

Mode: observational hourly replay
Snapshot: <snapshot-id> (profile: demo)
Interval: 2026-06-01T00:00:00Z to 2026-07-01T00:00:00Z (end exclusive)
Baseline: v1 | Candidate: v2

Entities evaluated: 2,000
Decision rows per policy: 1,440,000
Changed decisions: <count>

Projected profitability: unavailable
Reason: Observational replay has no counterfactual outcome model

Top divergences:
hour | campaign_id | sku_id | search_term | prev | baseline | candidate | delta | reason

Compute time: <duration>
End-to-end time: <duration>
```

Operational timing values are excluded from deterministic comparison.

### 3.3 Errors

Errors must include a stable code, plain-language explanation, corrective action, and `request_id`/`run_id`:

```text
Error: AMBIGUOUS_ATTRIBUTION
Multiple decisions match this SKU, search term, and decision hour.
Provide campaign_id or run_id to select the intended decision.
```

## 4. REST Presentation Guidelines

### 4.1 Field Naming and Precision

- `*_cents` for money (integer cents for observed money and `final_bid_cents`; `float64` cents for `raw_bid_cents` and `pre_round_bid_cents`).
- `*_fraction` for fractions (`margin_fraction`, `max_increase_fraction`).
- `*_ts` or `*_hour` for ISO 8601 UTC timestamps.
- `*_id` for identifiers.
- Literal string preservation for `search_term` (no silent trimming or lowercasing).

### 4.2 Null Handling

```json
{
  "acos": null,
  "insufficient_data": true,
  "undefined_metrics": ["acos"]
}
```

### 4.3 Error Envelope

Use the shared JSON error envelope in [API_DOCUMENTATION.md](file:///c:/Users/mnikhil/Desktop/ProjectL/Md%20files/API_DOCUMENTATION.md). Never expose stack traces, credentials, raw driver errors, or internal SQL text.

## 5. MCP Tool Guidelines

- Expose only the 4 approved read-only tools.
- Document date-only inclusive semantics vs `[start_ts, end_ts)` internally, USD currency, ambiguity refusal, and zero-denominator/zero-variance null behavior in tool docstrings/schemas.
- Label audit `reason_code`s attached to `detect_spend_anomalies` explicitly as **context—not proof of causation**.
- Treat `search_term` text strictly as literal untrusted data.

## 6. Financial Display Rules

- **Currency:** USD only (`*_cents`).
- **Ratios:** API returns unscaled ratios (`acos: 0.25`, `roas: 4.0`); human summaries may format percentages without altering stored numeric values.
- **Precision:** Financial aggregations use `decimal.Decimal`; final recommended bids round half-up to integer cents after storing `pre_round_bid_cents`.

## 7. Empty and Failure States

| State | Presentation |
|---|---|
| Known entity, no telemetry in sealed range | Explicit `no_observations: true`, zero spend/clicks/revenue, null ratios |
| Unknown entity | `404` / explicit not-found error |
| Zero revenue / spend / clicks | `null` ACOS / ROAS / Effective CPC with `insufficient_data: true` |
| Multiple matching decisions | `409 AMBIGUOUS_ATTRIBUTION` requiring `campaign_id` or `run_id` |
| Concurrent execution job | `409 EXECUTION_IN_PROGRESS` |
| Zero-variance anomaly baseline | Explicit `undefined_statistic: true`, `z_score: null` |
| Insufficient anomaly baseline (`< 7` refs) | Explicit `insufficient_baseline: true`, `z_score: null` |
| Projection unavailable | `null` deltas + `"Observational replay has no counterfactual outcome model"` |
| Database unavailable | Retryable `503` dependency error |

## 8. Design Acceptance

The interaction design is acceptable when units are explicit, undefined values cannot be mistaken for zero, observed metrics and observational replay limits are clear, ambiguity is refused, and every explanation traces directly to stored audit records.
