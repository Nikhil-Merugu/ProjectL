# adquant — Product Requirements Document

## 1. Document Status

Status: Authoritative implementation baseline (synchronized with [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md) and [Below is the adquant implementation baseline.docx](file:///c:/Users/mnikhil/Desktop/ProjectL/Below%20is%20the%20adquant%20implementation%20baseline.docx)).

No repository implementation, deployment, or benchmark result is claimed until verified by tests.

Terminology:

- **Required:** Approved functionality for the initial local research release.
- **Explicitly Unavailable:** Capabilities outside initial scope (`projected profitability`, `TACOS`, live external platform updates) that must return explicit unavailability status or stay unimplemented.
- **Deferred:** Future operational features (`automatic scheduling`, `remote hosting`, `custom dashboard`).

## 2. Product Summary

adquant is a local, deterministic advertising research and bid-recommendation system.

It demonstrates:

1. Margin-aware hourly bid recommendations.
2. Deterministic safety guardrails.
3. Reproducible historical policy replay.
4. Complete decision auditing.
5. Accurate financial analytics via `decimal.Decimal`.
6. Read-only REST and MCP analytics integration.

Describe the system as a research and recommendation engine—not an integrated Amazon bidding platform.

## 3. Business Problem

Advertising optimization systems frequently have two weaknesses:

- Bid changes cannot be reproduced or explained accurately.
- Analytics assistants generate unsupported formulas, queries, or financial conclusions.

adquant addresses these problems by using fixed mathematical policies, frozen historical inputs, explicit guardrail traces, and typed analytics tools.

## 4. Target Users

### 4.1 Advertising Analyst

Needs to:

- Review campaign spend and profitability.
- Understand why a bid changed from stored audit records.
- Identify unusual spend or CPC behavior.
- Access consistent metrics through REST or an MCP client.

### 4.2 Quantitative Researcher

Needs to:

- Register immutable policy versions (including default `v1` and `v2`).
- Compare baseline and candidate policies on frozen historical snapshots.
- Reproduce historical decisions deterministically.
- Inspect bid divergence and guardrail behavior.

### 4.3 Engineering Operator

Needs to:

- Start the local Docker Compose environment reliably.
- Seed deterministic synthetic data profiles (`tiny`, `demo`, `full`).
- Inspect run status and failures.
- Validate database connectivity and service readiness.
- Reproduce workload benchmarks.

## 5. Product Goals

1. Produce a recommendation for each eligible `(campaign_id, search_term)` entity at an explicit UTC decision hour.
2. Estimate CVR using `(sku_id, cluster_id)` Beta-Binomial shrinkage with a deterministic fallback chain.
3. Apply deterministic safety guardrails with approved precedence and half-up integer cent rounding.
4. Persist complete mathematical inputs and ordered guardrail traces for every decision.
5. Compare baseline and candidate policies via observational replay on identical frozen inputs.
6. Expose fixed financial formulas through typed REST and read-only MCP interfaces.
7. Refuse invalid, ambiguous, or unsupported requests explicitly.
8. Provide a reproducible local development environment.

## 6. Initial Release Boundaries and Non-Goals

| Capability | Decision |
|---|---|
| External advertising updates | Not implemented |
| Advertising platform credentials | Not required |
| Real customer data | Not required |
| Dataset | Deterministic synthetic data |
| Channel | Amazon Sponsored Products-style simulation |
| Currency | USD only |
| Custom dashboard | Not required |
| Interfaces | CLI, REST, MCP (stdio + Streamable HTTP) |
| Remote hosting | Not part of initial acceptance |
| Projected profitability | Explicitly unavailable |
| TACOS | Explicitly unavailable |
| Automatic scheduling | Deferred |

Additionally, the initial release excludes:

- Arbitrary SQL execution.
- LLM-generated financial formulas.
- Multi-currency conversion.
- A causal counterfactual model of advertising auction outcomes.

## 7. Core Functional Requirements

### FR-01: Deterministic Synthetic Dataset

The generator must support three profiles, each with **+30 warm-up days**, fixed evaluation start **`2026-06-01T00:00:00Z`**, and default root seed **`42`**:

| Profile | Purpose | SKUs | Campaigns | Entities | Evaluation Days |
|---|---|---|---|---|---|
| `tiny` | Fast tests and development | 3 | 6 | 60 | 7 |
| `demo` | Live presentation | 10 | 40 | 2,000 | 30 |
| `full` | Scale validation | 50 | 200 | 50,000 | 90 |

Requirements:

- Bidding entity identity is `(campaign_id, search_term)` with literal case-sensitive `search_term` strings.
- Store hourly telemetry **sparsely** (omit completely inactive rows) and store the complete entity universe separately so zero-activity entities still receive decisions.
- Missing observations inside sealed dataset coverage represent zero activity; missing coverage is an error.
- Designate **exactly 70%** of entities as thin-data entities with `< 10` clicks in every 30-day trailing window (enforced via bounded lifetime click allocation and verified independently).
- Generate deterministic initial bids in `[30, 150]` cents stored in the frozen dataset.
- Record intraday CVR and CPC seasonality (verified statistically), **5 distinct SKU inventory shocks** (for `full`, with recorded timestamps and values), and CPC shocks with a recorded schedule.
- Repeated generation with the same profile, seed, and interval must produce identical canonical data and sealed snapshot checksums.

### FR-02: CVR Estimation

Using observations strictly before decision hour `H` over the **previous 30 days**:

- Cluster identity is `(sku_id, cluster_id)`.
- Compute `cluster_cvr = cluster_orders / cluster_clicks` with deterministic fallback sequence:
  1. `(sku_id, cluster_id)` trailing CVR.
  2. `sku_id`-wide trailing CVR.
  3. Dataset-wide trailing CVR.
  4. Fixed fallback CVR of `0.05`.
- Clamp `prior_cvr` to `[0.000001, 0.999999]` and record which fallback (`prior_source`) was used.
- Default prior strength `M = 20` (`v1`); compute `alpha0 = prior_cvr * M`, `beta0 = (1 - prior_cvr) * M`, `alpha = alpha0 + orders`, `beta = beta0 + clicks - orders`, `posterior_mean = alpha / (alpha + beta)`.
- Enforce Bernoulli-compatible conversion semantics (`0 <= orders <= clicks`, where `orders` = converted clicks).
- Default `pricing_mode` is `posterior_mean`. Optional `thompson_sampling` uses `numpy.random.Generator(PCG64(...))` seeded from a stable digest of `(root_seed, snapshot_id, decision_hour)` (never Python's `hash()`) evaluated in fixed `(campaign_id, search_term)` order.

### FR-03: Unit Economics and Raw Bid Calculation

- Margin formula (pre-ad contribution margin, excluding taxes/returns):
  - `unit_contribution_cents = price_cents - cogs_cents - fulfillment_fee_cents`
  - `margin_fraction = unit_contribution_cents / price_cents`
- If `price_cents <= 0` or `margin_fraction <= 0`, produce **no actionable recommendation** and record a structured failure outcome. Never substitute an artificial positive margin.
- AOV uses the trailing 30 days: `aov_cents = attributed_revenue_cents / orders`, falling back to snapshotted SKU `price_cents` when `orders == 0`. Record `aov_source` (`trailing_observations | sku_price_fallback`).
- Value-based raw bid rule (not a claimed auction optimum):
  - `raw_bid_cents = selected_cvr * aov_cents * margin_fraction * target_profit_factor`
- Seeded default policies:
  - `v1`: `pricing_mode=posterior_mean`, `prior_strength=20`, `target_profit_factor=0.80`, `min_bid_cents=10`, `max_bid_cents=500`, `inventory_soft_days=14`, `inventory_emergency_days=3`, `budget_pacing_multiplier=1.25`, `budget_dampener=0.85`, `max_increase_fraction=0.20`, `max_decrease_fraction=0.20`.
  - `v2`: `prior_strength=40`, `target_profit_factor=0.70`, all other defaults identical to `v1`.

### FR-04: Guardrails and Precedence

Pipeline execution order:

`Raw bid -> Inventory adjustment -> Budget adjustment -> Delta limits -> Absolute bounds -> Half-up integer cent rounding`

Rules:

- **Inventory:** `days_of_cover = inventory_units / max(avg_daily_sales, 0.1)`. `cover >= 14`: no change; `3 <= cover < 14`: `bid = bid * cover / 14`; `cover < 3`: force emergency minimum (`min_bid_cents`).
- **Budget pacing:** `expected_fraction = utc_hour / 24.0`, using spend in `[midnight_utc, H)` (`0` at `00:00 UTC`). Trigger when `spend_today_cents / daily_budget_cents > 1.25 * expected_fraction`, setting `bid = min(bid, previous_bid) * 0.85`. Zero-budget campaigns are ineligible.
- **Delta limits:** Normal permissible range `[previous_bid * 0.80, previous_bid * 1.20]`.
- **Absolute bounds:** Clamp to `[min_bid_cents, max_bid_cents]` (`[10, 500]`).
- **Safety precedence exceptions:**
  1. Emergency inventory (`cover < 3`) forces `min_bid_cents` and **bypasses the lower delta limit**.
  2. A triggered budget breaker **cannot have its dampening reversed by the lower delta limit**.
  3. Absolute bounds always apply.
  4. Record bypassed constraints in the trace.
- **Primary reason priority:** `INVENTORY_THROTTLE` (emergency `< 3` days) -> `BUDGET_CIRCUIT_BREAKER` -> `FLOOR_CLAMP` / `CEILING_CLAMP` -> `DELTA_CAP_UP` / `DELTA_CAP_DOWN` -> `INVENTORY_THROTTLE` (normal `3 <= cover < 14`) -> `OPTIMAL_REPRICE`. Also record every triggered reason in execution order.

### FR-05: Decision Audit

Each decision is uniquely identified by `(run_id, decision_hour, campaign_id, search_term)` and must store:

- Campaign, SKU, cluster, and search-term identity, plus decision hour, policy version, and snapshot ID.
- `prev_bid_cents`, `raw_bid_cents`, `pre_round_bid_cents` (`float64`), and `final_bid_cents` (integer cents, rounded half up).
- CVR inputs and posterior values (`clicks_window`, `successes_window`, `cluster_cvr`, `prior_source`, `prior_strength`, `posterior_alpha`, `posterior_beta`, `cvr_posterior`).
- Economic inputs (`aov_cents`, `aov_source`, `margin_fraction`, `target_profit_factor`, `expected_contribution_per_click_cents = selected_cvr * aov_cents * margin_fraction`).
- Guardrail inputs (`inventory_units`, `avg_daily_sales`, `days_of_cover`, `spend_today_cents`, `daily_budget_cents`, `expected_pacing_fraction`, `min_bid_cents`, `max_bid_cents`).
- `reason_code` (primary), `triggered_reason_codes` (ordered), `guardrail_notes`, and structured `math_trace_json` (including bypassed constraints).

### FR-06: Dry-Run Observational Replay and Comparison

- Evaluate baseline and candidate policies on identical frozen historical observations (`hourly_decision_inputs` + sparse `hourly_search_metrics` + entity universe).
- Both policies begin from identical stored initial bids (`[30, 150]` cents) and maintain independent recursive `previous_bid` state (`final_bid_cents` of `H-1`).
- Persist both policy runs (`is_dry_run=1`) and keep production/mutable state unchanged.
- Return entity count, decision count, changed-decision count, baseline/candidate guardrail histograms, bid-delta summary, top 20 divergences, snapshot/policy references, and separate timing metadata.
- Because historical clicks and conversions do not respond to counterfactual bids, return:
  - `projected_spend_delta_cents: null`
  - `projected_profit_delta_cents: null` (and `projected_contribution_profit_delta_cents: null` / `projected_acos_shift: null` / `projected_tacos_shift: null`)
  - `projection_status: "unavailable"`
  - `projection_reason: "Observational replay has no counterfactual outcome model"`

### FR-07: Financial Analytics

Use `decimal.Decimal` arithmetic for financial aggregation with documented output rounding:

- `ACOS = total_spend / total_attributed_revenue` (`null` if revenue is `0`).
- `ROAS = total_attributed_revenue / total_spend` (`null` if spend is `0`).
- `Effective CPC = total_spend / total_clicks` (`null` if clicks is `0`).
- `Contribution profit = sum(revenue * historical_approved_margin) - total_spend`.
- Anomaly detection per `(campaign_id, hour)`: compare `spend` and `effective_cpc` against the **same UTC hour over the previous 14 days** (excluding target hour), requiring **>= 7 valid reference observations** (zero-click hours excluded from CPC references), using **population standard deviation**, default threshold `2.5`, flagging **positive deviations only**, returning explicit undefined-statistic output on zero variance, and attaching all matching audit `reason_code`s clearly labeled as context (not causation).

### FR-08: MCP Tools

The FastMCP server exposes exactly four read-only business tools over `stdio` and Streamable HTTP (`transport="http"`):

1. `get_campaign_profitability(campaign_id, start_date, end_date)`
2. `explain_bid_change(sku_id, search_term, decision_hour, campaign_id=None, run_id=None)`
3. `detect_spend_anomalies(start_date, end_date, z_score_threshold=2.5)`
4. `compare_policy_dry_run(baseline_run_id, candidate_run_id)`

### FR-09: REST API

Synchronous execution and read endpoints:

- `POST /v1/bidding/run` (single active execution job lock; `409` on concurrent execution)
- `POST /v1/dry-run` (single active execution job lock; `409` on concurrent execution; CLI recommended for large replays)
- `GET /v1/metrics/profitability`
- `GET /health/live`
- `GET /health/ready`

### FR-10: Validation and Refusal

Reject explicitly:

- Unknown or malformed entity/run UUIDs (`404` / `422`).
- Inverted date ranges or intervals exceeding 90 days.
- Nonfinite numeric inputs (`NaN`, `Infinity`) or nonpositive anomaly thresholds.
- Ambiguous attribution requests (`AMBIGUOUS_ATTRIBUTION`, `409`).
- Incomplete, unsealed, or incompatible run/snapshot comparisons (`409`).
- Missing snapshot coverage (never silently treated as zero activity).

## 8. Nonfunctional Requirements

### 8.1 Determinism

Identical reproducibility envelopes (policy config, code/image identity, sealed telemetry & operational snapshot, root seed `42` + `PCG64`, pinned Python/NumPy/SciPy versions, `(campaign_id, search_term)` ordering, `float64` dtypes, and initial bids) must produce zero canonical decision differences. `run_id`, request IDs, ingestion timestamps, and wall timings are excluded from canonical comparisons.

### 8.2 Security

- No arbitrary SQL tool; fixed `{param:Type}` ClickHouse templates and parameterized `psycopg` queries.
- Separate ClickHouse credentials for **ingestion**, **analytics reads (read-only)**, and **administrative migrations**.
- Loopback-bound local demo services (`127.0.0.1`) with no committed secrets.

### 8.3 Performance

Publish separate reproducible measurements in `BENCHMARKS.md` for:

- `50,000`-entity single-hour repricing.
- `30`-day hourly replay (`36,000,000` decisions/policy).
- `90`-day hourly replay (`108,000,000` decisions/policy).

### 8.4 Reliability

- Persist run state (`pending`/`running`/`completed`/`failed`) before execution.
- Client disconnect or partial audit insert must never mark a run `completed`.
- Duplicate `Idempotency-Key` handling and uncertain-insert reconciliation before retry.

## 9. Metrics and Units

- Observed money: integer cents (USD only).
- Final bid: integer cents (nearest cent, half up).
- Intermediate bids & math arrays: `float64` cents.
- Financial aggregation: `decimal.Decimal`.
- CVR and margin: fractions.
- ACOS and ROAS: ratios (not percentage-scaled numbers).
- Time: UTC (`[start_ts, end_ts)` for timestamp APIs; inclusive calendar dates converted to end-exclusive UTC for MCP).

## 10. Explicitly Unavailable Capabilities

- **Projected Profitability:** Blocked/unavailable (`"Observational replay has no counterfactual outcome model"`).
- **TACOS:** Blocked/unavailable (no total-revenue source).
- **Live Advertising Execution:** Not implemented (recommendation-only).

## 11. Release Success Criteria

A release is successful when the 10-phase build order (`Phase 1`–`Phase 10`) is complete and the demonstration proves:

1. Services start cleanly via Docker Compose and migrations pass before readiness.
2. Seed creates `v1`/`v2` and deterministic snapshot profiles.
3. `v1` vs `v2` dry-run comparison identifies large divergences and exact guardrail traces.
4. Repeated dry-run execution proves canonical equality.
5. MCP profitability and refused ambiguous attribution requests work over `stdio` and Streamable HTTP.
6. All quality gates (`ruff`, `mypy --strict`, `pytest` including 34+ adversarial cases) and reproducible benchmarks pass, with observational replay limitations documented.
