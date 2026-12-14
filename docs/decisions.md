# adquant — Approved Implementation Decisions

Source of truth: [Below is the adquant implementation baseline.docx](file:///c:/Users/mnikhil/Desktop/ProjectL/Below%20is%20the%20adquant%20implementation%20baseline.docx) (supersedes unresolved questions in [adquant.docx](file:///c:/Users/mnikhil/Desktop/ProjectL/adquant.docx)).

All blocking contracts (`C01–C22`) for the initial local research release are resolved below.

---

## 1. Product Scope and Boundaries

| ID | Topic | Approved Decision |
|---|---|---|
| C01 | Repository baseline | Documentation-only workspace prior to Phase 1; build cleanly in the 10-phase sequence (`Phase 1` through `Phase 10`). |
| C02 | Live ad-platform updates | **Recommendation-only.** External advertising updates are not implemented; no ad-platform credentials or real customer data required. |
| C03 | Hourly scheduling | **Deferred.** Triggered via CLI and synchronous REST endpoints for the initial release. |
| C13 | Counterfactual projections | **Explicitly unavailable.** Observational replay only; return `null` deltas with `projection_status = "unavailable"` and `projection_reason = "Observational replay has no counterfactual outcome model"`. |
| C14 | TACOS | **Explicitly unavailable.** No total-revenue source exists in the initial release. |
| C18 | Authorization & deployment | Local loopback synthetic-data mode only; remote hosting and production auth are outside initial acceptance. Separate DB roles still apply locally (ingestion, analytics read-only, migrations). |
| C22 | Channel & currency scope | **Amazon Sponsored Products-style simulation**, **USD only**. No custom web dashboard. |

---

## 2. Core Data, Identity, and Precision Contracts

| ID | Topic | Approved Decision |
|---|---|---|
| C04 | Entity & decision identity | Bidding entity: `(campaign_id, search_term)` where `search_term` is a literal case-sensitive string (never lowercased, trimmed, or merged). Decision identity: `(run_id, decision_hour, campaign_id, search_term)`. |
| C05 | Conversion semantics | Bernoulli-compatible synthetic model: each click produces 0 or 1 conversion (`orders` = converted clicks), strictly enforcing `0 <= orders <= clicks`. Documented as a synthetic simplification. |
| — | Time & intervals | UTC everywhere. Timestamp intervals are `[start_ts, end_ts)`. At decision hour `H`, only observations strictly `< H` are eligible (e.g., for `12:00 UTC`, `11:00–12:00 UTC` is eligible; `12:00–13:00 UTC` is ineligible). Date-only MCP inputs are inclusive calendar dates converted internally to midnight-to-next-midnight end-exclusive UTC intervals (`<= 90` days). |
| — | Money & precision | Observed spend, price, COGS, fulfillment fee, and revenue: **integer cents**. Mathematical arrays: **`float64`**. Margin and CVR: **fractions**. Financial metric aggregation: **`decimal.Decimal`** with documented output rounding. Final recommended bid: **integer cents rounded nearest cent, half up** (`final_bid_cents`). Audit also stores `raw_bid_cents` and `pre_round_bid_cents` (`float64`). |
| — | Audit contribution field | Replace ambiguous `expected_margin` with `expected_contribution_per_click_cents = selected_cvr * aov_cents * margin_fraction`. |

---

## 3. Unit Economics and Historical Snapshots

| ID | Topic | Approved Decision |
|---|---|---|
| C06 | Margin & AOV | `unit_contribution_cents = price_cents - cogs_cents - fulfillment_fee_cents`; `margin_fraction = unit_contribution_cents / price_cents` (pre-ad contribution margin, excluding taxes/returns). **AOV:** trailing 30-day `attributed_revenue_cents / orders`; if `orders == 0`, fallback to snapshotted `price_cents`. Record `aov_source` (`trailing_observations \| sku_price_fallback`). |
| C20 | Invalid financial inputs | If `price_cents <= 0` or `margin_fraction <= 0`: produce **no actionable recommendation** and record a structured failure outcome. Never substitute an artificial positive margin. |
| C07 | Historical operational inputs | Freeze per-decision-hour effective inputs in the snapshot: SKU price, unit costs, margin, inventory, average daily sales, campaign budget, campaign status, and initial bid. Historical replay never reads mutable current PostgreSQL state. |
| C21 | Delayed conversions | Frozen at snapshot `attribution_cutoff_ts` and sealed snapshot coverage; sealed snapshots are immutable. |

---

## 4. CVR Estimation and RNG

| ID | Topic | Approved Decision |
|---|---|---|
| C15 | Cluster prior & fallback | 30-day trailing window (`< H`). Cluster identity is **`(sku_id, cluster_id)`**. `cluster_cvr = cluster_orders / cluster_clicks`. Fallback chain: 1) `(sku_id, cluster_id)` trailing CVR, 2) `sku_id` trailing CVR, 3) dataset-wide trailing CVR, 4) fixed `0.05`. Clamp `prior_cvr` to `[0.000001, 0.999999]`. Record `prior_source`. |
| — | Posterior | Default `prior_strength = 20` (`v1`). `alpha0 = prior_cvr * M`, `beta0 = (1 - prior_cvr) * M`, `alpha = alpha0 + orders`, `beta = beta0 + clicks - orders`, `posterior_mean = alpha / (alpha + beta)`. |
| — | Exploration & determinism | Default `pricing_mode = posterior_mean`. Optional `thompson_sampling` uses `numpy.random.Generator(PCG64(...))` with root seed `42` and per-hour seed derived from a stable cryptographic digest (never Python `hash()`) of `(root_seed, snapshot_id, decision_hour)`, evaluated in fixed `(campaign_id, search_term)` order within the pinned environment. |

---

## 5. Bidding Formula, Policies, and Guardrail Precedence

| ID | Topic | Approved Decision |
|---|---|---|
| — | Raw bid rule | `raw_bid_cents = selected_cvr * aov_cents * margin_fraction * target_profit_factor` (a margin-aware value-based bid rule, not an auction equilibrium optimum). |
| — | Seeded policy defaults | **`v1`:** `pricing_mode=posterior_mean`, `prior_strength=20`, `target_profit_factor=0.80`, `min_bid_cents=10`, `max_bid_cents=500`, `inventory_soft_days=14`, `inventory_emergency_days=3`, `budget_pacing_multiplier=1.25`, `budget_dampener=0.85`, `max_increase_fraction=0.20`, `max_decrease_fraction=0.20`. **`v2`:** identical except `prior_strength=40`, `target_profit_factor=0.70`. |
| — | Inventory guardrail | `days_of_cover = inventory_units / max(avg_daily_sales, 0.1)`. `cover >= 14`: no change; `3 <= cover < 14`: `bid = bid * cover / 14`; `cover < 3`: force emergency minimum (`min_bid_cents`). |
| C11 | Budget pacing rule | `expected_fraction = utc_hour / 24.0`. Spend accumulates over `[midnight_utc, H)`. Require `expected_fraction > 0.0` (`utc_hour == 0` midnight grace so minor boundary spend cannot spuriously trigger at hour 0) and `spend_today_cents / daily_budget_cents > 1.25 * expected_fraction`: set `bid = min(bid, ref_bid) * 0.85`. Zero-budget campaigns are ineligible. |
| C12 | Guardrail pipeline & precedence | Order: `Raw bid -> Inventory -> Budget -> Delta limits (0.80..1.20 * prev) -> Absolute bounds [10, 500] -> Half-up integer cent rounding`. **Exceptions:** 1) Emergency inventory (`cover < 3`) forces `min_bid_cents` and **bypasses the lower delta limit**. 2) Triggered budget breaker **cannot have its dampening reversed by the lower delta limit**. 3) Absolute bounds always apply. Record bypassed constraints in the trace. |
| — | Reason codes | Primary reason priority (highest wins): `INVENTORY_THROTTLE` (emergency `< 3` days) -> `BUDGET_CIRCUIT_BREAKER` -> `FLOOR_CLAMP` / `CEILING_CLAMP` -> `DELTA_CAP_UP` / `DELTA_CAP_DOWN` -> `INVENTORY_THROTTLE` (normal `3 <= cover < 14`) -> `OPTIMAL_REPRICE`. Also return every triggered reason in execution order. |

---

## 6. Replay, Synthetic Dataset, Analytics, and Execution

| ID | Topic | Approved Decision |
|---|---|---|
| C08 | Replay & dataset profiles | Three profiles, each with **+30 warm-up days**, fixed evaluation start **`2026-06-01T00:00:00Z`**, default seed **`42`**:<br>- `tiny`: 3 SKUs, 6 campaigns, 60 entities, 7 eval days<br>- `demo`: 10 SKUs, 40 campaigns, 2,000 entities, 30 eval days<br>- `full`: 50 SKUs, 200 campaigns, 50,000 entities, 90 eval days<br>Separate benchmarks published for 1-hour 50k repricing, 30-day replay, and 90-day replay. |
| C09 | Initial previous bid | Deterministic initial bid per entity in `[30, 150]` cents stored in the frozen dataset. Never inferred from CPC. |
| C10 | Recursive replay | Baseline and candidate start from identical initial bids and maintain independent `previous_bid` trajectories (`prev_bid = final_bid_cents` of hour `H-1`). |
| — | Sparse telemetry | Omit completely inactive hourly telemetry rows; store the complete entity universe separately so zero-activity entities still receive decisions. Missing observations inside sealed coverage mean zero activity; missing coverage is an error. |
| — | Thin data & shocks | Exactly **70%** of entities are thin-data (`< 10` clicks in every 30-day trailing window via bounded lifetime click allocation). For `full`, 5 distinct SKUs receive recorded inventory shocks; CPC shocks use a recorded schedule; seasonality is verified statistically. |
| C16 | Attribution disambiguation | `explain_bid_change` keeps `(sku_id, search_term, decision_hour)` and adds optional `(campaign_id, run_id)`. Refuses ambiguous matches with `AMBIGUOUS_ATTRIBUTION`. |
| C17 | Anomaly baseline | Per `(campaign_id, hour)`: compare `spend` and `effective_cpc` against the **same UTC hour over the previous 14 days** (excluding target hour), requiring **>= 7 valid reference observations** (zero-click hours excluded from CPC reference). Use **population std dev**, threshold **`2.5`**, flag **positive deviations only**. Zero variance returns explicit undefined-statistic result. Return all matching audit reason codes as context (not causation). |
| C19 | Execution & DB access | REST execution endpoints (`POST /v1/bidding/run`, `POST /v1/dry-run`) are **synchronous**, allow **one active execution job at a time** (`409` conflict otherwise), persist run state before execution, and never mark disconnected/partial runs complete. CLI is recommended for large replays. ClickHouse uses `{param:Type}` parameterized templates and separate credentials for ingestion, analytics reads, and migrations. FastMCP exposes 7 read-only tools over `stdio` and Streamable HTTP (`transport="http"`). |
