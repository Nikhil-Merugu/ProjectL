# adquant — Database Structure

## 1. Status and Scope

Authoritative logical schema (aligned with [docs/decisions.md](file:///c:/Users/mnikhil/Desktop/ProjectL/docs/decisions.md)).

Executed via ordered SQL migrations in `migrations/postgres/` and `migrations/clickhouse/`. Once a migration is deployed, add a new migration rather than editing deployed history.

## 2. General Conventions

- **Identifiers:** UUID where specified.
- **Time:** UTC everywhere (`timestamptz` in PostgreSQL; `DateTime('UTC')` in ClickHouse).
- **Money (USD only):** integer cents for observed spend, price, COGS, fulfillment fee, revenue, and final rounded bids (`final_bid_cents`, nearest cent half up).
- **Computed intermediate bids & math:** `float64` cents (`raw_bid_cents`, `pre_round_bid_cents`).
- **Ratios:** fractions (`0.0..1.0` for CVR/margin; unscaled ratios for ACOS/ROAS).
- **Entity identity:** `(campaign_id, search_term)` with literal case-sensitive `search_term` strings.
- **Decision identity:** `(run_id, decision_hour, campaign_id, search_term)`.
- **Audit records:** append-only; ClickHouse MergeTree sorting keys do not replace explicit ingestion uniqueness controls.

## 3. PostgreSQL Tables

### 3.1 `skus`

| Column | Type | Rules |
|---|---|---|
| `sku_id` | `text` | Primary key |
| `price_cents` | `bigint` | `CHECK (price_cents > 0)` |
| `cogs_cents` | `bigint` | `CHECK (cogs_cents >= 0)` |
| `fulfillment_fee_cents` | `bigint` | `CHECK (fulfillment_fee_cents >= 0)` |
| `margin_pct` | `numeric` | Stored generated column: `(price_cents - cogs_cents - fulfillment_fee_cents)::numeric / price_cents` |
| `inventory_units` | `bigint` | `CHECK (inventory_units >= 0)` |
| `avg_daily_sales` | `numeric` | `CHECK (avg_daily_sales >= 0)` |
| `updated_at` | `timestamptz` | `NOT NULL` |

Note: `margin_pct` represents current pre-ad contribution margin (excluding taxes/returns). Historical replay and historical contribution profit never read current `skus` rows; they use frozen historical inputs.

### 3.2 `campaigns`

| Column | Type | Rules |
|---|---|---|
| `campaign_id` | `uuid` | Primary key |
| `sku_id` | `text` | Foreign key to `skus(sku_id)` |
| `channel` | `text` | Approved channel (`amazon_sponsored_products`) |
| `daily_budget_cents` | `bigint` | `CHECK (daily_budget_cents >= 0)` (zero-budget campaigns are ineligible for bidding) |
| `status` | `text` | Approved status (`active`, `paused`, `archived`) |

### 3.3 `policies`

| Column | Type | Rules |
|---|---|---|
| `policy_id` | `uuid` | Primary key |
| `name` | `text` | `NOT NULL` |
| `version` | `text` | `UNIQUE NOT NULL` (immutable public version, e.g., `v1`, `v2`) |
| `config_json` | `jsonb` | Validated against strict Pydantic policy schema |
| `config_digest` | `text` | SHA-256 canonical digest of `config_json` |
| `is_active` | `boolean` | Operational flag |

Changing mathematical configuration requires a new `version`.

### 3.4 `snapshots`

| Column | Type | Purpose |
|---|---|---|
| `snapshot_id` | `uuid` | Primary key |
| `profile` | `text` | `tiny` \| `demo` \| `full` |
| `seed` | `bigint` | Root seed (default `42`) |
| `status` | `text` | `loading` \| `sealed` \| `failed` |
| `warmup_start_ts` | `timestamptz` | Inclusive warm-up start (30 days prior to `eval_start_ts`) |
| `eval_start_ts` | `timestamptz` | Inclusive evaluation start (`2026-06-01T00:00:00Z`) |
| `eval_end_ts` | `timestamptz` | Exclusive evaluation end |
| `attribution_cutoff_ts` | `timestamptz` | Frozen attribution cutoff |
| `manifest_json` | `jsonb` | Profile counts, shock schedule, seasonality stats, dataset references |
| `checksum` | `text` | Integrity checksum (set upon sealing) |
| `created_at` | `timestamptz` | Operational metadata |
| `sealed_at` | `timestamptz` | Completion metadata |

Once `status = 'sealed'`, snapshot inputs must not be modified or appended under the same `snapshot_id`.

### 3.5 `runs`

| Column | Type | Purpose |
|---|---|---|
| `run_id` | `uuid` | Primary key |
| `parent_run_id` | `uuid`, nullable | Comparison parent run |
| `run_type` | `text` | `bidding` \| `dry_run_policy` \| `dry_run_comparison` |
| `status` | `text` | `pending` \| `running` \| `completed` \| `failed` |
| `policy_id` | `uuid`, nullable | Referenced immutable policy |
| `snapshot_id` | `uuid` | Foreign key to `snapshots(snapshot_id)` |
| `start_ts` | `timestamptz` | Inclusive start |
| `end_ts` | `timestamptz` | Exclusive end |
| `random_seed` | `bigint` | Root seed |
| `reproducibility_manifest` | `jsonb` | Python/NumPy/SciPy versions, image/code digest, `PCG64`, dtype contract |
| `idempotency_key` | `text`, nullable | Request deduplication key |
| `request_digest` | `text` | Canonical request identity |
| `expected_decision_rows` | `bigint`, nullable | Expected audit row count |
| `persisted_decision_rows` | `bigint` | Verified ClickHouse row count |
| `decision_checksum` | `text`, nullable | Canonical decision checksum |
| `error_code` | `text`, nullable | Structured failure code |
| `created_at` | `timestamptz` | Operational metadata |
| `started_at` | `timestamptz`, nullable | Operational metadata |
| `completed_at` | `timestamptz`, nullable | Operational metadata |

## 4. ClickHouse Tables

All queries use fixed SQL templates with typed parameters (`{param:Type}`). Separate DB users enforce least privilege: **migration admin**, **ingestion writer**, and **analytics read-only**.

### 4.1 `snapshot_entities` (Entity Universe)

Stores the complete bidding entity universe per sealed snapshot so zero-activity entities always receive decisions under sparse telemetry storage.

| Column | Type |
|---|---|
| `snapshot_id` | `UUID` |
| `campaign_id` | `UUID` |
| `sku_id` | `String` |
| `cluster_id` | `LowCardinality(String)` |
| `search_term` | `String` |
| `is_thin_data` | `UInt8` |
| `initial_bid_cents` | `Float64` |

- **Engine:** `MergeTree`
- **Order:** `(snapshot_id, campaign_id, search_term)`
- `initial_bid_cents` is deterministically generated in `[30, 150]`.

### 4.2 `hourly_search_metrics` (Sparse Telemetry)

Stores non-empty hourly activity only (completely inactive hours are omitted). Inside sealed snapshot coverage, absent `(campaign_id, search_term, event_hour)` rows mean zero clicks/orders/spend/revenue.

| Column | Type |
|---|---|
| `snapshot_id` | `UUID` |
| `event_hour` | `DateTime('UTC')` |
| `campaign_id` | `UUID` |
| `sku_id` | `String` |
| `cluster_id` | `LowCardinality(String)` |
| `search_term` | `String` |
| `impressions` | `UInt32` |
| `clicks` | `UInt32` |
| `orders` | `UInt32` |
| `spend_cents` | `UInt64` |
| `revenue_cents` | `UInt64` |
| `cpc_cents` | `Float64` |

- **Engine:** `MergeTree`
- **Partition:** `toYYYYMM(event_hour)`
- **Order:** `(snapshot_id, campaign_id, search_term, event_hour)`
- **Constraints:** `0 <= orders <= clicks` (Bernoulli converted clicks); Effective CPC uses aggregate `spend_cents / clicks`, never average of `cpc_cents`.

### 4.3 `hourly_decision_inputs` (Frozen Historical Operational State)

Historical effective operational inputs per `(snapshot_id, campaign_id, search_term, decision_hour)` (or normalized `(snapshot_id, sku_id/campaign_id, effective_hour)` joined deterministically without duplicating entities).

| Column | Type |
|---|---|
| `snapshot_id` | `UUID` |
| `decision_hour` | `DateTime('UTC')` |
| `campaign_id` | `UUID` |
| `sku_id` | `String` |
| `search_term` | `String` |
| `price_cents` | `Int64` |
| `cogs_cents` | `Int64` |
| `fulfillment_fee_cents` | `Int64` |
| `margin_fraction` | `Float64` |
| `inventory_units` | `UInt64` |
| `avg_daily_sales` | `Float64` |
| `daily_budget_cents` | `UInt64` |
| `campaign_status` | `LowCardinality(String)` |
| `initial_bid_cents` | `Float64` |

- **Engine:** `MergeTree`
- **Partition:** `toYYYYMM(decision_hour)`
- **Order:** `(snapshot_id, campaign_id, search_term, decision_hour)`

### 4.4 `snapshot_shocks` (Recorded Inventory & CPC Shock Schedule)

Persists deterministic shock metadata for independent verification and test assertions.

| Column | Type |
|---|---|
| `snapshot_id` | `UUID` |
| `shock_type` | `LowCardinality(String)` |
| `target_id` | `String` |
| `shock_hour` | `DateTime('UTC')` |
| `before_value` | `Float64` |
| `after_value` | `Float64` |
| `notes` | `String` |

- **Engine:** `MergeTree`
- **Order:** `(snapshot_id, shock_type, shock_hour, target_id)`

### 4.5 `bid_decision_log` (Append-Only Complete Decision Audit)

| Column | Type |
|---|---|
| `decision_hour` | `DateTime('UTC')` |
| `decision_key` | `String` |
| `run_id` | `UUID` |
| `snapshot_id` | `UUID` |
| `is_dry_run` | `UInt8` |
| `policy_version` | `LowCardinality(String)` |
| `campaign_id` | `UUID` |
| `sku_id` | `String` |
| `cluster_id` | `LowCardinality(String)` |
| `search_term` | `String` |
| `prev_bid_cents` | `Float64` |
| `raw_bid_cents` | `Float64` |
| `pre_round_bid_cents` | `Float64` |
| `final_bid_cents` | `Int64` |
| `is_actionable` | `UInt8` |
| `failure_code` | `LowCardinality(String)` |
| `clicks_window` | `UInt64` |
| `successes_window` | `UInt64` |
| `cluster_cvr` | `Float64` |
| `prior_source` | `LowCardinality(String)` |
| `prior_strength` | `Float64` |
| `posterior_alpha` | `Float64` |
| `posterior_beta` | `Float64` |
| `cvr_posterior` | `Float64` |
| `selected_cvr` | `Float64` |
| `pricing_mode` | `LowCardinality(String)` |
| `aov_cents` | `Float64` |
| `aov_source` | `LowCardinality(String)` |
| `margin_fraction` | `Float64` |
| `target_profit_factor` | `Float64` |
| `expected_contribution_per_click_cents` | `Float64` |
| `inventory_units` | `UInt64` |
| `avg_daily_sales` | `Float64` |
| `days_of_cover` | `Float64` |
| `spend_today_cents` | `UInt64` |
| `daily_budget_cents` | `UInt64` |
| `expected_pacing_fraction` | `Float64` |
| `min_bid_cents` | `Float64` |
| `max_bid_cents` | `Float64` |
| `reason_code` | `LowCardinality(String)` |
| `triggered_reason_codes` | `Array(String)` |
| `bypassed_constraints` | `Array(String)` |
| `guardrail_notes` | `String` |
| `math_trace_json` | `String` |

- **Engine:** `MergeTree`
- **Partition:** `toYYYYMM(decision_hour)`
- **Order:** `(run_id, decision_hour, campaign_id, search_term)`
- **Reason codes:** `OPTIMAL_REPRICE`, `INVENTORY_THROTTLE`, `BUDGET_CIRCUIT_BREAKER`, `DELTA_CAP_UP`, `DELTA_CAP_DOWN`, `FLOOR_CLAMP`, `CEILING_CLAMP`. Non-actionable financial failures set `is_actionable = 0` and `failure_code` (never silently mapped to `OPTIMAL_REPRICE`).

### 4.6 `dry_run_reports`

| Column | Type |
|---|---|
| `comparison_run_id` | `UUID` |
| `baseline_run_id` | `UUID` |
| `candidate_run_id` | `UUID` |
| `snapshot_id` | `UUID` |
| `report_version` | `String` |
| `report_json` | `String` |
| `report_checksum` | `String` |
| `created_at` | `DateTime64(3, 'UTC')` |

- **Engine:** `MergeTree`
- **Order:** `(comparison_run_id)`

## 5. TACOS Data

No total-revenue table is included because TACOS is explicitly unavailable in the initial release.

## 6. Cross-Database Integrity

- PostgreSQL enforces FK relations (`campaigns.sku_id -> skus.sku_id`, `runs.policy_id -> policies.policy_id`, `runs.snapshot_id -> snapshots.snapshot_id`).
- ClickHouse references (`snapshot_id`, `campaign_id`, `run_id`) are validated by application services and ingestion verification (never assumed to have cross-DB foreign keys).

## 7. Migration and Data Integrity Rules

1. Apply migrations in order via `adquant.db.migrate` before API/MCP readiness.
2. Never edit deployed migrations; add incremental migration files.
3. Verify positive prices, nonnegative costs/inventory/spend/revenue, `0 <= orders <= clicks`, sealed snapshot completeness, exact audit count/checksum on completed runs, unique historical operational joins, and non-multiplying anomaly joins.
