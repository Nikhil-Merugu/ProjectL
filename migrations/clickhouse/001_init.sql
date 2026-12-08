-- adquant Phase 2 ClickHouse Analytical & Audit Schema

CREATE TABLE IF NOT EXISTS schema_migrations (
    version String,
    checksum String,
    applied_at DateTime64(3, 'UTC')
) ENGINE = MergeTree
ORDER BY (version);

CREATE TABLE IF NOT EXISTS entity_universe (
    snapshot_id UUID,
    campaign_id UUID,
    search_term String,
    sku_id String,
    cluster_id LowCardinality(String),
    is_thin_data UInt8,
    initial_bid_cents Float64
) ENGINE = MergeTree
ORDER BY (snapshot_id, campaign_id, search_term);

CREATE TABLE IF NOT EXISTS hourly_telemetry (
    snapshot_id UUID,
    hour_ts DateTime('UTC'),
    campaign_id UUID,
    search_term String,
    sku_id String,
    cluster_id LowCardinality(String),
    impressions UInt32,
    clicks UInt32,
    orders UInt32,
    spend_cents UInt64,
    revenue_cents UInt64
) ENGINE = MergeTree
PARTITION BY toYYYYMM(hour_ts)
ORDER BY (snapshot_id, campaign_id, search_term, hour_ts);

CREATE TABLE IF NOT EXISTS operational_snapshots (
    snapshot_id UUID,
    sku_id String,
    campaign_id UUID,
    effective_hour_ts DateTime('UTC'),
    price_cents Int64,
    cogs_cents Int64,
    fulfillment_fee_cents Int64,
    margin_fraction Float64,
    inventory_units UInt64,
    avg_daily_sales Float64,
    daily_budget_cents UInt64,
    campaign_status LowCardinality(String)
) ENGINE = MergeTree
PARTITION BY toYYYYMM(effective_hour_ts)
ORDER BY (snapshot_id, sku_id, campaign_id, effective_hour_ts);

CREATE TABLE IF NOT EXISTS snapshot_shocks (
    snapshot_id UUID,
    shock_type LowCardinality(String),
    target_id String,
    shock_hour_ts DateTime('UTC'),
    before_value Float64,
    after_value Float64,
    notes String
) ENGINE = MergeTree
ORDER BY (snapshot_id, shock_type, shock_hour_ts, target_id);

CREATE TABLE IF NOT EXISTS bid_decision_log (
    run_id UUID,
    snapshot_id UUID,
    policy_version LowCardinality(String),
    decision_hour DateTime('UTC'),
    campaign_id UUID,
    sku_id String,
    search_term String,
    cluster_id LowCardinality(String),
    is_dry_run UInt8,
    is_actionable UInt8,
    failure_code LowCardinality(String),
    trailing_clicks UInt64,
    trailing_orders UInt64,
    cluster_cvr Float64,
    prior_source LowCardinality(String),
    prior_alpha0 Float64,
    prior_beta0 Float64,
    posterior_alpha Float64,
    posterior_beta Float64,
    selected_cvr Float64,
    pricing_mode LowCardinality(String),
    aov_cents Float64,
    aov_source LowCardinality(String),
    margin_fraction Float64,
    target_profit_factor Float64,
    expected_contribution_per_click_cents Float64,
    previous_bid_cents Float64,
    raw_bid_cents Float64,
    inventory_before_cents Float64,
    inventory_after_cents Float64,
    budget_before_cents Float64,
    budget_after_cents Float64,
    delta_before_cents Float64,
    delta_after_cents Float64,
    bounds_before_cents Float64,
    bounds_after_cents Float64,
    pre_round_bid_cents Float64,
    final_bid_cents Int64,
    triggered_reasons Array(String),
    primary_reason LowCardinality(String),
    bypassed_constraints Array(String)
) ENGINE = MergeTree
PARTITION BY toYYYYMM(decision_hour)
ORDER BY (run_id, decision_hour, campaign_id, search_term);

CREATE TABLE IF NOT EXISTS replay_reports (
    comparison_run_id UUID,
    baseline_run_id UUID,
    candidate_run_id UUID,
    snapshot_id UUID,
    report_version String,
    report_json String,
    report_checksum String,
    created_at DateTime64(3, 'UTC')
) ENGINE = MergeTree
ORDER BY (comparison_run_id);
