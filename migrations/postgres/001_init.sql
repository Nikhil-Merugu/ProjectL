-- adquant Phase 2 PostgreSQL Control-Plane Schema

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    checksum TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS skus (
    sku_id TEXT PRIMARY KEY,
    price_cents BIGINT NOT NULL CHECK (price_cents > 0),
    cogs_cents BIGINT NOT NULL CHECK (cogs_cents >= 0),
    fulfillment_fee_cents BIGINT NOT NULL CHECK (fulfillment_fee_cents >= 0),
    unit_contribution_cents BIGINT GENERATED ALWAYS AS (
        price_cents - cogs_cents - fulfillment_fee_cents
    ) STORED,
    margin_fraction NUMERIC(18, 8) GENERATED ALWAYS AS (
        (price_cents - cogs_cents - fulfillment_fee_cents)::numeric / price_cents::numeric
    ) STORED,
    inventory_units BIGINT NOT NULL CHECK (inventory_units >= 0),
    avg_daily_sales NUMERIC(18, 6) NOT NULL CHECK (avg_daily_sales >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id UUID PRIMARY KEY,
    sku_id TEXT NOT NULL REFERENCES skus(sku_id),
    channel TEXT NOT NULL CHECK (channel IN ('amazon_sp')),
    daily_budget_cents BIGINT NOT NULL CHECK (daily_budget_cents >= 0),
    status TEXT NOT NULL CHECK (status IN ('active', 'paused')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_campaigns_sku_id ON campaigns (sku_id);

CREATE TABLE IF NOT EXISTS policies (
    policy_id UUID PRIMARY KEY,
    version TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    config_json JSONB NOT NULL,
    config_digest TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION prevent_policy_mutation()
RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'policies rows are immutable and cannot be deleted (version=%)', OLD.version
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.version IS DISTINCT FROM OLD.version
       OR NEW.name IS DISTINCT FROM OLD.name
       OR NEW.config_json IS DISTINCT FROM OLD.config_json
       OR NEW.config_digest IS DISTINCT FROM OLD.config_digest THEN
        RAISE EXCEPTION 'policy version % is immutable; register a new version instead', OLD.version
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_policies_immutable ON policies;
CREATE TRIGGER trg_policies_immutable
    BEFORE UPDATE OR DELETE ON policies
    FOR EACH ROW
    EXECUTE FUNCTION prevent_policy_mutation();

INSERT INTO policies (policy_id, version, name, config_json, config_digest, is_active)
VALUES
    (
        '00000000-0000-0000-0000-000000000001'::uuid,
        'v1',
        'Default Margin-Aware Baseline',
        '{"pricing_mode":"posterior_mean","prior_strength":20,"target_profit_factor":0.8,"min_bid_cents":10,"max_bid_cents":500,"inventory_soft_days":14,"inventory_emergency_days":3,"budget_pacing_multiplier":1.25,"budget_dampener":0.85,"max_increase_fraction":0.2,"max_decrease_fraction":0.2}'::jsonb,
        '235cc7210d29f41e96212abb90225a849afa3a02f304712046558dfa479f227a',
        TRUE
    ),
    (
        '00000000-0000-0000-0000-000000000002'::uuid,
        'v2',
        'Conservative Shrinkage Candidate',
        '{"pricing_mode":"posterior_mean","prior_strength":40,"target_profit_factor":0.7,"min_bid_cents":10,"max_bid_cents":500,"inventory_soft_days":14,"inventory_emergency_days":3,"budget_pacing_multiplier":1.25,"budget_dampener":0.85,"max_increase_fraction":0.2,"max_decrease_fraction":0.2}'::jsonb,
        '6c4ceab034b8c2078a624ced104459ba16eafcafd4635ff607f55d65864696c3',
        TRUE
    )
ON CONFLICT (version) DO NOTHING;

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id UUID PRIMARY KEY,
    profile TEXT NOT NULL CHECK (profile IN ('tiny', 'demo', 'full')),
    root_seed BIGINT NOT NULL CHECK (root_seed >= 0),
    warmup_start_ts TIMESTAMPTZ NOT NULL,
    eval_start_ts TIMESTAMPTZ NOT NULL,
    eval_end_ts TIMESTAMPTZ NOT NULL,
    attribution_cutoff_ts TIMESTAMPTZ NOT NULL,
    entity_count BIGINT NOT NULL DEFAULT 0 CHECK (entity_count >= 0),
    telemetry_row_count BIGINT NOT NULL DEFAULT 0 CHECK (telemetry_row_count >= 0),
    checksum TEXT,
    manifest_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL CHECK (status IN ('loading', 'sealed', 'failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    sealed_at TIMESTAMPTZ,
    CHECK (warmup_start_ts <= eval_start_ts AND eval_start_ts < eval_end_ts)
);

CREATE OR REPLACE FUNCTION prevent_sealed_snapshot_mutation()
RETURNS TRIGGER AS $$
BEGIN
    IF OLD.status = 'sealed' THEN
        RAISE EXCEPTION 'sealed snapshot % is immutable', OLD.snapshot_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_snapshots_sealed_immutable ON snapshots;
CREATE TRIGGER trg_snapshots_sealed_immutable
    BEFORE UPDATE OR DELETE ON snapshots
    FOR EACH ROW
    EXECUTE FUNCTION prevent_sealed_snapshot_mutation();

CREATE TABLE IF NOT EXISTS run_registry (
    run_id UUID PRIMARY KEY,
    parent_run_id UUID REFERENCES run_registry(run_id),
    run_type TEXT NOT NULL CHECK (run_type IN ('bidding', 'dry_run_policy', 'dry_run_comparison')),
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    policy_version TEXT REFERENCES policies(version),
    snapshot_id UUID NOT NULL REFERENCES snapshots(snapshot_id),
    start_ts TIMESTAMPTZ NOT NULL,
    end_ts TIMESTAMPTZ NOT NULL,
    random_seed BIGINT NOT NULL CHECK (random_seed >= 0),
    idempotency_key TEXT UNIQUE,
    request_payload_hash TEXT NOT NULL,
    reproducibility_manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
    expected_row_count BIGINT NOT NULL DEFAULT 0 CHECK (expected_row_count >= 0),
    actual_row_count BIGINT NOT NULL DEFAULT 0 CHECK (actual_row_count >= 0),
    output_checksum TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_run_registry_snapshot_id ON run_registry (snapshot_id);
CREATE INDEX IF NOT EXISTS idx_run_registry_parent_run_id ON run_registry (parent_run_id);

-- Enforce single active top-level execution lock at the database level
CREATE UNIQUE INDEX IF NOT EXISTS uq_run_registry_single_active
    ON run_registry ((1))
    WHERE status = 'running' AND parent_run_id IS NULL;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'adquant_app') THEN
        GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO adquant_app;
    END IF;
END
$$;
