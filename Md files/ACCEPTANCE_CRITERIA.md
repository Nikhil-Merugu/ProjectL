# adquant — Acceptance Criteria and Definition of Done

## 1. Release Rule

A capability is complete only when implementation and automated test evidence exist. Explicitly unavailable capabilities (`projected profitability`, `TACOS`, live ad-platform updates) must remain unavailable with machine-readable explanations.

## 2. Phase 1–2: Foundation and Data Plane

- [ ] `pyproject.toml`, `uv.lock`, `.env.example`, and `docs/decisions.md` match the baseline.
- [ ] `uv run adquant --help` works and invalid startup configuration fails explicitly.
- [ ] `docker compose up -d` starts `postgres`, `clickhouse`, one-shot `migrate`, `api`, and `mcp` HTTP on `127.0.0.1`.
- [ ] Migrations complete before `api`/`mcp` readiness; failed migrations prevent readiness.
- [ ] Clean-volume startup and existing-volume restart preserve data.
- [ ] ClickHouse uses `{param:Type}` parameterized queries and separate credentials for migration, ingestion, and read-only analytics.

## 3. Phase 3 & 9: Synthetic Data Profiles

- [ ] `tiny` (`3` SKUs, `6` campaigns, `60` entities, `7` eval days), `demo` (`10`/`40`/`2,000`/`30`), and `full` (`50`/`200`/`50,000`/`90`) profiles supported, each with `+30` warm-up days and eval start `2026-06-01T00:00:00Z`.
- [ ] Sparse hourly telemetry omits inactive rows while `snapshot_entities` stores the complete `(campaign_id, search_term)` literal-string universe.
- [ ] `0 <= orders <= clicks` enforced; deterministic initial bids generated in `[30, 150]` cents.
- [ ] Exactly `70%` thin-data entities (`< 10` clicks in every 30-day trailing window) verified independently.
- [ ] `5` distinct SKU inventory shocks (for `full`), recorded CPC shock schedule, and statistically verified intraday seasonality present.
- [ ] Seeded `v1` (`M=20`, `target_profit_factor=0.80`) and `v2` (`M=40`, `target_profit_factor=0.70`) immutable policies installed.
- [ ] Same seed (`42`), profile, and interval produce identical canonical dataset and sealed snapshot checksum; reruns are safe.

## 4. Phase 4: CVR Estimation, Bidding, and Guardrails

- [ ] 30-day trailing `(sku_id, cluster_id)` prior with 4-step fallback (`cluster -> SKU -> dataset -> 0.05`) clamped `[0.000001, 0.999999]` and `prior_source` recorded.
- [ ] Trailing 30-day AOV with snapshotted SKU `price_cents` fallback and `aov_source` recorded.
- [ ] Nonpositive `price_cents` or `margin_fraction`, and `daily_budget_cents == 0`, produce non-actionable failure outcomes.
- [ ] `PCG64` Thompson Sampling uses stable cryptographic digest of `(root_seed, snapshot_id, decision_hour)` (never `hash()`) in `(campaign_id, search_term)` order.
- [ ] Guardrail pipeline (`Inventory -> Budget -> Delta -> Absolute Bounds -> Half-Up Integer Rounding`) enforces safety precedence: emergency inventory (`cover < 3`) and triggered budget breaker bypass lower delta limit; absolute bounds always apply; bypassed constraints recorded.
- [ ] Primary reason matches priority (`Emergency Inventory -> Budget Breaker -> Absolute Clamp -> Delta Clamp -> Normal Inventory -> Optimal Reprice`).
- [ ] `NaN` / `Infinity` rejected; pure modules have zero DB or clock access.

## 5. Phase 5–6: Audit, Run Lifecycle, and Observational Replay

- [ ] Every decision stores `(run_id, decision_hour, campaign_id, search_term)`, `prev_bid_cents`, `raw_bid_cents`, `pre_round_bid_cents`, `final_bid_cents`, `expected_contribution_per_click_cents`, `aov_source`, `prior_source`, ordered `triggered_reason_codes`, `bypassed_constraints`, and `math_trace_json`.
- [ ] Every `tiny`-dataset decision is reconstructable from stored audit records; future observations (`>= H`) cannot alter earlier decisions.
- [ ] Partial writes or client disconnects never yield `completed` runs; completed runs match expected row count and canonical checksum.
- [ ] Baseline and candidate start from identical `initial_bid_cents`, maintain independent recursive `previous_bid` state, and persist both runs (`is_dry_run=1`) without mutating production state.
- [ ] Identical policies produce zero divergence; repeated runs under identical reproducibility envelope produce zero canonical differences.
- [ ] Dry-run report returns `projection_status: "unavailable"` and `projection_reason: "Observational replay has no counterfactual outcome model"`.

## 6. Phase 7–8: Analytics, REST, and MCP

- [ ] `ACOS`, `ROAS`, `Effective CPC`, and historical-margin `Contribution profit` use `decimal.Decimal` arithmetic, returning `null` on zero denominators and distinguishing unknown (`404`) vs known no-observation (`no_observations: true`) entities.
- [ ] `explain_bid_change` supports optional `campaign_id`/`run_id`, preserves literal `search_term`, and refuses ambiguity with `AMBIGUOUS_ATTRIBUTION`.
- [ ] `detect_spend_anomalies` evaluates 14-day same-UTC-hour baselines (`>= 7` valid refs, population std dev, positive `z > 2.5`, zero-variance undefined, zero-click excluded from CPC refs) and attaches matching audit reasons as non-causal context without multiplying spend.
- [ ] `POST /v1/bidding/run` and `POST /v1/dry-run` execute synchronously with single-active-job `409` lock and `Idempotency-Key` conflict handling.
- [ ] FastMCP exposes exactly the 4 read-only tools over both `stdio` and Streamable HTTP (`transport="http"`), matching REST outputs.

## 7. Phase 9–10: Adversarial Evals, Benchmarks, and Quality Gates

- [ ] Quality gates exit `0`: `uv run ruff check .`, `uv run mypy --strict src/`, `uv run pytest` (real DB & MCP transport tests included, not skipped).
- [ ] At least 34 distinct adversarial evaluation cases pass: 10 formula accuracy, 10 bid attribution fidelity, 14 adversarial/refusal.
- [ ] `BENCHMARKS.md` records measured timings (query, decode, compute, diff, write, end-to-end), peak memory, hardware, and versions separately for 50k 1-hour repricing, 30-day replay, and 90-day replay.
- [ ] Three-command quickstart and Phase 10 demonstration checklist verified from a clean checkout.
