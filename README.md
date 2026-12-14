# adquant — Deterministic Hourly Algorithmic Bidding, Observational Replay & Auditable MCP Analytics

**Upload an Amazon Search Term Report &rarr; Compare Bayesian Bidding Policies (`v1` vs `v2`) &rarr; Export a Ready-to-Upload Seller Central Bulksheet &rarr; Interrogate Every Bid Decision via Read-Only MCP Tools.**

> `adquant` is a strict **research and recommendation engine** — it persists mathematical audit traces and Seller Central bulksheets while executing zero external advertising API mutations. Counterfactual outcome models and store-wide TACOS are explicitly gated (`projection_status: "unavailable"`, `tacos_status: "unavailable"`).

---

## Visual Product Walkthrough

Screenshots of the running single-file web dashboard (`docs/screenshots/`):

| 1. Landing Overview | 2. BYOK Session Setup |
|---|---|
| ![Landing overview page](docs/screenshots/01-landing-overview.png) | ![BYOK session setup with provider picker](docs/screenshots/02-byok-session-setup.png) |
| **3. Two-Choice Column Mapping** (Manual or LLM-based) | **4. Observational Policy Replay (`v1` vs `v2`)** |
| ![Mapping strategy choice card](docs/screenshots/04-two-choice-column-mapping.png) | ![Policy replay results with divergence table](docs/screenshots/05-policy-replay-results.png) |
| **5. Guardrail Histograms (`v1` vs `v2`)** | **6. Bid Recommendations & Audit Inspector** |
| ![Baseline and candidate guardrail histograms](docs/screenshots/06-policy-diff-guardrails.png) | ![Bid audit table with bulksheet export](docs/screenshots/07-bid-audit-inspector.png) |

**7. Ask Clara — Grounded MCP Investigator Answer with Tool Provenance**

![Ask Clara answer showing MCP tool-call provenance pills and a grounded bid trace](docs/screenshots/08-ask-clara-mcp-answer.png)

Launch the zero-build interactive dashboard (`FastAPI` + `Tailwind` + `Alpine.js`) at `http://127.0.0.1:8000/`:

```bash
uv run uvicorn adquant.api.main:app --host 127.0.0.1 --port 8000
```

Click **"Load Bundled 34-Day Example"** on the first tab (`examples/amazon_search_term_report.csv` + `examples/sku_unit_economics.csv`) to test thin-data shrinkage, `<3d` emergency stockout throttling, zero-conversion high-click bid reductions, Seller Central bulksheet export, and MCP attribution Q&A in 15 seconds.

---

## Three-Command Quickstart

```bash
# 1. Start PostgreSQL 16 + ClickHouse and run ordered SQL migrations automatically
docker compose up -d

# 2. Generate and seal a deterministic synthetic warehouse dataset (or import seller CSVs)
uv run adquant seed --profile tiny --seed 42

# 3. Replay baseline (v1) vs candidate (v2) policies over frozen historical snapshots
uv run adquant dry-run --baseline v1 --candidate v2
```

### Zero-Docker Local Walkthrough (Native Postgres/ClickHouse or Offline Suite)

- **With native local PostgreSQL 16 (`5432`) + ClickHouse (`8123`):** run `uv run adquant migrate` once, start the Web UI & REST server via `uv run uvicorn adquant.api.main:app --host 127.0.0.1 --port 8000`, and open `http://127.0.0.1:8000/` to click **Load Sample Amazon Report (`examples/`)**, inspect stage-by-stage guardrail traces, download Seller Central `.csv`/`.xlsx` bulksheets, or query **Ask Clara** (`deterministic_planner` works out of the box with zero external LLM keys).
- **Without running any database server (zero Docker / offline verification):** run `uv run pytest -v` (all unit, transport, CSV/XLSX ingest, ASGI integration, concurrency recovery, and 16 AI faithfulness evals run cleanly via ASGI + in-memory typed adapters, while live-DB tests opt in explicitly via `ADQUANT_RUN_DB_TESTS=1`).

### Real Amazon Seller CSV & Bulksheet CLI Workflow

```bash
# Import an Amazon SP Search Term Report (.csv or .xlsx) + optional SKU unit economics
uv run adquant import-file \
  --report examples/amazon_search_term_report.csv \
  --economics examples/sku_unit_economics.csv

# Replay v1 vs v2 and export a Seller Central Bulksheet (.csv or .xlsx)
uv run adquant dry-run --baseline v1 --candidate v2
uv run adquant export-bulksheet --run-id <candidate_run_id> --output bulksheet.xlsx --format xlsx

# Investigate anomalies, profitability, or guardrail traces through the read-only FastMCP server
uv run adquant ask --question "Compare policy v1 and v2 dry-run impact" \
  --baseline-run-id <baseline_run_id> --candidate-run-id <candidate_run_id>
```

---

## Architecture & Guardrail Pipeline

Full architecture specifications live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    CSV["Amazon Search Term CSV\n+ SKU Economics CSV"] --> PG["PostgreSQL 16\n(Policies, Snapshots, Run Locks)"]
    SYN["PCG64 Generator"] --> PG
    CSV & SYN --> CH["ClickHouse OLAP\n(Entity Universe, Telemetry,\nOperational Snapshots, Audit Log)"]
    PG & CH --> ENG["Vectorized float64 Engine\n(Bayesian Shrinkage + Guardrail LUT)"]
    ENG -->|"Chunked Write + SHA-256 Checksum"| CH
    CH & PG --> UI["FastAPI + Alpine.js UI\n+ Bulksheet CSV Exporter"]
    CH & PG --> MCP["Read-Only FastMCP Server\n(7 Approved Tools)"]
    MCP <--> AI["Ask Clara AI Investigator\n(OpenAI / Anthropic / Gemini / Grok / Offline Planner)"]
```

### Precedence-Safe Guardrail Cascade

```mermaid
flowchart TD
    EB["Hierarchical Empirical-Bayes CVR\nCluster -> SKU -> Dataset -> 0.05\nalpha0 = prior * M, beta0 = (1-prior) * M"] --> RAW["Value Bid = CVR * AOV * Margin * ProfitFactor"]
    RAW --> INV{"Inventory Cover\ndays = units / max(sales, 0.1)"}
    INV -->|"days < 3"| EM["Emergency: min_bid (10c)\nFlag LOWER_DELTA_BYPASS"]
    INV -->|"3 <= days < 14"| SOFT["Soft Scale: bid * (days / 14)\nINVENTORY_THROTTLE"]
    INV -->|"days >= 14"| BUD{"Budget Pacing\nspend / budget > 1.25 * (H/24)"}
    EM & SOFT --> BUD
    BUD -->|"H > 0 & Triggered"| DAMP["bid = min(bid, prev) * 0.85\nBUDGET_CIRCUIT_BREAKER\n+ LOWER_DELTA_BYPASS"]
    BUD -->|"H == 0 (Grace) or Normal"| CAP{"+/- 20% Delta Cap\nBypass Lower Cap if Flagged"}
    DAMP --> CAP
    CAP --> BND["Clamp [10c, 500c] & Round Half-Up -> Final Bid"]
```

> **Midnight Budget Pacing Grace (`utc_hour == 0`):** `expected_fraction = utc_hour / 24.0`, and the budget circuit breaker explicitly requires `expected_fraction > 0.0` before firing. Because intraday spend resets at UTC midnight (`[00:00, H)`), skipping `H == 0` ensures tiny residual or midnight-boundary spend does not spuriously trip the circuit breaker before the first hour has elapsed (`guardrails.py`).

---

## Read-Only FastMCP Tools & AI Boundary

The MCP server (`uv run adquant mcp --transport stdio|http`) exposes **7 read-only analytical tools** with strict input validation, zero raw SQL access, and explicit uncertainty/ambiguity refusals:

| MCP Tool | Purpose | Strict Safety Guarantee |
|---|---|---|
| `get_campaign_profitability` | Exact `Decimal` spend, revenue, contribution profit, ACOS, ROAS, CPC | `tacos_status: "unavailable"` when store revenue is absent |
| `explain_bid_change` | Exact posterior inputs + stage-by-stage guardrail trace | Refuses multi-campaign matches with `409 AMBIGUOUS_ATTRIBUTION` |
| `detect_spend_anomalies` | Positive z-score spikes against 14-day same-hour baselines | Marks matched decision reasons as audit context, not causation |
| `compare_policy_dry_run` | Compares two completed, aligned `dry_run_policy` runs | Enforces `projection_status: "unavailable"` (no fabricated elasticity) |
| `evaluate_cvr_calibration` | Chronological 70/30 out-of-sample CVR holdout evaluation vs. naive `orders / clicks` | Strict `[T_start, T_split)` vs `[T_split, T_end)` split; zero future leakage |
| `inspect_uploaded_report` | Read-only `.csv`/`.xlsx` structure, date range, and proposed default economics inspection | Never writes to PostgreSQL or ClickHouse; rejects legacy `.xls` binaries |
| `propose_spreadsheet_schema` | Analyzes non-standard report headers and 3 sample rows to map canonical fields | Read-only proposal; never persists uploaded bytes or credentials |

---

## Out-of-Sample CVR Holdout Calibration (Phase 14)

While policy dry-run replays remain strictly observational (`projection_status="unavailable"` — no fabricated click elasticity), conversion-rate probability estimates are directly verifiable out of sample via chronological holdout splits (`[T_start, T_split)` estimation vs. `[T_split, T_end)` unseen holdout, leave-one-out empirical priors, zero future leakage).

Measured on the deterministic `demo` snapshot (`seed=42`, `70/30` split, `1,519` evaluated entities, `919` thin-data `< 10` training clicks, `621,044` holdout clicks):

| Model | All Brier | All Log-Loss | All ECE | Thin Brier (`< 10` clicks) | Thin Log-Loss (`< 10` clicks) | Thin Error Reduction vs. Naive |
|---|---:|---:|---:|---:|---:|---|
| Naive Empirical (`orders / clicks`) | `0.00029` | `0.28631` | `0.00138` | `0.06350` | `0.95882` | baseline |
| Global Pooled Prior (dataset mean) | `0.00207` | `0.29591` | `0.03612` | `0.04219` | `0.28999` | `-33.55%` Brier / `-69.76%` Log-Loss |
| **Hierarchical Bayes v1 (`M=20`)** | **`0.00022`** | **`0.28441`** | **`0.00157`** | **`0.04065`** | **`0.28033`** | **`-35.98%` Brier / `-70.76%` Log-Loss** |
| **Hierarchical Bayes v2 (`M=40`)** | **`0.00022`** | **`0.28440`** | **`0.00148`** | **`0.04043`** | **`0.27895`** | **`-36.32%` Brier / `-70.91%` Log-Loss** |

Reproduce on any sealed snapshot (including uploaded seller `.csv`/`.xlsx` reports) or run the bias-variance prior-strength sweep (`M in {5, 10, 20, 40, 80, 160}`):

```bash
uv run adquant calibrate --snapshot demo-v1 --split-ratio 0.7
uv run python scripts/ablate_prior_strength.py --profile demo --seed 42
```

> **Why `M=20` vs `M=40`:** Lower `M` (`5–10`) leaves thin-data (`< 10` click) entities under-regularized against zero-order variance, while excessive `M` (`80–160`) introduces shrinkage bias on high-volume entities whose empirical `orders / clicks` has already converged. On the `demo` snapshot, `M=20..40` sits at the empirical bias-variance knee (`-35.98%` to `-36.32%` thin Brier reduction and `-70.76%` to `-70.91%` thin log-loss reduction without degrading high-volume calibration; inspect the full curve via `evaluate_prior_strength_sensitivity`).

---

## Benchmarks & Honest Reporting

Two-tier reproducible benchmarks (see [`BENCHMARKS.md`](BENCHMARKS.md)). Tier A uses `2` warm-up runs discarded + `10` measured repetitions. Tier B (live Docker PostgreSQL 16 + ClickHouse 24.11 run) uses `1` warm-up + `3` measured repetitions, so its p95 values are based on fewer samples:

| Tier & Workload | Scope | p50 (ms) | p95 (ms) | Throughput |
|---|---|---:|---:|---:|
| `one_hour_full_50k` | Tier A: 50k entities x 1h + full audit records | 3,226.78 | 4,063.67 | 15,495.3 dec/s |
| `replay_30d_demo_1_44m` | Tier A: 2k entities x 720h x 2 policies | 1,339.83 | 1,516.04 | 2,149,526.4 dec/s |
| `replay_30d_full_36m` | Tier A: 50k entities x 720h x 2 policies | 35,179.95 | 47,632.89 | 2,046,620.3 dec/s |
| `replay_90d_full_108m` | Tier A: 50k entities x 2,160h x 2 policies | 84,052.38 | 135,531.27 | 2,569,826.1 dec/s |
| Loopback `GET /health/ready` | Tier B Loopback ASGI (10 parallel workers, zero DB I/O) | 3.23 | 9.75 | 95.5 req/s |
| Loopback `GET /v1/metrics/profitability` | Tier B Loopback ASGI (10 parallel workers, zero DB I/O) | 3.08 | 3.21 | 324.5 req/s |
| Loopback `POST /v1/agent/ask` | Tier B Loopback ASGI (10 parallel workers, zero DB I/O) | 22.90 | 23.90 | 43.7 req/s |
| Live ClickHouse `bid_decision_log` insert (50k rows) | Tier B Live DB (PostgreSQL 16 + ClickHouse 24.11) | 1,809.92 | 2,126.63 | 27,625.5 rows/s |
| Live `GET /v1/metrics/profitability` (10 async workers) | Tier B Live DB (PostgreSQL 16 + ClickHouse 24.11) | 27.97 | 30.99 | 35.8 req/s |
| Live `POST /v1/agent/ask` (10 async workers) | Tier B Live DB (PostgreSQL 16 + ClickHouse 24.11) | 52.84 | 57.14 | 18.9 req/s |
| Live `POST /v1/bidding/run` E2E (50k entities) | Tier B Live DB (PostgreSQL 16 + ClickHouse 24.11) | 176,191.70 | 185,100.68 | — |

> **Tier Separation & 50k Bottleneck Profile:** Tier A measures CPU & memory compute throughput strictly in-memory; Tier B isolates loopback ASGI concurrency (`10` parallel `httpx` workers) cleanly from live PostgreSQL 16 + ClickHouse database I/O. In the committed `2026-12-10` live Tier B run, vectorized policy compute (`1.32s`) and ClickHouse batch insert (`1.81s`) are <2% of the `176.2s` `POST /v1/bidding/run` p50 — `109.4s` (~62%) was Python decoding of `36,000,000` raw hourly rows (`50k x 720h`) via `read_hourly_telemetry_arrays`, so `load_frozen_features_for_hour` now supports SQL `GROUP BY` pushdown (`read_window_telemetry_arrays`, up to 360x–720x wire reduction). Reproduce with `uv run python scripts/benchmark.py --tier-b-only --warmup 1 --repeats 3 --write-md BENCHMARKS.md` while the Docker services are running.

---

## Implemented Feature Phases (Phases 11–13)

- **Phase 11.1 — Inbound Amazon CSV/XLSX Importer, Outbound Seller Central Bulksheet Exporter, Observational Guardrail Impact Summary, and Single-File Web Dashboard**
  - `src/adquant/ingest/csv_importer.py` & `bulksheet_exporter.py`: Deterministic `.csv`/`.xlsx` ingestion with Quick Economics Defaults, sealed SHA-256 snapshots, and Seller Central-ready `.csv`/`.xlsx` bulksheet export.
  - Observational guardrail impact summary (`zero_conv_high_click_observed_spend_cents`, `emergency_inventory_entity_hours`, `mean_bid_change_pct`) surfaced in replay diffs and the light-mode single-file Web UI (`src/adquant/api/static/index.html`).
- **Phase 11.2 — MCP-Powered Investigative AI Assistant (Ask Clara) & 16-Case Faithfulness Evals**
  - `src/adquant/agent/investigator.py`: Bounded multi-step investigator (`MAX_AGENT_STEPS = 5`) strictly backed by read-only FastMCP tools with grounding-gate verification of cited dollar amounts, percentages, and reason codes.
  - `tests/eval/test_phase11_agent_eval.py`: 16 named end-to-end faithfulness evaluations covering intent routing, verbatim numeric grounding, and strict refusal behavior.
- **Phase 11.3 — Multi-Repetition Two-Tier Benchmarks (`p50`/`p95`), Production Concurrency/Recovery Tests, and Final GitHub Presentation & Architecture Diagrams**
  - `scripts/benchmark.py` & `BENCHMARKS.md`: Tier A (in-memory vectorized compute up to 108M decisions) uses 2 warm-up + 10 measured repetitions. Tier B (10-worker loopback ASGI concurrency & live Docker PostgreSQL + ClickHouse benchmarks) uses 1 warm-up + 3 measured repetitions.
  - `tests/integration/test_phase11_production_validation.py`: Concurrent write lock conflict (`409 EXECUTION_CONFLICT`) with lock-free parallel reads, partial-write crash recovery, and cross-format canonical digest parity.
  - `docs/ARCHITECTURE.md` & `docs/screenshots/`: Complete architecture documentation and real UI screenshots of the final dashboard.
- **Phase 12 — BYOK Multi-Provider Gate, Chat-First File Traversal, and Inline MCP Audit Workspace**
  - `src/adquant/agent/providers.py` & `src/adquant/api/static/index.html`: Zero-persistence Bring-Your-Own-Key (BYOK) onboarding gate supporting Google Gemini (`gemini-3.5-flash-lite`, `gemini-2.5-pro`, `gemini-2.5-flash`), OpenAI, Anthropic Claude, xAI Grok, and Offline Deterministic Mode (`sessionStorage`-only keys transmitted via per-request `X-LLM-API-Key` headers).
  - Application overview landing page, chat-first file upload & inspection workflow, formatted Markdown output rendering, and inline MCP tool-trace provenance cards.
- **Phase 13 — Two-Choice Column Mapping (Manual vs. LLM-Based Semantic Mapper) & Local Session Storage**
  - `src/adquant/agent/schema_mapper.py` & `POST /v1/ingest/inspect`: On file upload, users choose between **Manual Column Mapping** (`X-Mapping-Mode: manual`, zero LLM calls) or **LLM-Based Semantic Mapping** (agent & tools infer canonical fields from headers + 3 sample rows with confidence scores, rationales, and invariant checks) before confirming and running.
  - `src/adquant/db/local_session.py`: Automatic zero-Docker local session storage fallback when PostgreSQL/ClickHouse are offline.
- **Phase 14 — Out-of-Sample CVR Holdout & Baseline Calibration**
  - `src/adquant/bidding/calibration.py`: Deterministic chronological split (`[T_start, T_split)` train vs. `[T_split, T_end)` unseen holdout) comparing Naive Empirical (`orders / clicks`), Global Pooled Prior, and Hierarchical Empirical-Bayes (`M=20` and `M=40`) using click-weighted Brier Score, Log-Loss, MAE, RMSE, ECE, and reliability bins across All, Thin-Data (`< 10` clicks), and High-Volume strata.
  - Exposed via `uv run adquant calibrate`, `GET /v1/metrics/calibration`, read-only MCP tool `evaluate_cvr_calibration` (Ask Clara), and the **Calibration & Holdout Proof** card in the Web UI.

---

## Verification & Quality Gates

```bash
uv run ruff check .          # 0 lint errors
uv run mypy --strict src/   # 0 strict type errors across 48 source files
uv run pytest -v            # 137 unit/eval tests + 12 live PostgreSQL/ClickHouse CI integration tests
```

- **Multi-Format Ingestion & Parity (`tests/unit/test_phase11_ingest.py`):** Parameterized UTF-8 BOM `.csv` vs `.xlsx` identical `SnapshotSealSummary` checksums, single-file Search Term Report upload with Quick Economics Defaults, legacy `.xls` rejection, `.csv` vs `.xlsx` Seller Central bulksheet USD precision, and remote `AccessContext` filtering.
- **Productization & CSV E2E (`tests/unit/test_phase11_productization.py`):** CSV bundle import (`examples/amazon_search_term_report.csv` + `examples/sku_unit_economics.csv`), multi-unit order clamping warning, `v1` vs `v2` observational guardrail impact (`zero_order_high_click_bid_cuts`, `low_inventory_protected_hours`, `mean_bid_change_pct`), paginated decision filtering, bulksheet download, and Alpine UI rendering.
- **AI Agent Faithfulness Evals (`tests/eval/test_phase11_agent_eval.py`):** 16 named end-to-end evals covering intent routing (6 cases), verbatim `Decimal`/regex zero-hallucination checks (6 cases), and `AMBIGUOUS_ATTRIBUTION` / `tacos_status` / `projection_status` refusals (4 cases).
- **Production Validation & Concurrency (`tests/integration/test_phase11_production_validation.py`):** `409 EXECUTION_CONFLICT` under concurrent writes while 10 parallel reads succeed lock-free with identical `Decimal` outputs, partial-write crash recovery (`failed` + `INCOMPATIBLE_RUNS` + zero duplicate row inflation), and bit-identical canonical replay digests across `.csv`, `.xlsx`, and seeded snapshots.
