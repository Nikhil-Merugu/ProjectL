# adquant — System Architecture & Engineering Specification

This document details the dual-plane storage architecture, strict Bayesian & guardrail execution pipeline, read-only AI/MCP boundary, and observational validation guarantees of `adquant`.

---

## 1. Dual-Plane Storage & Transport Topology

```mermaid
flowchart LR
    subgraph Inputs["Inputs & Fixtures"]
        CSV["Amazon Search Term Report CSV\n+ SKU Unit Economics CSV"]
        SYN["Deterministic Synthetic Generator\n(tiny / demo / full, PCG64)"]
    end

    subgraph ControlPlane["PostgreSQL 16 (Control Plane)"]
        PG1["skus & campaigns"]
        PG2["policies (immutable v1, v2)"]
        PG3["snapshots (sealed checksums)"]
        PG4["run_registry (single-active-job lock)"]
    end

    subgraph AnalyticsPlane["ClickHouse (Analytics & Audit Plane)"]
        CH1["entity_universe\n(initial_bid_cents frozen)"]
        CH2["hourly_telemetry\n(sparse UTC activity)"]
        CH3["operational_snapshots\n(time-effective margin/stock)"]
        CH4["bid_decision_log & replay_reports\n(append-only audit trace)"]
    end

    subgraph Engine["Pure Vectorized Engine (float64)"]
        EB["Empirical-Bayes CVR\n(Cluster -> SKU -> Global -> 0.05)"]
        GR["Precedence-Safe Guardrails\n(Bitmask LUT + Bypass Flags)"]
        DR["Recursive Replay Stepper\n(Independent Baseline/Candidate)"]
    end

    subgraph Interfaces["Execution & Read-Only Surfaces"]
        API["FastAPI + Alpine.js Web UI\n(GET /, POST /v1/ingest/csv,\nPOST /v1/bidding/run, POST /v1/dry-run,\nGET /v1/runs/{id}/export-bulksheet)"]
        MCP["FastMCP Server (Read-Only)\nget_campaign_profitability\nexplain_bid_change\ndetect_spend_anomalies\ncompare_policy_dry_run"]
        AI["Ask Clara AI Investigator\n(OpenAI / Anthropic / Gemini / Grok /\nOffline Deterministic Planner)"]
        CLI["Typer CLI\n(seed, import-csv, run,\ndry-run, export-bulksheet, ask)"]
    end

    CSV --> PG1 & PG3 & CH1 & CH2 & CH3
    SYN --> PG1 & PG3 & CH1 & CH2 & CH3
    PG2 & PG3 --> Engine
    CH1 & CH2 & CH3 --> Engine
    Engine -->|"Chunked Write + Checksum"| CH4
    Engine -->|"Completed / Failed"| PG4
    CH4 & PG4 --> API & CLI
    CH4 & PG3 --> MCP
    MCP <-->|"fastmcp.Client (4 tools only)"| AI
    AI -->|"POST /v1/agent/ask"| API
```

### Architectural Invariants

1. **Zero Future Data Leakage:** At decision hour $H$, trailing clicks, orders, and attributed revenue are filtered strictly over $[H - 30\text{d}, H)$, intraday spend over $[\text{00:00 UTC}, H)$, and SKU economics from `operational_snapshots` effective at $H$ — never reading present-day `skus` rows during historical replay.
2. **Idempotency & Concurrency Control:** `PostgreSQL run_registry` enforces a transactional single-active-job lock (`409 EXECUTION_CONFLICT` on concurrent writes) while read analytics (`GET /v1/metrics/profitability`, `POST /v1/agent/ask`, MCP tools) execute lock-free against append-only audit tables.
3. **Chunked Write & Recovery Gate:** ClickHouse writes (`bid_decision_log`) must verify exact row counts and canonical SHA-256 checksums before PostgreSQL transitions a run to `completed`. Mid-write failures mark the run `failed` and are rejected by `compare_policy_dry_run` (`409 INCOMPATIBLE_RUNS`).

---

## 2. Guardrail Precedence & Emergency Bypass Pipeline

```mermaid
flowchart TD
    IN["Entity Feature Batch (N x float64)\nTrailing 30d Clicks/Orders + Cluster Fallback"] --> EB["Hierarchical Beta-Binomial Shrinkage\nalpha0 = prior_cvr * M, beta0 = (1-prior_cvr) * M\nposterior_mean = alpha / (alpha + beta)"]
    EB --> RAW["Value-Based Raw Bid\nraw_bid = selected_cvr * AOV * margin * target_profit_factor"]
    RAW --> INV{"1. Inventory Cover\ndays = units / max(sales, 0.1)"}

    INV -->|"days < 3 (Emergency)"| INV_EM["Force min_bid_cents (10c)\nSet EMERGENCY + LOWER_DELTA_BYPASS"]
    INV -->|"3 <= days < 14 (Soft)"| INV_SOFT["Scale bid * (days / 14)\nINVENTORY_THROTTLE"]
    INV -->|"days >= 14"| BUD{"2. Intraday Budget Pacing\nspend / budget > 1.25 * (H/24)"}

    INV_EM --> BUD
    INV_SOFT --> BUD

    BUD -->|"H > 0 & Triggered"| BUD_DAMP["bid = min(bid, prev_bid) * 0.85\nSet BUDGET_CIRCUIT_BREAKER\n+ LOWER_DELTA_BYPASS"]
    BUD -->|"H == 0 (Grace) or OK"| DELTA{"3. +/- 20% Delta Cap\n[prev * 0.80, prev * 1.20]"}
    BUD_DAMP --> DELTA

    DELTA -->|"Bypass Lower Cap if\nEmergency or Budget Breaker"| BND["4. Absolute Clamp [10c, 500c]\nRound Half-Up -> Integer Cents"]
    DELTA -->|"Normal Entity"| BND

    BND --> TRACE["Primary Reason Priority LUT + Full Audit Row\n(INVENTORY_THROTTLE > BUDGET > CLAMP > DELTA > OPTIMAL)"]
```

### Priority Order & Rationale

- **Emergency Inventory Override:** When inventory drops below `3` days of cover, emergency throttling forces the bid to `min_bid_cents` (`10` cents) and bypasses the `-20%` lower delta floor (`LOWER_DELTA_LIMIT`) so a gradual step-down limit can never hold a bid dangerously high on an almost out-of-stock SKU.
- **Explicit Refusal Boundaries:**
  - `projection_status = "unavailable"`: Observational replay steps `v1` and `v2` over frozen history without fabricating counterfactual click/revenue elasticity models. It reports factual historical spend observed under candidate emergency throttles and zero-conversion high-click step-downs instead.
  - `tacos_status = "unavailable"`: Campaign profitability exposes exact `Decimal` ACOS, ROAS, and contribution margin while refusing to hallucinate total-store TACOS.
