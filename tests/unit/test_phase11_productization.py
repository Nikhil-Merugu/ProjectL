from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from adquant.api.main import create_app
from adquant.cli import app as cli_app
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    CampaignRecord,
    EntityUniverseArrays,
    EntityUniverseRow,
    HourlyTelemetryArrays,
    HourlyTelemetryRow,
    OperationalSnapshotArrays,
    OperationalSnapshotRow,
    PolicyRecord,
    ReplayReportRow,
    RunRecord,
    SkuRecord,
    SnapshotRecord,
    compute_decision_checksum,
    compute_telemetry_checksum,
    ensure_utc,
)
from adquant.db.models import (
    PolicyConfig as DbPolicyConfig,
)
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.bulksheet_exporter import BULKSHEET_COLUMNS
from adquant.ingest.csv_importer import parse_amazon_csv_bundle

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _FakePgRepo:
    def __init__(self) -> None:
        self.skus: dict[str, SkuRecord] = {}
        self.campaigns: dict[UUID, CampaignRecord] = {}
        self.snapshots: dict[UUID, SnapshotRecord] = {}
        self.runs: dict[UUID, RunRecord] = {}
        v1 = DbPolicyConfig(prior_strength=20, target_profit_factor=0.8)
        v2 = DbPolicyConfig(prior_strength=40, target_profit_factor=0.7)
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Default",
                config=v1,
                config_digest=v1.digest(),
                is_active=True,
            ),
            "v2": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000002"),
                version="v2",
                name="Candidate",
                config=v2,
                config_digest=v2.digest(),
                is_active=True,
            ),
        }

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def register_policy(
        self,
        *,
        policy_id: UUID,
        version: str,
        name: str,
        config: DbPolicyConfig,
        is_active: bool = True,
    ) -> PolicyRecord:
        existing = self.policies.get(version)
        if existing is not None:
            return existing
        rec = PolicyRecord(
            policy_id=policy_id,
            version=version,
            name=name,
            config=config,
            config_digest=config.digest(),
            is_active=is_active,
        )
        self.policies[version] = rec
        return rec

    async def get_policy(self, version: str) -> PolicyRecord:
        if version not in self.policies:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Policy '{version}' not found")
        return self.policies[version]

    async def upsert_skus(self, skus: Sequence[SkuRecord]) -> None:
        for s in skus:
            self.skus[s.sku_id] = s

    async def upsert_campaigns(self, campaigns: Sequence[CampaignRecord]) -> None:
        for c in campaigns:
            self.campaigns[c.campaign_id] = c

    async def find_snapshot(self, snapshot_id: UUID) -> SnapshotRecord | None:
        return self.snapshots.get(snapshot_id)

    async def delete_snapshot(self, snapshot_id: UUID) -> None:
        self.snapshots.pop(snapshot_id, None)

    async def create_snapshot(self, snapshot: SnapshotRecord) -> SnapshotRecord:
        self.snapshots[snapshot.snapshot_id] = snapshot
        return snapshot

    async def seal_snapshot(
        self,
        *,
        snapshot_id: UUID,
        entity_count: int,
        telemetry_row_count: int,
        checksum: str,
        manifest_json: dict[str, Any],
    ) -> SnapshotRecord:
        snap = self.snapshots[snapshot_id].model_copy(
            update={
                "entity_count": entity_count,
                "telemetry_row_count": telemetry_row_count,
                "checksum": checksum,
                "manifest_json": manifest_json,
                "status": "sealed",
            }
        )
        self.snapshots[snapshot_id] = snap
        return snap

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        if snapshot_id not in self.snapshots:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' not found")
        return self.snapshots[snapshot_id]

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = await self.get_snapshot(snapshot_id)
        if snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Snapshot not sealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        for s in reversed(list(self.snapshots.values())):
            if s.status == "sealed":
                return s
        raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "No sealed snapshot")

    async def acquire_run_lock(
        self,
        *,
        run_id: UUID,
        run_type: str,
        snapshot_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
        random_seed: int,
        request_payload_hash: str,
        policy_version: str | None = None,
        parent_run_id: UUID | None = None,
        idempotency_key: str | None = None,
        reproducibility_manifest: dict[str, Any] | None = None,
    ) -> tuple[RunRecord, bool]:
        if idempotency_key is not None:
            for existing in self.runs.values():
                if existing.idempotency_key == idempotency_key:
                    if existing.request_payload_hash != request_payload_hash:
                        raise AdquantError(ErrorCode.INVALID_INPUT, "Idempotency mismatch")
                    if existing.status == "completed":
                        return existing, True
                    raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Run busy or failed")
        if parent_run_id is None:
            for existing in self.runs.values():
                if existing.status == "running" and existing.parent_run_id is None:
                    raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Active job running")
        rec = RunRecord(
            run_id=run_id,
            parent_run_id=parent_run_id,
            run_type=run_type,  # type: ignore[arg-type]
            status="running",
            policy_version=policy_version,
            snapshot_id=snapshot_id,
            start_ts=ensure_utc(start_ts),
            end_ts=ensure_utc(end_ts),
            random_seed=random_seed,
            idempotency_key=idempotency_key,
            request_payload_hash=request_payload_hash,
            reproducibility_manifest=reproducibility_manifest or {},
        )
        self.runs[run_id] = rec
        return rec, False

    async def complete_run(
        self,
        *,
        run_id: UUID,
        expected_row_count: int,
        actual_row_count: int,
        output_checksum: str,
    ) -> RunRecord:
        upd = self.runs[run_id].model_copy(
            update={
                "status": "completed",
                "expected_row_count": expected_row_count,
                "actual_row_count": actual_row_count,
                "output_checksum": output_checksum,
            }
        )
        self.runs[run_id] = upd
        return upd

    async def fail_run(
        self,
        *,
        run_id: UUID,
        error_code: str,
        error_message: str,
        actual_row_count: int = 0,
    ) -> RunRecord:
        upd = self.runs[run_id].model_copy(
            update={
                "status": "failed",
                "error_code": error_code,
                "error_message": error_message,
                "actual_row_count": actual_row_count,
            }
        )
        self.runs[run_id] = upd
        return upd

    async def get_run(self, run_id: UUID) -> RunRecord:
        if run_id not in self.runs:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Run '{run_id}' not found")
        return self.runs[run_id]

    async def list_snapshots(self, *, limit: int = 50) -> list[SnapshotRecord]:
        return list(reversed(list(self.snapshots.values())))[:limit]

    async def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        return list(reversed(list(self.runs.values())))[:limit]


class _FakeChRepo:
    def __init__(self) -> None:
        self.eu: dict[UUID, list[EntityUniverseRow]] = {}
        self.op: dict[UUID, list[OperationalSnapshotRow]] = {}
        self.tel: dict[UUID, list[HourlyTelemetryRow]] = {}
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}
        self.replay_reports: dict[UUID, ReplayReportRow] = {}

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
        self.eu.pop(snapshot_id, None)
        self.op.pop(snapshot_id, None)
        self.tel.pop(snapshot_id, None)

    async def insert_entity_universe(
        self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.eu[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="ok")

    async def insert_operational_snapshots(
        self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.op[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="ok")

    async def insert_hourly_telemetry(
        self, snapshot_id: UUID, rows: Sequence[HourlyTelemetryRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.tel[snapshot_id] = r
        return BatchVerificationResult(
            expected_rows=len(r),
            verified_rows=len(r),
            checksum=compute_telemetry_checksum(r),
        )

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        rows = sorted(self.eu.get(snapshot_id, []), key=lambda x: (x.campaign_id, x.search_term))
        return EntityUniverseArrays(
            campaign_ids=[r.campaign_id for r in rows],
            search_terms=[r.search_term for r in rows],
            sku_ids=[r.sku_id for r in rows],
            cluster_ids=[r.cluster_id for r in rows],
            is_thin_data=np.array([r.is_thin_data for r in rows], dtype=bool),
            initial_bid_cents=np.array([r.initial_bid_cents for r in rows], dtype=np.float64),
        )

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        rows = [
            r
            for r in self.tel.get(snapshot_id, [])
            if s_utc <= ensure_utc(r.hour_ts) < e_utc
        ]
        return HourlyTelemetryArrays(
            hour_ts=[r.hour_ts for r in rows],
            campaign_ids=[r.campaign_id for r in rows],
            search_terms=[r.search_term for r in rows],
            sku_ids=[r.sku_id for r in rows],
            cluster_ids=[r.cluster_id for r in rows],
            impressions=np.array([r.impressions for r in rows], dtype=np.uint32),
            clicks=np.array([r.clicks for r in rows], dtype=np.uint32),
            orders=np.array([r.orders for r in rows], dtype=np.uint32),
            spend_cents=np.array([r.spend_cents for r in rows], dtype=np.uint64),
            revenue_cents=np.array([r.revenue_cents for r in rows], dtype=np.uint64),
        )

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        rows = [
            r
            for r in self.op.get(snapshot_id, [])
            if s_utc <= ensure_utc(r.effective_hour_ts) < e_utc
        ]
        return OperationalSnapshotArrays(
            sku_ids=[r.sku_id for r in rows],
            campaign_ids=[r.campaign_id for r in rows],
            effective_hour_ts=[r.effective_hour_ts for r in rows],
            price_cents=np.array([r.price_cents for r in rows], dtype=np.int64),
            cogs_cents=np.array([r.cogs_cents for r in rows], dtype=np.int64),
            fulfillment_fee_cents=np.array([r.fulfillment_fee_cents for r in rows], dtype=np.int64),
            margin_fraction=np.array([r.margin_fraction for r in rows], dtype=np.float64),
            inventory_units=np.array([r.inventory_units for r in rows], dtype=np.uint64),
            avg_daily_sales=np.array([r.avg_daily_sales for r in rows], dtype=np.float64),
            daily_budget_cents=np.array([r.daily_budget_cents for r in rows], dtype=np.uint64),
            campaign_statuses=[r.campaign_status for r in rows],
        )

    async def read_operational_snapshots_at_hour(
        self, snapshot_id: UUID, decision_hour: datetime
    ) -> OperationalSnapshotArrays:
        return await self.read_operational_snapshots_arrays(
            snapshot_id, decision_hour, decision_hour + timedelta(hours=1)
        )

    async def read_prior_run_bids(
        self, run_id: UUID, decision_hour: datetime
    ) -> dict[tuple[UUID, str], float]:
        _ = (run_id, decision_hour)
        return {}

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.decisions[run_id] = r
        return BatchVerificationResult(
            expected_rows=len(r),
            verified_rows=len(r),
            checksum=compute_decision_checksum(r),
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.decisions.get(run_id, []))

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        self.replay_reports[report.comparison_run_id] = report

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        return self.replay_reports.get(comparison_run_id)

    async def campaign_exists_in_snapshot(self, snapshot_id: UUID, campaign_id: UUID) -> bool:
        return any(r.campaign_id == campaign_id for r in self.eu.get(snapshot_id, []))

    async def read_campaign_hourly_financials(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlyFinancialRow]:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        margin_map = {
            (ensure_utc(o.effective_hour_ts), o.sku_id, o.campaign_id): float(o.margin_fraction)
            for o in self.op.get(snapshot_id, [])
        }
        agg: dict[tuple[datetime, str], list[int]] = {}
        for r in self.tel.get(snapshot_id, []):
            hr = ensure_utc(r.hour_ts)
            if r.campaign_id == campaign_id and s_utc <= hr < e_utc:
                acc = agg.setdefault((hr, r.sku_id), [0, 0, 0, 0, 0])
                acc[0] += r.impressions
                acc[1] += r.clicks
                acc[2] += r.orders
                acc[3] += r.spend_cents
                acc[4] += r.revenue_cents
        return [
            CampaignHourlyFinancialRow(
                hour_ts=hr,
                sku_id=sku,
                impressions=v[0],
                clicks=v[1],
                orders=v[2],
                spend_cents=v[3],
                revenue_cents=v[4],
                historical_margin_fraction=margin_map.get((hr, sku, campaign_id), 0.35),
            )
            for (hr, sku), v in sorted(agg.items())
        ]

    async def read_campaign_hourly_spend_and_clicks(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlySpendRow]:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        agg: dict[datetime, list[int]] = {}
        for r in self.tel.get(snapshot_id, []):
            hr = ensure_utc(r.hour_ts)
            if r.campaign_id == campaign_id and s_utc <= hr < e_utc:
                acc = agg.setdefault(hr, [0, 0])
                acc[0] += r.spend_cents
                acc[1] += r.clicks
        return [
            CampaignHourlySpendRow(hour_ts=hr, spend_cents=v[0], clicks=v[1])
            for hr, v in sorted(agg.items())
        ]

    async def read_campaign_hourly_decision_reasons(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> dict[datetime, list[str]]:
        _ = snapshot_id
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        out: dict[datetime, set[str]] = {}
        for rows in self.decisions.values():
            for r in rows:
                hr = ensure_utc(r.decision_hour)
                if r.campaign_id == campaign_id and s_utc <= hr < e_utc:
                    out.setdefault(hr, set()).add(r.primary_reason)
        return {hr: sorted(rs) for hr, rs in out.items()}

    async def query_bid_decisions_for_attribution(
        self,
        *,
        sku_id: str,
        search_term: str,
        decision_hour: datetime,
        campaign_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[BidDecisionRow]:
        h_utc = ensure_utc(decision_hour)
        out: list[BidDecisionRow] = []
        for rows in self.decisions.values():
            for r in rows:
                if (
                    r.sku_id == sku_id
                    and r.search_term == search_term
                    and ensure_utc(r.decision_hour) == h_utc
                    and (campaign_id is None or r.campaign_id == campaign_id)
                    and (run_id is None or r.run_id == run_id)
                ):
                    out.append(r)
        return out


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_parse_examples_csv_bundle_preserves_thin_data_and_conserves_totals() -> None:
    root = _repo_root()
    str_csv = (root / "examples" / "amazon_search_term_report.csv").read_text(encoding="utf-8")
    econ_csv = (root / "examples" / "sku_unit_economics.csv").read_text(encoding="utf-8")

    parsed = parse_amazon_csv_bundle(search_term_csv=str_csv, sku_economics_csv=econ_csv)
    assert parsed.snapshot.status == "sealed"
    assert len(parsed.skus) == 4
    assert len(parsed.campaigns) == 4
    assert len(parsed.entity_universe) == 12
    assert any(e.is_thin_data for e in parsed.entity_universe)
    assert all(0 <= row.orders <= row.clicks for row in parsed.hourly_telemetry)


def test_csv_importer_clamps_multiunit_orders_and_rejects_invalid_currency() -> None:
    root = _repo_root()
    econ_csv = (root / "examples" / "sku_unit_economics.csv").read_text(encoding="utf-8")

    # Real-world multi-unit orders > clicks -> clamp orders <= clicks with explicit warning
    multi_unit = (
        "Start Date,End Date,Currency,Campaign Name,Ad Group Name,Targeting,Match Type,"
        "Customer Search Term,Impressions,Clicks,Spend,7 Day Total Sales,7 Day Total Orders (#)\n"
        "2026-05-01,2026-05-01,USD,SP - Espresso Grinder Pro,Core,t,EXACT,"
        "term,100,2,1.50,149.99,5\n"
    )
    clamped = parse_amazon_csv_bundle(search_term_csv=multi_unit, sku_economics_csv=econ_csv)
    assert clamped.warnings
    assert all(row.orders <= row.clicks for row in clamped.hourly_telemetry)

    # Non-USD currency -> strict INVALID_INPUT rejection
    bad_eur = (
        "Start Date,End Date,Currency,Campaign Name,Ad Group Name,Targeting,Match Type,"
        "Customer Search Term,Impressions,Clicks,Spend,7 Day Total Sales,7 Day Total Orders (#)\n"
        "2026-05-01,2026-05-01,EUR,SP - Espresso Grinder Pro,Core,t,EXACT,"
        "term,100,2,1.50,149.99,1\n"
    )
    with pytest.raises(AdquantError) as exc:
        parse_amazon_csv_bundle(search_term_csv=bad_eur, sku_economics_csv=econ_csv)
    assert exc.value.code == ErrorCode.INVALID_INPUT


def test_end_to_end_csv_to_replay_to_bulksheet_and_web_ui() -> None:
    pg = _FakePgRepo()
    ch = _FakeChRepo()
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]

    with TestClient(app) as client:
        # 1. Web UI HTML renders cleanly with all 4 Phase 11.1 tabs + onboarding controls
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Load Sample Amazon Report (examples/)" in r_ui.text
        assert "Bid Recommendations &amp; Audit Inspector" in r_ui.text
        assert "Policy Replay &amp; Diff (v1 vs v2)" in r_ui.text
        assert "Campaign Profitability &amp; Anomalies" in r_ui.text
        assert "Ask Clara AI Assistant" in r_ui.text

        # 2. Import bundled examples via JSON route
        r_ingest = client.post("/v1/ingest/upload", json={"use_bundled_examples": True})
        assert r_ingest.status_code == 200
        ingest_data = r_ingest.json()
        snapshot_id = ingest_data["snapshot_id"]
        assert ingest_data["status"] == "sealed"
        assert ingest_data["entity_count"] == 12
        assert ingest_data["thin_entity_count"] >= 2

        # 3. Also test /v1/ingest/csv backward-compatible multipart path
        root = _repo_root()
        r_multi = client.post(
            "/v1/ingest/csv",
            files={
                "search_term_file": (
                    "amazon_search_term_report.csv",
                    (root / "examples" / "amazon_search_term_report.csv").read_bytes(),
                    "text/csv",
                ),
                "sku_economics_file": (
                    "sku_unit_economics.csv",
                    (root / "examples" / "sku_unit_economics.csv").read_bytes(),
                    "text/csv",
                ),
            },
            data={"snapshot_name": "multipart-demo", "replace": "true"},
        )
        assert r_multi.status_code == 200
        assert r_multi.json()["status"] == "sealed"

        # Verify listing endpoints
        assert len(client.get("/v1/snapshots").json()) >= 1

        # 4. Run v1 vs v2 dry-run replay on CSV-ingested snapshot
        r_dry = client.post(
            "/v1/dry-run",
            json={
                "baseline_policy_version": "v1",
                "candidate_policy_version": "v2",
                "snapshot_id": snapshot_id,
                "random_seed": 42,
            },
        )
        assert r_dry.status_code == 200
        dry = r_dry.json()
        assert dry["projection_status"] == "unavailable"
        assert dry["changed_decision_count"] > 0
        impact = dry["observational_guardrail_impact"]
        assert impact is not None
        assert impact["emergency_inventory_entity_hours"] > 0
        assert impact["emergency_inventory_observed_spend_cents"] > 0
        assert impact["low_inventory_protected_hours"] >= impact["emergency_inventory_entity_hours"]
        assert impact["zero_conv_high_click_lowered_entity_hours"] > 0
        assert impact["zero_conv_high_click_observed_spend_cents"] > 0

        cand_run_id = dry["candidate_run_id"]
        assert len(client.get("/v1/runs").json()) >= 3

        # 5. Fetch paginated & filtered decisions table endpoint
        r_dec = client.get(
            f"/v1/runs/{cand_run_id}/decisions",
            params={"primary_reason": "INVENTORY_THROTTLE"},
        )
        assert r_dec.status_code == 200
        dec_payload = r_dec.json()
        assert dec_payload["total"] > 0
        assert len(dec_payload["items"]) > 0

        # 6. Export Seller Central Bulksheet CSV & XLSX
        r_bulk = client.get(f"/v1/runs/{cand_run_id}/export-bulksheet")
        assert r_bulk.status_code == 200
        assert "attachment;" in r_bulk.headers["content-disposition"]
        parsed_csv = list(csv.reader(io.StringIO(r_bulk.text)))
        assert tuple(parsed_csv[0]) == BULKSHEET_COLUMNS
        assert len(parsed_csv) == 13

        grinder_rows = [
            row for row in parsed_csv[1:] if row[4] == "SP - Espresso Grinder Pro"
        ]
        assert len(grinder_rows) == 3
        assert all(row[8] == "0.10" and row[10] == "INVENTORY_THROTTLE" for row in grinder_rows)

        r_xlsx = client.get(
            f"/v1/runs/{cand_run_id}/export-bulksheet", params={"format": "xlsx"}
        )
        assert r_xlsx.status_code == 200
        assert r_xlsx.headers["content-disposition"].endswith('.xlsx"')

        # 7. Ask Clara via POST /v1/agent/ask on the imported replay
        r_ask = client.post(
            "/v1/agent/ask",
            json={
                "question": "Compare policy v1 vs v2 dry-run impact",
                "baseline_run_id": dry["baseline_run_id"],
                "candidate_run_id": dry["candidate_run_id"],
            },
        )
        assert r_ask.status_code == 200
        ask_data = r_ask.json()
        assert ask_data["tool_traces"][0]["tool_name"] == "compare_policy_dry_run"
        assert "projection_status=unavailable" in ask_data["answer"]


def test_cli_exposes_phase11_commands() -> None:
    res = runner.invoke(
        cli_app,
        ["--help"],
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert res.exit_code == 0
    clean = _ANSI_RE.sub("", res.stdout)
    assert "import-file" in clean
    assert "import-csv" in clean
    assert "export-bulksheet" in clean
    assert "ask" in clean

    res_ask_help = runner.invoke(
        cli_app,
        ["ask", "--help"],
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert res_ask_help.exit_code == 0
    clean_ask_help = _ANSI_RE.sub("", res_ask_help.stdout)
    assert "--snapshot" in clean_ask_help
    assert "--campaign-id" in clean_ask_help
    assert "--run-id" in clean_ask_help
    assert "--mode" in clean_ask_help

    res_ask = runner.invoke(
        cli_app,
        ["ask", "What is campaign TACOS?", "--mode", "deterministic"],
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert res_ask.exit_code == 0
    assert "tacos_status=unavailable" in res_ask.stdout
