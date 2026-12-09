from __future__ import annotations

import base64
import csv
import io
import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from openpyxl import Workbook

from adquant.agent.models import ProviderName
from adquant.agent.schema_mapper import (
    propose_column_mapping,
    validate_proposed_mapping_against_samples,
)
from adquant.api.main import create_app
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
from adquant.ingest.csv_importer import extract_tabular_preview
from adquant.ingest.models import ColumnFieldProposal
from adquant.mcp.server import create_mcp_server


class _Phase13PgRepo:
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
        manifest_json: dict[str, Any] | None = None,
    ) -> SnapshotRecord:
        upd = self.snapshots[snapshot_id].model_copy(
            update={
                "status": "sealed",
                "entity_count": entity_count,
                "telemetry_row_count": telemetry_row_count,
                "checksum": checksum,
                "manifest_json": manifest_json or {},
            }
        )
        self.snapshots[snapshot_id] = upd
        return upd

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = self.snapshots.get(snapshot_id)
        if snap is None or snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, f"Snapshot '{snapshot_id}' unsealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        for s in reversed(list(self.snapshots.values())):
            if s.status == "sealed":
                return s
        raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "No sealed snapshot")

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        return await self.verify_snapshot_sealed(snapshot_id)

    async def list_snapshots(self, *, limit: int = 50) -> list[SnapshotRecord]:
        return list(reversed(list(self.snapshots.values())))[:limit]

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

    async def fail_run(self, *, run_id: UUID, error_message: str) -> RunRecord:
        upd = self.runs[run_id].model_copy(
            update={"status": "failed", "error_message": error_message}
        )
        self.runs[run_id] = upd
        return upd

    async def get_run(self, run_id: UUID) -> RunRecord:
        if run_id not in self.runs:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Run '{run_id}' not found")
        return self.runs[run_id]

    async def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        return list(reversed(list(self.runs.values())))[:limit]


class _Phase13ChRepo:
    def __init__(self) -> None:
        self.eu_rows: dict[UUID, list[EntityUniverseRow]] = {}
        self.op_rows: dict[UUID, list[OperationalSnapshotRow]] = {}
        self.tel_rows: dict[UUID, list[HourlyTelemetryRow]] = {}
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}
        self.replay_reports: dict[UUID, ReplayReportRow] = {}

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
        self.eu_rows.pop(snapshot_id, None)
        self.op_rows.pop(snapshot_id, None)
        self.tel_rows.pop(snapshot_id, None)

    async def insert_entity_universe(
        self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.eu_rows[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="eu")

    async def insert_operational_snapshots(
        self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.op_rows[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="op")

    async def insert_hourly_telemetry(
        self, snapshot_id: UUID, rows: Sequence[HourlyTelemetryRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.tel_rows[snapshot_id] = r
        return BatchVerificationResult(
            expected_rows=len(r),
            verified_rows=len(r),
            checksum=compute_telemetry_checksum(r),
        )

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        rows = sorted(
            self.eu_rows.get(snapshot_id, []),
            key=lambda e: (str(e.campaign_id), e.search_term),
        )
        return EntityUniverseArrays(
            campaign_ids=[e.campaign_id for e in rows],
            search_terms=[e.search_term for e in rows],
            sku_ids=[e.sku_id for e in rows],
            cluster_ids=[e.cluster_id for e in rows],
            is_thin_data=np.array([e.is_thin_data for e in rows], dtype=bool),
            initial_bid_cents=np.array([e.initial_bid_cents for e in rows], dtype=np.float64),
        )

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        keep = [
            t for t in self.tel_rows.get(snapshot_id, []) if s_utc <= ensure_utc(t.hour_ts) < e_utc
        ]
        return HourlyTelemetryArrays(
            hour_ts=[t.hour_ts for t in keep],
            campaign_ids=[t.campaign_id for t in keep],
            search_terms=[t.search_term for t in keep],
            sku_ids=[t.sku_id for t in keep],
            cluster_ids=[t.cluster_id for t in keep],
            impressions=np.array([t.impressions for t in keep], dtype=np.uint32),
            clicks=np.array([t.clicks for t in keep], dtype=np.uint32),
            orders=np.array([t.orders for t in keep], dtype=np.uint32),
            spend_cents=np.array([t.spend_cents for t in keep], dtype=np.uint64),
            revenue_cents=np.array([t.revenue_cents for t in keep], dtype=np.uint64),
        )

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        keep = [
            o
            for o in self.op_rows.get(snapshot_id, [])
            if s_utc <= ensure_utc(o.effective_hour_ts) < e_utc
        ]
        return OperationalSnapshotArrays(
            sku_ids=[o.sku_id for o in keep],
            campaign_ids=[o.campaign_id for o in keep],
            effective_hour_ts=[o.effective_hour_ts for o in keep],
            price_cents=np.array([o.price_cents for o in keep], dtype=np.int64),
            cogs_cents=np.array([o.cogs_cents for o in keep], dtype=np.int64),
            fulfillment_fee_cents=np.array(
                [o.fulfillment_fee_cents for o in keep], dtype=np.int64
            ),
            margin_fraction=np.array([o.margin_fraction for o in keep], dtype=np.float64),
            inventory_units=np.array([o.inventory_units for o in keep], dtype=np.uint64),
            avg_daily_sales=np.array([o.avg_daily_sales for o in keep], dtype=np.float64),
            daily_budget_cents=np.array([o.daily_budget_cents for o in keep], dtype=np.uint64),
            campaign_statuses=[o.campaign_status for o in keep],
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
            expected_rows=len(r), verified_rows=len(r), checksum=compute_decision_checksum(r)
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.decisions.get(run_id, []))

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        self.replay_reports[report.comparison_run_id] = report

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        return self.replay_reports.get(comparison_run_id)

    async def campaign_exists_in_snapshot(self, snapshot_id: UUID, campaign_id: UUID) -> bool:
        return campaign_id in {e.campaign_id for e in self.eu_rows.get(snapshot_id, [])}

    async def read_campaign_hourly_financials(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlyFinancialRow]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return []

    async def read_campaign_hourly_spend_and_clicks(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlySpendRow]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return []

    async def read_campaign_hourly_decision_reasons(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> dict[datetime, list[str]]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return {}

    async def query_bid_decisions_for_attribution(self, **kwargs: Any) -> list[BidDecisionRow]:
        _ = kwargs
        return []


def _to_csv_bytes(headers: list[str], rows: list[list[str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _to_xlsx_bytes(headers: list[str], rows: list[list[str]], title: str = "Report") -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = title
    ws.append(headers)
    for row in rows:
        ws.append(row)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


_STANDARD_HEADERS = [
    "Date",
    "Campaign Name",
    "Ad Group Name",
    "Customer Search Term",
    "Impressions",
    "Clicks",
    "Spend",
    "7 Day Total Sales",
    "7 Day Total Orders (#)",
]

_GERMAN_HEADERS = [
    "Datum",
    "Kampagnenname",
    "Anzeigengruppe",
    "Suchbegriff",
    "Impressionen",
    "Klicks",
    "Ausgaben",
    "Umsatz",
    "Bestellungen",
]

_AGENCY_HEADERS = [
    "Start Date",
    "Campaign",
    "Ad Group",
    "Keyword Text",
    "Views",
    "Clicks",
    "Total Cost ($)",
    "Revenue",
    "Purchases",
]

_BASE_DATA_ROWS: list[list[str]] = [
    [
        "2026-05-01",
        "SP | Espresso Grinder",
        "Exact Core",
        "burr coffee grinder",
        "420",
        "28",
        "$22.40",
        "$189.00",
        "4",
    ],
    [
        "2026-05-01",
        "SP | Espresso Grinder",
        "Exact Core",
        "manual espresso mill",
        "150",
        "4",
        "$3.20",
        "$0.00",
        "0",
    ],
    [
        "2026-05-15",
        "SP | Espresso Grinder",
        "Exact Core",
        "burr coffee grinder",
        "460",
        "32",
        "$25.60",
        "$236.25",
        "5",
    ],
    [
        "2026-05-15",
        "SP | Espresso Grinder",
        "Exact Core",
        "quiet burr grinder",
        "95",
        "3",
        "$2.40",
        "$0.00",
        "0",
    ],
    [
        "2026-06-01",
        "SP | Espresso Grinder",
        "Exact Core",
        "burr coffee grinder",
        "510",
        "35",
        "$28.00",
        "$283.50",
        "6",
    ],
    [
        "2026-06-01",
        "SP | Espresso Grinder",
        "Exact Core",
        "manual espresso mill",
        "80",
        "2",
        "$1.60",
        "$0.00",
        "0",
    ],
]


def test_extract_tabular_preview_fast_path_and_3_row_cap() -> None:
    ex_bytes = (
        Path(__file__).resolve().parents[2] / "examples" / "amazon_search_term_report.csv"
    ).read_bytes()
    exact = extract_tabular_preview("amazon_search_term_report.csv", ex_bytes, max_rows=3)
    assert exact.mapping_status == "exact_match"
    assert len(exact.sample_rows) == 3

    de_bytes = _to_csv_bytes(_GERMAN_HEADERS, _BASE_DATA_ROWS)
    de_prev = extract_tabular_preview("de_report.csv", de_bytes, max_rows=3)
    assert de_prev.mapping_status == "needs_mapping_proposal"
    assert len(de_prev.sample_rows) == 3
    assert de_prev.total_rows_sampled_from == len(_BASE_DATA_ROWS)
    assert de_prev.headers == _GERMAN_HEADERS


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
@pytest.mark.asyncio
async def test_offline_heuristic_resolves_german_and_agency_headers(fmt: str) -> None:
    if fmt == "csv":
        de_bytes = _to_csv_bytes(_GERMAN_HEADERS, _BASE_DATA_ROWS)
        ag_bytes = _to_csv_bytes(_AGENCY_HEADERS, _BASE_DATA_ROWS)
        de_name, ag_name = "german_report.csv", "agency_report.csv"
    else:
        de_bytes = _to_xlsx_bytes(_GERMAN_HEADERS, _BASE_DATA_ROWS, "Search Term Bericht")
        ag_bytes = _to_xlsx_bytes(_AGENCY_HEADERS, _BASE_DATA_ROWS, "Agency Search Report")
        de_name, ag_name = "german_report.xlsx", "agency_report.xlsx"

    de_prop = await propose_column_mapping(
        report_bytes=de_bytes,
        report_filename=de_name,
        llm_provider="deterministic",
    )
    assert de_prop.mapping_status == "needs_mapping_proposal"
    assert de_prop.mapper_mode == "deterministic_heuristic"
    assert de_prop.detected_language == "de"
    assert de_prop.sample_invariants_valid is True
    assert not de_prop.unmapped_required_fields
    assert de_prop.simple_mapping["campaign_name"] == "Kampagnenname"
    assert de_prop.simple_mapping["search_term"] == "Suchbegriff"
    assert de_prop.simple_mapping["impressions"] == "Impressionen"
    assert de_prop.simple_mapping["clicks"] == "Klicks"
    assert de_prop.simple_mapping["spend"] == "Ausgaben"
    assert de_prop.simple_mapping["sales"] == "Umsatz"
    assert de_prop.simple_mapping["orders"] == "Bestellungen"
    assert de_prop.simple_mapping["start_date"] == "Datum"
    assert de_prop.simple_mapping["end_date"] == "Datum"

    ag_prop = await propose_column_mapping(
        report_bytes=ag_bytes,
        report_filename=ag_name,
        llm_provider="deterministic",
    )
    assert ag_prop.sample_invariants_valid is True
    assert not ag_prop.unmapped_required_fields
    assert ag_prop.simple_mapping["campaign_name"] == "Campaign"
    assert ag_prop.simple_mapping["search_term"] == "Keyword Text"
    assert ag_prop.simple_mapping["impressions"] == "Views"
    assert ag_prop.simple_mapping["clicks"] == "Clicks"
    assert ag_prop.simple_mapping["spend"] == "Total Cost ($)"
    assert ag_prop.simple_mapping["sales"] == "Revenue"
    assert ag_prop.simple_mapping["orders"] == "Purchases"
    assert ag_prop.simple_mapping["start_date"] == "Start Date"


@pytest.mark.parametrize(
    ("provider", "model", "secret"),
    [
        ("gemini", "gemini-2.5-flash", "AIzaSyPhase13TestSecret111"),
        ("openai", "gpt-4.1", "sk-proj-phase13testsecret222"),
        ("anthropic", "claude-sonnet-4-5", "sk-ant-phase13testsecret333"),
        ("grok", "grok-3-mini", "xai-phase13testsecret444"),
    ],
)
@pytest.mark.asyncio
async def test_llm_schema_mapper_sends_only_3_sample_rows_and_catches_inverted_invariants(
    provider: ProviderName,
    model: str,
    secret: str,
) -> None:
    de_bytes = _to_csv_bytes(_GERMAN_HEADERS, _BASE_DATA_ROWS)
    captured_payload: dict[str, Any] = {}

    def _valid_mapping_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        raw_txt = json.dumps(captured_payload)
        # Guarantee full 6-row file was NOT sent; only 3 sample rows!
        assert "quiet burr grinder" not in raw_txt
        assert "burr coffee grinder" in raw_txt
        mapping_json = json.dumps(
            {
                "detected_language": "de",
                "currency_symbol": "$",
                "mappings": {
                    "campaign_name": {"source_column": "Kampagnenname", "confidence": 0.99},
                    "search_term": {"source_column": "Suchbegriff", "confidence": 0.99},
                    "impressions": {"source_column": "Impressionen", "confidence": 0.99},
                    "clicks": {"source_column": "Klicks", "confidence": 0.99},
                    "spend": {"source_column": "Ausgaben", "confidence": 0.98},
                    "sales": {"source_column": "Umsatz", "confidence": 0.98},
                    "orders": {"source_column": "Bestellungen", "confidence": 0.98},
                    "start_date": {"source_column": "Datum", "confidence": 0.97},
                    "end_date": {"source_column": "Datum", "confidence": 0.97},
                },
            }
        )
        if provider == "gemini":
            body: dict[str, Any] = {
                "candidates": [{"content": {"role": "model", "parts": [{"text": mapping_json}]}}]
            }
        elif provider == "anthropic":
            body = {"content": [{"type": "text", "text": mapping_json}]}
        else:
            body = {"choices": [{"message": {"role": "assistant", "content": mapping_json}}]}
        return httpx.Response(200, request=request, json=body)

    res_ok = await propose_column_mapping(
        report_bytes=de_bytes,
        report_filename="german.csv",
        llm_provider=provider,
        llm_model=model,
        llm_api_key=secret,
        http_transport=httpx.MockTransport(_valid_mapping_handler),
    )
    assert res_ok.mapper_mode == "llm"
    assert res_ok.provider == provider
    assert res_ok.model == model
    assert res_ok.sample_invariants_valid is True
    assert res_ok.simple_mapping["spend"] == "Ausgaben"

    # Now mock an LLM returning INVERTED Impressions <-> Clicks (violates impressions >= clicks)
    def _inverted_handler(request: httpx.Request) -> httpx.Response:
        bad_json = json.dumps(
            {
                "detected_language": "de",
                "currency_symbol": "$",
                "mappings": {
                    "campaign_name": {"source_column": "Kampagnenname", "confidence": 0.99},
                    "search_term": {"source_column": "Suchbegriff", "confidence": 0.99},
                    "impressions": {"source_column": "Klicks", "confidence": 0.95},
                    "clicks": {"source_column": "Impressionen", "confidence": 0.95},
                    "spend": {"source_column": "Ausgaben", "confidence": 0.98},
                    "sales": {"source_column": "Umsatz", "confidence": 0.98},
                    "orders": {"source_column": "Bestellungen", "confidence": 0.98},
                    "start_date": {"source_column": "Datum", "confidence": 0.97},
                    "end_date": {"source_column": "Datum", "confidence": 0.97},
                },
            }
        )
        if provider == "gemini":
            body = {"candidates": [{"content": {"role": "model", "parts": [{"text": bad_json}]}}]}
        elif provider == "anthropic":
            body = {"content": [{"type": "text", "text": bad_json}]}
        else:
            body = {"choices": [{"message": {"role": "assistant", "content": bad_json}}]}
        return httpx.Response(200, request=request, json=body)

    res_bad = await propose_column_mapping(
        report_bytes=de_bytes,
        report_filename="german.csv",
        llm_provider=provider,
        llm_model=model,
        llm_api_key=secret,
        http_transport=httpx.MockTransport(_inverted_handler),
    )
    assert res_bad.sample_invariants_valid is False
    assert any("impressions >= clicks" in w.lower() for w in res_bad.validation_warnings)
    assert res_bad.mappings["impressions"].confidence <= 0.3
    assert res_bad.mappings["clicks"].confidence <= 0.3


def test_sample_invariant_validator_direct_rejection() -> None:
    prev = extract_tabular_preview(
        "german.csv", _to_csv_bytes(_GERMAN_HEADERS, _BASE_DATA_ROWS), max_rows=3
    )
    bad_proposals = {
        "campaign_name": ColumnFieldProposal(source_column="Kampagnenname", confidence=0.9),
        "search_term": ColumnFieldProposal(source_column="Suchbegriff", confidence=0.9),
        "impressions": ColumnFieldProposal(source_column="Klicks", confidence=0.9),
        "clicks": ColumnFieldProposal(source_column="Impressionen", confidence=0.9),
        "spend": ColumnFieldProposal(source_column="Ausgaben", confidence=0.9),
        "sales": ColumnFieldProposal(source_column="Umsatz", confidence=0.9),
        "orders": ColumnFieldProposal(source_column="Bestellungen", confidence=0.9),
        "start_date": ColumnFieldProposal(source_column="Datum", confidence=0.9),
    }
    _props, _unmapped, warnings, valid = validate_proposed_mapping_against_samples(
        proposals=bad_proposals,
        sample_rows=prev.sample_rows,
        headers=prev.headers,
    )
    assert valid is False
    assert any("impressions >= clicks" in w.lower() for w in warnings)


@pytest.mark.asyncio
async def test_mcp_propose_spreadsheet_schema_and_bit_identical_ingestion_parity() -> None:
    std_csv = _to_csv_bytes(_STANDARD_HEADERS, _BASE_DATA_ROWS)
    de_xlsx = _to_xlsx_bytes(_GERMAN_HEADERS, _BASE_DATA_ROWS, "Search Term Bericht")
    ag_csv = _to_csv_bytes(_AGENCY_HEADERS, _BASE_DATA_ROWS)

    pg = _Phase13PgRepo()
    ch = _Phase13ChRepo()

    # 1. MCP read-only `propose_spreadsheet_schema` works via FastMCP with zero DB mutation
    mcp_srv = create_mcp_server(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]
    async with Client(mcp_srv) as mcp_client:
        tools = {t.name for t in await mcp_client.list_tools()}
        assert "propose_spreadsheet_schema" in tools
        mcp_out = await mcp_client.call_tool(
            "propose_spreadsheet_schema",
            {
                "report_b64": base64.b64encode(de_xlsx).decode("ascii"),
                "report_filename": "de_agency.xlsx",
            },
        )
        mcp_json = json.loads(mcp_out.content[0].text)
        assert mcp_json["detected_language"] == "de"
        assert mcp_json["sample_invariants_valid"] is True
        assert mcp_json["simple_mapping"]["spend"] == "Ausgaben"
        assert len(pg.snapshots) == 0

    # 2. HTTP Inspect -> Approve Mapping & Confirm-and-Run parity test
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]
    with TestClient(app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Confirm Column Mapping &amp; Unit Economics" in r_ui.text
        assert "Approve Mapping &amp; Run Engine" in r_ui.text

        # Standard file inspect -> no mapping confirmation needed
        r_std_insp = client.post(
            "/v1/ingest/inspect",
            files={"report_file": ("standard.csv", std_csv, "text/csv")},
        )
        assert r_std_insp.status_code == 200
        assert r_std_insp.json()["needs_column_mapping_confirmation"] is False

        # German .xlsx inspect -> needs_column_mapping_confirmation=True + DB untouched
        r_de_insp = client.post(
            "/v1/ingest/inspect",
            files={"report_file": ("de.xlsx", de_xlsx, "application/octet-stream")},
        )
        assert r_de_insp.status_code == 200
        de_insp = r_de_insp.json()
        assert de_insp["needs_column_mapping_confirmation"] is True
        assert de_insp["needs_economics_confirmation"] is True
        assert de_insp["proposed_column_mapping"]["detected_language"] == "de"
        assert len(pg.snapshots) == 0
        de_approved_map = de_insp["proposed_column_mapping"]["simple_mapping"]

        # Agency .csv inspect -> needs_column_mapping_confirmation=True
        r_ag_insp = client.post(
            "/v1/ingest/inspect",
            files={"report_file": ("agency.csv", ag_csv, "text/csv")},
        )
        assert r_ag_insp.status_code == 200
        ag_insp = r_ag_insp.json()
        assert ag_insp["needs_column_mapping_confirmation"] is True
        ag_approved_map = ag_insp["proposed_column_mapping"]["simple_mapping"]

        # Run confirm-and-run identically across Standard, German .xlsx, and Agency .csv
        r_std_run = client.post(
            "/v1/ingest/confirm-and-run",
            files={"report_file": ("standard.csv", std_csv, "text/csv")},
            data={
                "snapshot_name": "parity-shared",
                "default_price": "52.00",
                "default_margin_pct": "42.0",
                "default_inventory_units": "120",
                "default_daily_budget": "100.00",
            },
        )
        r_de_run = client.post(
            "/v1/ingest/confirm-and-run",
            files={"report_file": ("de.xlsx", de_xlsx, "application/octet-stream")},
            data={
                "snapshot_name": "parity-shared",
                "column_mapping": json.dumps(de_approved_map),
                "default_price": "52.00",
                "default_margin_pct": "42.0",
                "default_inventory_units": "120",
                "default_daily_budget": "100.00",
            },
        )
        r_ag_run = client.post(
            "/v1/ingest/confirm-and-run",
            files={"report_file": ("agency.csv", ag_csv, "text/csv")},
            data={
                "snapshot_name": "parity-shared",
                "column_mapping": json.dumps(ag_approved_map),
                "default_price": "52.00",
                "default_margin_pct": "42.0",
                "default_inventory_units": "120",
                "default_daily_budget": "100.00",
            },
        )
        assert r_std_run.status_code == 200
        assert r_de_run.status_code == 200
        assert r_ag_run.status_code == 200

        std_out = r_std_run.json()
        de_out = r_de_run.json()
        ag_out = r_ag_run.json()

        assert std_out["snapshot"]["snapshot_id"] == de_out["snapshot"]["snapshot_id"]
        assert std_out["snapshot"]["snapshot_id"] == ag_out["snapshot"]["snapshot_id"]
        assert std_out["snapshot"]["checksum"] == de_out["snapshot"]["checksum"]
        assert std_out["snapshot"]["checksum"] == ag_out["snapshot"]["checksum"]
        assert (
            std_out["dry_run"]["canonical_digest"]
            == de_out["dry_run"]["canonical_digest"]
            == ag_out["dry_run"]["canonical_digest"]
        )
        assert (
            std_out["dry_run"]["top_divergences"]
            == de_out["dry_run"]["top_divergences"]
            == ag_out["dry_run"]["top_divergences"]
        )
