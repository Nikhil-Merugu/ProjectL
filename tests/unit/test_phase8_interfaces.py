from __future__ import annotations

import asyncio
import json
import socket
import tempfile
import threading
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
import uvicorn
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport, StreamableHttpTransport
from fastmcp.exceptions import ToolError
from pydantic import SecretStr
from typer.testing import CliRunner

from adquant.api.main import create_app
from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.models import DryRunRequest
from adquant.cli import app as cli_app
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    OperationalSnapshotArrays,
    PolicyRecord,
    ReplayReportRow,
    RunRecord,
    SnapshotRecord,
    compute_decision_checksum,
    ensure_utc,
)
from adquant.db.models import (
    PolicyConfig as DbPolicyConfig,
)
from adquant.errors import AdquantError, ErrorCode
from adquant.mcp.server import create_mcp_http_app, create_mcp_server
from adquant.metrics.anomalies import detect_spend_anomalies
from adquant.metrics.attribution import explain_bid
from adquant.metrics.semantic_layer import get_campaign_profitability
from adquant.metrics.validators import AccessContext
from adquant.simulator.generator import generate_in_memory_snapshot

runner = CliRunner()


class InMemoryUnifiedPostgresRepo:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
        v1_cfg = DbPolicyConfig(prior_strength=20, target_profit_factor=0.8)
        v2_cfg = DbPolicyConfig(prior_strength=40, target_profit_factor=0.7)
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Default",
                config=v1_cfg,
                config_digest=v1_cfg.digest(),
                is_active=True,
            ),
            "v2": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000002"),
                version="v2",
                name="Candidate",
                config=v2_cfg,
                config_digest=v2_cfg.digest(),
                is_active=True,
            ),
        }
        self.runs: dict[UUID, RunRecord] = {}
        self.fail_on_next = False

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return not self.fail_on_next

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        if self.fail_on_next:
            raise RuntimeError("postgresql://secret:pass@db/adquant connection dropped")
        snap = self.snapshots.get(snapshot_id)
        if snap is None:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' not found")
        if snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Snapshot not sealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        if self.fail_on_next:
            raise RuntimeError("postgresql://secret:pass@db/adquant connection dropped")
        for snap in self.snapshots.values():
            if snap.status == "sealed":
                return snap
        raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "No sealed snapshot")

    async def get_policy(self, version: str) -> PolicyRecord:
        if version not in self.policies:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Policy '{version}' not found")
        return self.policies[version]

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
                        raise AdquantError(
                            ErrorCode.INVALID_INPUT,
                            "Idempotency key reused with different payload",
                        )
                    if existing.status == "completed":
                        return existing, True
                    raise AdquantError(
                        ErrorCode.EXECUTION_CONFLICT, "Run in progress or failed"
                    )
        if parent_run_id is None:
            for existing in self.runs.values():
                if existing.status == "running" and existing.parent_run_id is None:
                    raise AdquantError(
                        ErrorCode.EXECUTION_CONFLICT,
                        "Another execution job is currently active",
                    )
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


class InMemoryUnifiedClickHouseRepo:
    def __init__(
        self,
        eu: EntityUniverseArrays,
        tel: HourlyTelemetryArrays,
        op: OperationalSnapshotArrays,
    ) -> None:
        self._eu = eu
        self._tel = tel
        self._op = op
        self.known_campaigns = set(eu.campaign_ids)
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}
        self.replay_reports: dict[UUID, ReplayReportRow] = {}

        # Precompute financial and spend rows from frozen arrays
        op_margin: dict[tuple[datetime, str, UUID], float] = {
            (ensure_utc(op.effective_hour_ts[i]), op.sku_ids[i], op.campaign_ids[i]): float(
                op.margin_fraction[i]
            )
            for i in range(len(op.effective_hour_ts))
        }
        fin_agg: dict[tuple[UUID, datetime, str], list[int]] = {}
        spend_agg: dict[tuple[UUID, datetime], list[int]] = {}
        for i in range(len(tel.hour_ts)):
            hr = ensure_utc(tel.hour_ts[i])
            cid = tel.campaign_ids[i]
            sku = tel.sku_ids[i]
            fk = (cid, hr, sku)
            acc = fin_agg.setdefault(fk, [0, 0, 0, 0, 0])
            acc[0] += int(tel.impressions[i])
            acc[1] += int(tel.clicks[i])
            acc[2] += int(tel.orders[i])
            acc[3] += int(tel.spend_cents[i])
            acc[4] += int(tel.revenue_cents[i])

            sk = (cid, hr)
            sacc = spend_agg.setdefault(sk, [0, 0])
            sacc[0] += int(tel.spend_cents[i])
            sacc[1] += int(tel.clicks[i])

        self._fin_rows: dict[UUID, list[CampaignHourlyFinancialRow]] = {}
        sorted_fin = sorted(fin_agg.items(), key=lambda kv: (str(kv[0][0]), kv[0][1]))
        for (cid, hr, sku), acc in sorted_fin:
            margin = op_margin.get((hr, sku, cid), 0.35)
            self._fin_rows.setdefault(cid, []).append(
                CampaignHourlyFinancialRow(
                    hour_ts=hr,
                    sku_id=sku,
                    impressions=acc[0],
                    clicks=acc[1],
                    orders=acc[2],
                    spend_cents=acc[3],
                    revenue_cents=acc[4],
                    historical_margin_fraction=margin,
                )
            )

        self._spend_rows: dict[UUID, list[CampaignHourlySpendRow]] = {}
        for (cid, hr), sacc in sorted(spend_agg.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            self._spend_rows.setdefault(cid, []).append(
                CampaignHourlySpendRow(hour_ts=hr, spend_cents=sacc[0], clicks=sacc[1])
            )

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        _ = snapshot_id
        return self._eu

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        _ = snapshot_id
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        keep = [i for i, h in enumerate(self._tel.hour_ts) if s_utc <= ensure_utc(h) < e_utc]
        idx = np.array(keep, dtype=np.int64)
        return HourlyTelemetryArrays(
            hour_ts=[self._tel.hour_ts[i] for i in keep],
            campaign_ids=[self._tel.campaign_ids[i] for i in keep],
            search_terms=[self._tel.search_terms[i] for i in keep],
            sku_ids=[self._tel.sku_ids[i] for i in keep],
            cluster_ids=[self._tel.cluster_ids[i] for i in keep],
            impressions=self._tel.impressions[idx],
            clicks=self._tel.clicks[idx],
            orders=self._tel.orders[idx],
            spend_cents=self._tel.spend_cents[idx],
            revenue_cents=self._tel.revenue_cents[idx],
        )

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        _ = snapshot_id
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        keep = [
            i
            for i, h in enumerate(self._op.effective_hour_ts)
            if s_utc <= ensure_utc(h) < e_utc
        ]
        idx = np.array(keep, dtype=np.int64)
        return OperationalSnapshotArrays(
            sku_ids=[self._op.sku_ids[i] for i in keep],
            campaign_ids=[self._op.campaign_ids[i] for i in keep],
            effective_hour_ts=[self._op.effective_hour_ts[i] for i in keep],
            price_cents=self._op.price_cents[idx],
            cogs_cents=self._op.cogs_cents[idx],
            fulfillment_fee_cents=self._op.fulfillment_fee_cents[idx],
            margin_fraction=self._op.margin_fraction[idx],
            inventory_units=self._op.inventory_units[idx],
            avg_daily_sales=self._op.avg_daily_sales[idx],
            daily_budget_cents=self._op.daily_budget_cents[idx],
            campaign_statuses=[self._op.campaign_statuses[i] for i in keep],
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
        row_list = list(rows)
        self.decisions[run_id] = row_list
        return BatchVerificationResult(
            expected_rows=len(row_list),
            verified_rows=len(row_list),
            checksum=compute_decision_checksum(row_list),
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.decisions.get(run_id, []))

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        self.replay_reports[report.comparison_run_id] = report

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        return self.replay_reports.get(comparison_run_id)

    async def campaign_exists_in_snapshot(
        self, snapshot_id: UUID, campaign_id: UUID
    ) -> bool:
        _ = snapshot_id
        return campaign_id in self.known_campaigns

    async def read_campaign_hourly_financials(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlyFinancialRow]:
        _ = snapshot_id
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        return [
            r
            for r in self._fin_rows.get(campaign_id, [])
            if s_utc <= ensure_utc(r.hour_ts) < e_utc
        ]

    async def read_campaign_hourly_spend_and_clicks(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlySpendRow]:
        _ = snapshot_id
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        return [
            r
            for r in self._spend_rows.get(campaign_id, [])
            if s_utc <= ensure_utc(r.hour_ts) < e_utc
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
        return {hr: sorted(reasons) for hr, reasons in out.items()}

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
        return sorted(out, key=lambda r: (str(r.run_id), str(r.campaign_id), r.search_term))


def _build_fixture() -> tuple[
    SnapshotRecord,
    InMemoryUnifiedPostgresRepo,
    InMemoryUnifiedClickHouseRepo,
]:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    eu = EntityUniverseArrays(
        campaign_ids=[r.campaign_id for r in artifacts.plan.entity_rows],
        search_terms=[r.search_term for r in artifacts.plan.entity_rows],
        sku_ids=[r.sku_id for r in artifacts.plan.entity_rows],
        cluster_ids=[r.cluster_id for r in artifacts.plan.entity_rows],
        is_thin_data=np.array(
            [1 if r.is_thin_data else 0 for r in artifacts.plan.entity_rows], dtype=np.uint8
        ),
        initial_bid_cents=np.array(
            [r.initial_bid_cents for r in artifacts.plan.entity_rows], dtype=np.float64
        ),
    )
    tel = HourlyTelemetryArrays(
        hour_ts=[r.hour_ts for r in artifacts.telemetry_rows],
        campaign_ids=[r.campaign_id for r in artifacts.telemetry_rows],
        search_terms=[r.search_term for r in artifacts.telemetry_rows],
        sku_ids=[r.sku_id for r in artifacts.telemetry_rows],
        cluster_ids=[r.cluster_id for r in artifacts.telemetry_rows],
        impressions=np.array([r.impressions for r in artifacts.telemetry_rows], dtype=np.uint32),
        clicks=np.array([r.clicks for r in artifacts.telemetry_rows], dtype=np.uint32),
        orders=np.array([r.orders for r in artifacts.telemetry_rows], dtype=np.uint32),
        spend_cents=np.array([r.spend_cents for r in artifacts.telemetry_rows], dtype=np.uint64),
        revenue_cents=np.array(
            [r.revenue_cents for r in artifacts.telemetry_rows], dtype=np.uint64
        ),
    )
    op = OperationalSnapshotArrays(
        sku_ids=[r.sku_id for r in artifacts.operational_rows],
        campaign_ids=[r.campaign_id for r in artifacts.operational_rows],
        effective_hour_ts=[r.effective_hour_ts for r in artifacts.operational_rows],
        price_cents=np.array([r.price_cents for r in artifacts.operational_rows], dtype=np.int64),
        cogs_cents=np.array([r.cogs_cents for r in artifacts.operational_rows], dtype=np.int64),
        fulfillment_fee_cents=np.array(
            [r.fulfillment_fee_cents for r in artifacts.operational_rows], dtype=np.int64
        ),
        margin_fraction=np.array(
            [r.margin_fraction for r in artifacts.operational_rows], dtype=np.float64
        ),
        inventory_units=np.array(
            [r.inventory_units for r in artifacts.operational_rows], dtype=np.uint64
        ),
        avg_daily_sales=np.array(
            [r.avg_daily_sales for r in artifacts.operational_rows], dtype=np.float64
        ),
        daily_budget_cents=np.array(
            [r.daily_budget_cents for r in artifacts.operational_rows], dtype=np.uint64
        ),
        campaign_statuses=[r.campaign_status for r in artifacts.operational_rows],
    )
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 2, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        entity_count=len(artifacts.plan.entity_rows),
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    return snap, InMemoryUnifiedPostgresRepo(snap), InMemoryUnifiedClickHouseRepo(eu, tel, op)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _extract_mcp_payload(call_result: Any) -> dict[str, Any]:
    if hasattr(call_result, "data") and isinstance(call_result.data, dict):
        return call_result.data
    if hasattr(call_result, "structured_content") and isinstance(
        call_result.structured_content, dict
    ):
        return call_result.structured_content
    content = getattr(call_result, "content", [])
    if content and hasattr(content[0], "text"):
        parsed = json.loads(content[0].text)
        assert isinstance(parsed, dict)
        return parsed
    raise AssertionError(f"Unexpected MCP call result format: {call_result!r}")


async def test_mcp_read_only_tool_inventory() -> None:
    snap, pg, ch = _build_fixture()
    server = create_mcp_server(
        Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    async with Client(server) as client:
        tools = await client.list_tools()
        names = {t.name for t in tools}
        assert len(tools) == 7
        assert names == {
            "get_campaign_profitability",
            "explain_bid_change",
            "detect_spend_anomalies",
            "compare_policy_dry_run",
            "evaluate_cvr_calibration",
            "inspect_uploaded_report",
            "propose_spreadsheet_schema",
        }
    _ = snap


async def test_cross_transport_parity_service_rest_http_mcp_and_stdio_mcp() -> None:
    snap, pg, ch = _build_fixture()
    cfg = Settings()

    # Run a 3-hour v1 vs v2 dry-run so bid_decision_log and replay runs are populated
    replay = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 3, 0, tzinfo=UTC),
            snapshot_id=snap.snapshot_id,
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )

    sample_row = ch.decisions[replay.baseline_run_id][0]
    target_cid = sample_row.campaign_id
    target_sku = sample_row.sku_id
    target_term = sample_row.search_term
    target_hour = sample_row.decision_hour

    # 1. Direct Python service baseline
    svc_prof = (
        await get_campaign_profitability(
            campaign_id=target_cid,
            start_date=date(2026, 6, 1),
            end_date=date(2026, 6, 3),
            snapshot_id=snap.snapshot_id,
            settings=cfg,
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    ).model_dump(mode="json")

    svc_explain = (
        await explain_bid(
            sku_id=target_sku,
            search_term=target_term,
            decision_hour=target_hour,
            campaign_id=target_cid,
            run_id=replay.baseline_run_id,
            settings=cfg,
            ch_repo=ch,  # type: ignore[arg-type]
        )
    ).model_dump(mode="json")

    svc_anom = (
        await detect_spend_anomalies(
            campaign_id=target_cid,
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 4, 0, tzinfo=UTC),
            threshold_sigma=2.5,
            snapshot_id=snap.snapshot_id,
            settings=cfg,
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    ).model_dump(mode="json")

    svc_cmp = (
        await compare_existing_dry_runs(
            replay.baseline_run_id,
            replay.candidate_run_id,
            settings=cfg,
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    ).model_dump(mode="json")

    # 2. FastAPI REST (httpx AsyncClient over ASGITransport)
    rest_app = create_app(
        cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=rest_app), base_url="http://test"
    ) as client:
        r_prof = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(target_cid),
                "start_date": "2026-06-01",
                "end_date": "2026-06-03",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert r_prof.status_code == 200
        assert r_prof.json() == svc_prof

        r_exp = await client.get(
            "/v1/attribution/explain",
            params={
                "sku_id": target_sku,
                "search_term": target_term,
                "decision_hour": target_hour.isoformat(),
                "campaign_id": str(target_cid),
                "run_id": str(replay.baseline_run_id),
            },
        )
        assert r_exp.status_code == 200
        assert r_exp.json() == svc_explain

        r_anom = await client.get(
            "/v1/metrics/anomalies",
            params={
                "campaign_id": str(target_cid),
                "start_ts": "2026-06-01T00:00:00Z",
                "end_ts": "2026-06-01T04:00:00Z",
                "threshold_sigma": 2.5,
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert r_anom.status_code == 200
        assert r_anom.json() == svc_anom

        r_cmp = await client.get(
            "/v1/dry-run/compare",
            params={
                "baseline_run_id": str(replay.baseline_run_id),
                "candidate_run_id": str(replay.candidate_run_id),
            },
        )
        assert r_cmp.status_code == 200
        assert r_cmp.json()["canonical_digest"] == svc_cmp["canonical_digest"]
        assert r_cmp.json()["changed_decision_count"] == svc_cmp["changed_decision_count"]

        # Verify synchronous POST /v1/bidding/run and POST /v1/dry-run
        r_run = await client.post(
            "/v1/bidding/run",
            json={
                "decision_hour": "2026-06-01T00:00:00Z",
                "policy_version": "v1",
                "snapshot_id": str(snap.snapshot_id),
                "random_seed": 42,
            },
        )
        assert r_run.status_code == 200
        assert r_run.json()["execution_mode"] == "recommendation_only"
        assert r_run.json()["entities_evaluated"] == 60

        r_dry = await client.post(
            "/v1/dry-run",
            json={
                "baseline_policy_version": "v1",
                "candidate_policy_version": "v2",
                "start_ts": "2026-06-01T00:00:00Z",
                "end_ts": "2026-06-01T03:00:00Z",
                "snapshot_id": str(snap.snapshot_id),
                "random_seed": 42,
            },
        )
        assert r_dry.status_code == 200
        assert r_dry.json()["projection_status"] == "unavailable"
        assert r_dry.json()["canonical_digest"] == replay.canonical_digest

    # 3. Real FastMCP Streamable HTTP transport over loopback uvicorn server
    port = _find_free_port()
    http_app = create_mcp_http_app(
        cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    uv_config = uvicorn.Config(http_app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5.0
        while not uv_server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert uv_server.started

        http_transport = StreamableHttpTransport(url=f"http://127.0.0.1:{port}/mcp")
        async with Client(http_transport) as mcp_http:
            tools = await mcp_http.list_tools()
            assert len(tools) == 7

            h_prof = _extract_mcp_payload(
                await mcp_http.call_tool(
                    "get_campaign_profitability",
                    {
                        "campaign_id": str(target_cid),
                        "start_date": "2026-06-01",
                        "end_date": "2026-06-03",
                        "snapshot_id": str(snap.snapshot_id),
                    },
                )
            )
            assert h_prof == svc_prof

            h_exp = _extract_mcp_payload(
                await mcp_http.call_tool(
                    "explain_bid_change",
                    {
                        "sku_id": target_sku,
                        "search_term": target_term,
                        "decision_hour": target_hour.isoformat(),
                        "campaign_id": str(target_cid),
                        "run_id": str(replay.baseline_run_id),
                    },
                )
            )
            assert h_exp == svc_explain

            h_anom = _extract_mcp_payload(
                await mcp_http.call_tool(
                    "detect_spend_anomalies",
                    {
                        "campaign_id": str(target_cid),
                        "start_ts": "2026-06-01T00:00:00Z",
                        "end_ts": "2026-06-01T04:00:00Z",
                        "threshold_sigma": 2.5,
                        "snapshot_id": str(snap.snapshot_id),
                    },
                )
            )
            assert h_anom == svc_anom

            h_cmp = _extract_mcp_payload(
                await mcp_http.call_tool(
                    "compare_policy_dry_run",
                    {
                        "baseline_run_id": str(replay.baseline_run_id),
                        "candidate_run_id": str(replay.candidate_run_id),
                    },
                )
            )
            assert h_cmp["canonical_digest"] == svc_cmp["canonical_digest"]
            assert h_cmp["changed_decision_count"] == svc_cmp["changed_decision_count"]

            # Structured MCP error preservation: ambiguous explain_bid_change without run_id
            with pytest.raises(ToolError) as amb_err:
                await mcp_http.call_tool(
                    "explain_bid_change",
                    {
                        "sku_id": target_sku,
                        "search_term": target_term,
                        "decision_hour": target_hour.isoformat(),
                        "campaign_id": str(target_cid),
                    },
                )
            parsed_err = json.loads(str(amb_err.value))
            assert parsed_err["error"]["code"] == "AMBIGUOUS_ATTRIBUTION"
            assert "Traceback" not in str(amb_err.value)
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)

    # 4. Real FastMCP stdio subprocess client (proving clean stdout & cross-transport parity)
    with tempfile.TemporaryDirectory() as tmpdir:
        stdio_script = Path(tmpdir) / "run_stdio_fixture.py"
        stdio_script.write_text(
            "\n".join(
                [
                    "import asyncio",
                    "from datetime import UTC, datetime",
                    "from adquant.bidding.dry_run import run_dry_run",
                    "from adquant.bidding.models import DryRunRequest",
                    "from adquant.config import Settings",
                    "from adquant.mcp.server import create_mcp_server, _configure_stderr_logging",
                    "from tests.unit.test_phase8_interfaces import _build_fixture",
                    "_configure_stderr_logging()",
                    "snap, pg, ch = _build_fixture()",
                    "asyncio.run(run_dry_run(",
                    "    DryRunRequest(",
                    "        baseline_policy_version='v1',",
                    "        candidate_policy_version='v2',",
                    "        start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),",
                    "        end_ts=datetime(2026, 6, 1, 3, 0, tzinfo=UTC),",
                    "        snapshot_id=snap.snapshot_id,",
                    "        random_seed=42,",
                    "    ),",
                    "    settings=Settings(),",
                    "    pg_repo=pg,",
                    "    ch_repo=ch,",
                    "))",
                    "server = create_mcp_server(Settings(), pg_repo=pg, ch_repo=ch)",
                    "server.run(transport='stdio', show_banner=False)",
                ]
            ),
            encoding="utf-8",
        )
        stdio_transport = PythonStdioTransport(
            script_path=stdio_script,
            cwd=str(Path.cwd()),
            env={"PYTHONPATH": str(Path.cwd())},
        )
        async with Client(stdio_transport) as mcp_stdio:
            stdio_tools = await mcp_stdio.list_tools()
            assert len(stdio_tools) == 7
            s_prof = _extract_mcp_payload(
                await mcp_stdio.call_tool(
                    "get_campaign_profitability",
                    {
                        "campaign_id": str(target_cid),
                        "start_date": "2026-06-01",
                        "end_date": "2026-06-03",
                        "snapshot_id": str(snap.snapshot_id),
                    },
                )
            )
            assert s_prof == svc_prof

            s_anom = _extract_mcp_payload(
                await mcp_stdio.call_tool(
                    "detect_spend_anomalies",
                    {
                        "campaign_id": str(target_cid),
                        "start_ts": "2026-06-01T00:00:00Z",
                        "end_ts": "2026-06-01T04:00:00Z",
                        "threshold_sigma": 2.5,
                        "snapshot_id": str(snap.snapshot_id),
                    },
                )
            )
            assert s_anom == svc_anom


async def test_rest_and_mcp_error_status_mapping_and_remote_auth() -> None:
    snap, pg, ch = _build_fixture()
    replay = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 2, 0, tzinfo=UTC),
            snapshot_id=snap.snapshot_id,
            random_seed=42,
        ),
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    sample_row = ch.decisions[replay.baseline_run_id][0]

    # Remote mode requires Bearer token -> 401 on missing/invalid
    remote_cfg = Settings(mode="remote", remote_auth_token=SecretStr("super-secret-token"))
    restricted_ctx = AccessContext(allowed_campaign_ids=frozenset({sample_row.campaign_id}))
    remote_app = create_app(
        remote_cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        access_context_override=restricted_ctx,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=remote_app), base_url="http://test"
    ) as client:
        # 401 on missing bearer token
        r_401 = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(sample_row.campaign_id),
                "start_date": "2026-06-01",
                "end_date": "2026-06-01",
            },
        )
        assert r_401.status_code == 401
        assert r_401.json()["error"]["code"] == "UNAUTHORIZED"

        headers = {"Authorization": "Bearer super-secret-token"}

        # 403 on entity-level AccessContext denial
        r_403 = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(uuid4()),
                "start_date": "2026-06-01",
                "end_date": "2026-06-01",
            },
            headers=headers,
        )
        assert r_403.status_code == 403
        assert r_403.json()["error"]["code"] == "UNAUTHORIZED"

        # 422 on Pydantic schema error (extra forbidden field)
        r_422 = await client.post(
            "/v1/dry-run",
            json={"output_path": "/tmp/forbidden"},
            headers=headers,
        )
        assert r_422.status_code == 422
        assert r_422.json()["error"]["code"] == "INVALID_INPUT"

        # 409 on AMBIGUOUS_ATTRIBUTION (two runs exist for same sku/term/hour/campaign)
        r_409_amb = await client.get(
            "/v1/attribution/explain",
            params={
                "sku_id": sample_row.sku_id,
                "search_term": sample_row.search_term,
                "decision_hour": sample_row.decision_hour.isoformat(),
                "campaign_id": str(sample_row.campaign_id),
            },
            headers=headers,
        )
        assert r_409_amb.status_code == 409
        assert r_409_amb.json()["error"]["code"] == "AMBIGUOUS_ATTRIBUTION"

        # 409 on INCOMPATIBLE_RUNS
        bad_run_id = uuid4()
        pg.runs[bad_run_id] = pg.runs[replay.candidate_run_id].model_copy(
            update={"run_id": bad_run_id, "status": "running"}
        )
        r_409_inc = await client.get(
            "/v1/dry-run/compare",
            params={
                "baseline_run_id": str(replay.baseline_run_id),
                "candidate_run_id": str(bad_run_id),
            },
            headers=headers,
        )
        assert r_409_inc.status_code == 409
        assert r_409_inc.json()["error"]["code"] == "INCOMPATIBLE_RUNS"

    # 404 on unknown campaign in local mode + 503 on simulated DB outage (no credential leak!)
    local_app = create_app(
        Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=local_app), base_url="http://test"
    ) as client:
        r_404 = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(uuid4()),
                "start_date": "2026-06-01",
                "end_date": "2026-06-01",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert r_404.status_code == 404
        assert r_404.json()["error"]["code"] == "NOT_FOUND"

        pg.fail_on_next = True
        r_503 = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(sample_row.campaign_id),
                "start_date": "2026-06-01",
                "end_date": "2026-06-01",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
        assert "postgresql://" not in r_503.text
        assert "Traceback" not in r_503.text

        # Remote Streamable HTTP MCP middleware enforces 401 when token missing
        remote_mcp_http = create_mcp_http_app(
            remote_cfg,
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=remote_mcp_http), base_url="http://test"
        ) as mcp_client:
            unauth_mcp = await mcp_client.post("/mcp", json={})
            assert unauth_mcp.status_code == 401
            assert unauth_mcp.json()["error"]["code"] == "UNAUTHORIZED"


def test_cli_analytics_and_mcp_help_and_output(monkeypatch: pytest.MonkeyPatch) -> None:
    for cmd in ("profitability", "explain-bid", "anomalies", "mcp"):
        res = runner.invoke(cli_app, [cmd, "--help"])
        assert res.exit_code == 0

    snap, pg, ch = _build_fixture()
    cid = ch._eu.campaign_ids[0]
    expected = asyncio.run(
        get_campaign_profitability(
            campaign_id=cid,
            start_date=date(2026, 6, 1),
            end_date=date(2026, 6, 2),
            snapshot_id=snap.snapshot_id,
            settings=Settings(),
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    )

    async def _fake_prof(**kwargs: Any) -> Any:
        _ = kwargs
        return expected

    monkeypatch.setattr("adquant.cli.get_campaign_profitability", _fake_prof)
    cli_res = runner.invoke(
        cli_app,
        [
            "profitability",
            "--campaign-id",
            str(cid),
            "--start-date",
            "2026-06-01",
            "--end-date",
            "2026-06-02",
        ],
    )
    assert cli_res.exit_code == 0
    assert json.loads(cli_res.stdout) == expected.model_dump(mode="json")
