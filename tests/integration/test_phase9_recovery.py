from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from adquant.api.main import create_app
from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.models import DryRunRequest
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    CampaignHourlyFinancialRow,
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
from adquant.mcp.server import create_mcp_server
from adquant.simulator.generator import generate_in_memory_snapshot


class _RecoveryPG:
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
        self.outage = False

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        if self.outage:
            raise RuntimeError("postgresql://adquant_app:secret@pg:5432/adquant down")
        return self.snapshots[snapshot_id]

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        if self.outage:
            raise RuntimeError("postgresql://adquant_app:secret@pg:5432/adquant down")
        return next(iter(self.snapshots.values()))

    async def get_policy(self, version: str) -> PolicyRecord:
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
                        raise AdquantError(ErrorCode.INVALID_INPUT, "Payload mismatch")
                    if existing.status == "completed":
                        return existing, True
                    raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Run not completed")
        if parent_run_id is None:
            for existing in self.runs.values():
                if existing.status == "running" and existing.parent_run_id is None:
                    raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Active job lock")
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


class _RecoveryCH:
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
        self.fail_on_insert_call: int | None = None
        self.insert_calls = 0
        self.outage = False

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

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

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        self.insert_calls += 1
        row_list = list(rows)
        if self.fail_on_insert_call == self.insert_calls:
            # Partial write before mid-stream interruption
            self.decisions[run_id] = row_list[: max(1, len(row_list) // 3)]
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "ClickHouse batch write interrupted mid-stream",
                retryable=True,
            )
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
        if self.outage:
            raise RuntimeError("clickhouse://adquant_ch_analytics_ro:secret@ch:8123 timeout")
        return campaign_id in self.known_campaigns

    async def read_campaign_hourly_financials(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlyFinancialRow]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return []


def _make_recovery_fixture() -> tuple[SnapshotRecord, _RecoveryPG, _RecoveryCH]:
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
    return snap, _RecoveryPG(snap), _RecoveryCH(eu, tel, op)


async def test_interrupted_batch_write_and_retry_no_duplicates() -> None:
    snap, pg, ch = _make_recovery_fixture()
    ch.fail_on_insert_call = 2  # Fail on candidate write

    req = DryRunRequest(
        baseline_policy_version="v1",
        candidate_policy_version="v2",
        start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        end_ts=datetime(2026, 6, 1, 2, 0, tzinfo=UTC),
        snapshot_id=snap.snapshot_id,
        random_seed=42,
        idempotency_key="recovery-retry-key-1",
    )

    with pytest.raises(AdquantError) as exc:
        await run_dry_run(
            req,
            settings=Settings(),
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE

    # Comparison run and interrupted candidate run are FAILED (never marked completed)
    comp_runs = [r for r in pg.runs.values() if r.run_type == "dry_run_comparison"]
    assert len(comp_runs) == 1
    assert comp_runs[0].status == "failed"

    policy_runs = [r for r in pg.runs.values() if r.run_type == "dry_run_policy"]
    base_run = next(r for r in policy_runs if r.policy_version == "v1")
    cand_run = next(r for r in policy_runs if r.policy_version == "v2")
    assert cand_run.status == "failed"

    # compare_policy_dry_run refuses comparing against the incomplete/failed run
    with pytest.raises(AdquantError) as cmp_exc:
        await compare_existing_dry_runs(
            base_run.run_id,
            cand_run.run_id,
            settings=Settings(),
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert cmp_exc.value.code == ErrorCode.INCOMPATIBLE_RUNS

    # Retry succeeds with exact row counts and idempotent replay avoids duplicate inserts
    ch.fail_on_insert_call = None
    retry_req = DryRunRequest(
        baseline_policy_version="v1",
        candidate_policy_version="v2",
        start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        end_ts=datetime(2026, 6, 1, 2, 0, tzinfo=UTC),
        snapshot_id=snap.snapshot_id,
        random_seed=42,
        idempotency_key="recovery-retry-key-2",
    )
    report1 = await run_dry_run(
        retry_req,
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert len(ch.decisions[report1.baseline_run_id]) == 120
    assert len(ch.decisions[report1.candidate_run_id]) == 120

    inserts_before = ch.insert_calls
    report2 = await run_dry_run(
        retry_req,
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert report2.comparison_run_id == report1.comparison_run_id
    assert report2.canonical_digest == report1.canonical_digest
    assert ch.insert_calls == inserts_before


async def test_restart_persistence_and_dependency_outage_sanitization() -> None:
    snap, pg, ch = _make_recovery_fixture()

    report = await run_dry_run(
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

    # Simulate service restart with fresh repository & app instances over persisted data
    restarted_pg = _RecoveryPG(snap)
    restarted_pg.runs = dict(pg.runs)
    restarted_ch = _RecoveryCH(ch._eu, ch._tel, ch._op)
    restarted_ch.decisions = {rid: list(rows) for rid, rows in ch.decisions.items()}
    restarted_ch.replay_reports = dict(ch.replay_reports)

    reloaded = await compare_existing_dry_runs(
        report.baseline_run_id,
        report.candidate_run_id,
        settings=Settings(),
        pg_repo=restarted_pg,  # type: ignore[arg-type]
        ch_repo=restarted_ch,  # type: ignore[arg-type]
    )
    assert reloaded.canonical_digest == report.canonical_digest
    assert reloaded.decision_count == 120
    assert await restarted_ch.read_replay_report(report.comparison_run_id) is not None

    # Simulated ClickHouse outage -> 503 in REST & structured DEPENDENCY_UNAVAILABLE in MCP
    restarted_ch.outage = True
    sample_cid = ch._eu.campaign_ids[0]
    rest_app = create_app(
        Settings(),
        pg_repo=restarted_pg,  # type: ignore[arg-type]
        ch_repo=restarted_ch,  # type: ignore[arg-type]
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=rest_app), base_url="http://test"
    ) as client:
        res = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(sample_cid),
                "start_date": "2026-06-01",
                "end_date": "2026-06-01",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert res.status_code == 503
        assert res.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
        assert "clickhouse://" not in res.text
        assert "secret" not in res.text
        assert "Traceback" not in res.text

    mcp_server = create_mcp_server(
        Settings(),
        pg_repo=restarted_pg,  # type: ignore[arg-type]
        ch_repo=restarted_ch,  # type: ignore[arg-type]
    )
    async with Client(mcp_server) as mcp_client:
        with pytest.raises(ToolError) as mcp_err:
            await mcp_client.call_tool(
                "get_campaign_profitability",
                {
                    "campaign_id": str(sample_cid),
                    "start_date": "2026-06-01",
                    "end_date": "2026-06-01",
                    "snapshot_id": str(snap.snapshot_id),
                },
            )
        parsed = json.loads(str(mcp_err.value))
        assert parsed["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
        assert "clickhouse://" not in str(mcp_err.value)
        assert "Traceback" not in str(mcp_err.value)

    # Simulated PostgreSQL outage -> 503 without leaking DSN
    restarted_ch.outage = False
    restarted_pg.outage = True
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=rest_app), base_url="http://test"
    ) as client:
        res_pg = await client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": str(sample_cid),
                "start_date": "2026-06-01",
                "end_date": "2026-06-01",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert res_pg.status_code == 503
        assert res_pg.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
        assert "postgresql://" not in res_pg.text
