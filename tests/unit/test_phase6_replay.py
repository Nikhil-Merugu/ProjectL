from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.models import DryRunDiffReport, DryRunRequest
from adquant.cli import app as cli_app
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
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
from adquant.simulator.generator import InMemorySnapshotArtifacts, generate_in_memory_snapshot

runner = CliRunner()


def _to_arrays(
    artifacts: InMemorySnapshotArtifacts,
) -> tuple[EntityUniverseArrays, HourlyTelemetryArrays, OperationalSnapshotArrays]:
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
    return eu, tel, op


class InMemoryReplayPostgresRepo:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
        v1_cfg = DbPolicyConfig(prior_strength=20, target_profit_factor=0.8)
        v2_cfg = DbPolicyConfig(prior_strength=40, target_profit_factor=0.7)
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Baseline",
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
        self.skus_mutated = False

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = self.snapshots[snapshot_id]
        if snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Not sealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        return next(iter(self.snapshots.values()))

    async def get_policy(self, version: str) -> PolicyRecord:
        if version not in self.policies:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Unknown policy {version}")
        return self.policies[version]

    async def get_run(self, run_id: UUID) -> RunRecord:
        if run_id not in self.runs:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Unknown run {run_id}")
        return self.runs[run_id]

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
        expected_row_count: int = 0,
    ) -> tuple[RunRecord, bool]:
        if idempotency_key is not None:
            for existing in self.runs.values():
                if existing.idempotency_key == idempotency_key:
                    if existing.request_payload_hash != request_payload_hash:
                        raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Mismatched body")
                    if existing.status != "completed":
                        raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Not completed")
                    return existing, True

        if parent_run_id is None and any(
            r.status == "running" and r.parent_run_id is None for r in self.runs.values()
        ):
            raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Active job lock held")

        rec = RunRecord(
            run_id=run_id,
            parent_run_id=parent_run_id,
            run_type=run_type,  # type: ignore[arg-type]
            status="running",
            policy_version=policy_version,
            snapshot_id=snapshot_id,
            start_ts=start_ts,
            end_ts=end_ts,
            random_seed=random_seed,
            idempotency_key=idempotency_key,
            request_payload_hash=request_payload_hash,
            reproducibility_manifest=reproducibility_manifest or {},
            expected_row_count=expected_row_count,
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
        if actual_row_count != expected_row_count:
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Row count mismatch")
        updated = self.runs[run_id].model_copy(
            update={
                "status": "completed",
                "expected_row_count": expected_row_count,
                "actual_row_count": actual_row_count,
                "output_checksum": output_checksum,
            }
        )
        self.runs[run_id] = updated
        return updated

    async def fail_run(
        self,
        *,
        run_id: UUID,
        error_code: str,
        error_message: str,
        actual_row_count: int = 0,
    ) -> RunRecord:
        updated = self.runs[run_id].model_copy(
            update={
                "status": "failed",
                "error_code": error_code,
                "error_message": error_message,
                "actual_row_count": actual_row_count,
            }
        )
        self.runs[run_id] = updated
        return updated


class InMemoryReplayClickHouseRepo:
    def __init__(
        self,
        eu: EntityUniverseArrays,
        tel: HourlyTelemetryArrays,
        op: OperationalSnapshotArrays,
    ) -> None:
        self.eu = eu
        self.tel = tel
        self.op = op
        self.query_calls: list[str] = []
        self.decisions_by_run: dict[UUID, list[BidDecisionRow]] = {}
        self.reports_by_id: dict[UUID, ReplayReportRow] = {}

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def read_entity_universe_arrays(self, _snapshot_id: UUID) -> EntityUniverseArrays:
        self.query_calls.append("read_entity_universe_arrays")
        return self.eu

    async def read_hourly_telemetry_arrays(
        self, _snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        self.query_calls.append("read_hourly_telemetry_arrays")
        keep = [
            idx
            for idx, h in enumerate(self.tel.hour_ts)
            if ensure_utc(start_ts) <= ensure_utc(h) < ensure_utc(end_ts)
        ]
        return HourlyTelemetryArrays(
            hour_ts=[self.tel.hour_ts[i] for i in keep],
            campaign_ids=[self.tel.campaign_ids[i] for i in keep],
            search_terms=[self.tel.search_terms[i] for i in keep],
            sku_ids=[self.tel.sku_ids[i] for i in keep],
            cluster_ids=[self.tel.cluster_ids[i] for i in keep],
            impressions=self.tel.impressions[keep],
            clicks=self.tel.clicks[keep],
            orders=self.tel.orders[keep],
            spend_cents=self.tel.spend_cents[keep],
            revenue_cents=self.tel.revenue_cents[keep],
        )

    async def read_operational_snapshots_arrays(
        self, _snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        self.query_calls.append("read_operational_snapshots_arrays")
        keep = [
            idx
            for idx, h in enumerate(self.op.effective_hour_ts)
            if ensure_utc(start_ts) <= ensure_utc(h) < ensure_utc(end_ts)
        ]
        return OperationalSnapshotArrays(
            sku_ids=[self.op.sku_ids[i] for i in keep],
            campaign_ids=[self.op.campaign_ids[i] for i in keep],
            effective_hour_ts=[self.op.effective_hour_ts[i] for i in keep],
            price_cents=self.op.price_cents[keep],
            cogs_cents=self.op.cogs_cents[keep],
            fulfillment_fee_cents=self.op.fulfillment_fee_cents[keep],
            margin_fraction=self.op.margin_fraction[keep],
            inventory_units=self.op.inventory_units[keep],
            avg_daily_sales=self.op.avg_daily_sales[keep],
            daily_budget_cents=self.op.daily_budget_cents[keep],
            campaign_statuses=[self.op.campaign_statuses[i] for i in keep],
        )

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        row_list = list(rows)
        self.decisions_by_run[run_id] = row_list
        return BatchVerificationResult(
            expected_rows=len(row_list),
            verified_rows=len(row_list),
            checksum=compute_decision_checksum(row_list),
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.decisions_by_run[run_id])

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        self.reports_by_id[report.comparison_run_id] = report

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        return self.reports_by_id.get(comparison_run_id)


def _make_sealed_tiny() -> tuple[InMemorySnapshotArtifacts, SnapshotRecord]:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 2, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        entity_count=60,
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    return artifacts, snap


def test_dry_run_request_validation() -> None:
    s = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValidationError):
        DryRunRequest(start_ts=s, end_ts=s)  # inverted/empty
    with pytest.raises(ValidationError):
        DryRunRequest(start_ts=s, end_ts=s + timedelta(days=91))  # > 90 days
    with pytest.raises(ValidationError):
        DryRunRequest(start_ts=s, end_ts=None)  # mismatched pair


@pytest.mark.asyncio
async def test_zero_divergence_identity_over_tiny_7_day_window() -> None:
    artifacts, snap = _make_sealed_tiny()
    eu, tel, op = _to_arrays(artifacts)
    pg: Any = InMemoryReplayPostgresRepo(snap)
    ch: Any = InMemoryReplayClickHouseRepo(eu, tel, op)

    report = await run_dry_run(
        DryRunRequest(baseline_policy_version="v1", candidate_policy_version="v1"),
        settings=Settings(),
        pg_repo=pg,
        ch_repo=ch,
    )

    assert report.entity_count == 60
    assert report.decision_count == 60 * 168  # 10,080 entity-hours
    assert report.changed_decision_count == 0
    assert report.top_divergences == []
    assert report.bid_delta_summary.max_abs_delta_cents == 0.0
    assert report.projection_status == "unavailable"
    assert report.projected_spend_delta_cents is None
    assert report.projected_profit_delta_cents is None
    # Single-pass bounded reads: exactly 3 CH reads for the entire 168-hour replay
    assert ch.query_calls == [
        "read_entity_universe_arrays",
        "read_hourly_telemetry_arrays",
        "read_operational_snapshots_arrays",
    ]


@pytest.mark.asyncio
async def test_canonical_repeatability_and_recursive_state_isolation() -> None:
    artifacts, snap = _make_sealed_tiny()
    eu, tel, op = _to_arrays(artifacts)

    pg1: Any = InMemoryReplayPostgresRepo(snap)
    ch1: Any = InMemoryReplayClickHouseRepo(eu, tel, op)
    pg2: Any = InMemoryReplayPostgresRepo(snap)
    ch2: Any = InMemoryReplayClickHouseRepo(eu, tel, op)

    req = DryRunRequest(baseline_policy_version="v1", candidate_policy_version="v2")
    rep1 = await run_dry_run(req, settings=Settings(), pg_repo=pg1, ch_repo=ch1)
    rep2 = await run_dry_run(req, settings=Settings(), pg_repo=pg2, ch_repo=ch2)

    # Run IDs differ across runs, canonical digest & payloads are bit-identical
    assert rep1.comparison_run_id != rep2.comparison_run_id
    assert rep1.baseline_run_id != rep2.baseline_run_id
    assert rep1.candidate_run_id != rep2.candidate_run_id
    assert rep1.canonical_digest == rep2.canonical_digest
    assert rep1.canonical_payload() == rep2.canonical_payload()
    assert rep1.changed_decision_count > 0
    assert len(rep1.top_divergences) > 0
    assert rep1.projection_status == "unavailable"
    assert rep1.projection_reason == "Observational replay has no counterfactual outcome model"

    # Both policy runs are persisted with is_dry_run=True and recursive previous_bids diverge
    b_rows = await ch1.read_bid_decisions(rep1.baseline_run_id)
    c_rows = await ch1.read_bid_decisions(rep1.candidate_run_id)
    assert all(r.is_dry_run for r in b_rows)
    assert all(r.is_dry_run for r in c_rows)
    assert any(
        b.previous_bid_cents != c.previous_bid_cents
        for b, c in zip(b_rows, c_rows, strict=True)
        if b.decision_hour > snap.eval_start_ts
    )

    # Stored report survives and round-trips cleanly
    stored = await ch1.read_replay_report(rep1.comparison_run_id)
    assert stored is not None
    parsed = DryRunDiffReport.model_validate_json(stored.report_json)
    assert parsed.canonical_digest == rep1.canonical_digest

    # Compatible run comparison helper matches and rejects incompatible runs
    compared = await compare_existing_dry_runs(
        rep1.baseline_run_id, rep1.candidate_run_id, settings=Settings(), pg_repo=pg1, ch_repo=ch1
    )
    assert compared.canonical_digest == rep1.canonical_digest

    pg1.runs[rep1.candidate_run_id] = pg1.runs[rep1.candidate_run_id].model_copy(
        update={"status": "failed"}
    )
    with pytest.raises(AdquantError) as inc_exc:
        await compare_existing_dry_runs(
            rep1.baseline_run_id,
            rep1.candidate_run_id,
            settings=Settings(),
            pg_repo=pg1,
            ch_repo=ch1,
        )
    assert inc_exc.value.code == ErrorCode.INCOMPATIBLE_RUNS


def test_cli_dry_run_help_shows_options() -> None:
    res = runner.invoke(cli_app, ["dry-run", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.stdout)
    assert "--baseline" in plain
    assert "--candidate" in plain
    assert "--start" in plain
    assert "--end" in plain
    assert "--idempotency-key" in plain
