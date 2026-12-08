from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pytest
from typer.testing import CliRunner

from adquant.bidding.engine import BiddingRunRequest, run_bidding
from adquant.bidding.features import build_feature_batch_from_arrays
from adquant.bidding.guardrails import apply_guardrails
from adquant.bidding.models import PolicyConfig
from adquant.cli import app as cli_app
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    OperationalSnapshotArrays,
    PolicyRecord,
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


class InMemoryPostgresRepo:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Default",
                config=DbPolicyConfig(prior_strength=20, target_profit_factor=0.8),
                config_digest=DbPolicyConfig(prior_strength=20, target_profit_factor=0.8).digest(),
                is_active=True,
            )
        }
        self.runs: dict[UUID, RunRecord] = {}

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
            raise AdquantError(ErrorCode.NOT_FOUND, "Unknown policy")
        return self.policies[version]

    async def get_run(self, run_id: UUID) -> RunRecord:
        if run_id not in self.runs:
            raise AdquantError(ErrorCode.NOT_FOUND, "Unknown run")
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
                    if existing.status == "running":
                        raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Still running")
                    if existing.status == "failed":
                        raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Previous failed")
                    return existing, True

        if any(r.status == "running" and r.parent_run_id is None for r in self.runs.values()):
            raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Another job active")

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


class InMemoryClickHouseRepo:
    def __init__(
        self,
        eu: EntityUniverseArrays,
        tel: HourlyTelemetryArrays,
        op: OperationalSnapshotArrays,
        *,
        fail_insert: bool = False,
    ) -> None:
        self.eu = eu
        self.tel = tel
        self.op = op
        self.fail_insert = fail_insert
        self.decisions_by_run: dict[UUID, list[BidDecisionRow]] = {}

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def read_entity_universe_arrays(self, _snapshot_id: UUID) -> EntityUniverseArrays:
        return self.eu

    async def read_hourly_telemetry_arrays(
        self, _snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        # Return rows in [start_ts, end_ts)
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

    async def read_operational_snapshots_at_hour(
        self, _snapshot_id: UUID, decision_hour: datetime
    ) -> OperationalSnapshotArrays:
        keep = [
            idx
            for idx, h in enumerate(self.op.effective_hour_ts)
            if ensure_utc(h) == ensure_utc(decision_hour)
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
        if self.fail_insert:
            raise AdquantError(ErrorCode.DEPENDENCY_UNAVAILABLE, "Simulated CH mid-insert failure")
        row_list = list(rows)
        self.decisions_by_run[run_id] = row_list
        return BatchVerificationResult(
            expected_rows=len(row_list),
            verified_rows=len(row_list),
            checksum=compute_decision_checksum(row_list),
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.decisions_by_run[run_id])

    async def read_prior_run_bids(
        self, run_id: UUID, decision_hour: datetime
    ) -> dict[tuple[UUID, str], float]:
        return {
            (r.campaign_id, r.search_term): float(r.final_bid_cents)
            if r.is_actionable
            else r.previous_bid_cents
            for r in self.decisions_by_run[run_id]
            if r.decision_hour == decision_hour
        }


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


@pytest.mark.asyncio
async def test_end_to_end_tiny_reconstruction() -> None:
    artifacts, snap = _make_sealed_tiny()
    eu, tel, op = _to_arrays(artifacts)
    pg: Any = InMemoryPostgresRepo(snap)
    ch: Any = InMemoryClickHouseRepo(eu, tel, op)

    target_hour = datetime(2026, 6, 3, 15, 0, tzinfo=UTC)
    req = BiddingRunRequest(
        decision_hour=target_hour,
        policy_version="v1",
        snapshot_id=snap.snapshot_id,
        random_seed=42,
    )
    res = await run_bidding(req, settings=Settings(), pg_repo=pg, ch_repo=ch)

    assert res.entities_evaluated == 60
    assert res.decisions_persisted == 60
    assert pg.runs[res.run_id].status == "completed"

    persisted = await ch.read_bid_decisions(res.run_id)
    assert len(persisted) == 60

    # Independently reconstruct every single decision from stored audit inputs
    cfg = PolicyConfig()
    op_map = {
        (r.sku_id, r.campaign_id): r
        for r in artifacts.operational_rows
        if r.effective_hour_ts == target_hour
    }
    midnight = target_hour.replace(hour=0, minute=0, second=0, microsecond=0)
    spend_today: dict[UUID, int] = {}
    for t in artifacts.telemetry_rows:
        if midnight <= t.hour_ts < target_hour:
            spend_today[t.campaign_id] = spend_today.get(t.campaign_id, 0) + t.spend_cents

    for row in persisted:
        alpha = row.prior_alpha0 + row.trailing_orders
        beta = row.prior_beta0 + (row.trailing_clicks - row.trailing_orders)
        assert row.posterior_alpha == pytest.approx(alpha)
        assert row.posterior_beta == pytest.approx(beta)
        assert row.selected_cvr == pytest.approx(alpha / (alpha + beta))

        expected_raw = (
            row.selected_cvr * row.aov_cents * row.margin_fraction * row.target_profit_factor
        )
        assert row.raw_bid_cents == pytest.approx(expected_raw)

        op_row = op_map[(row.sku_id, row.campaign_id)]
        recomputed = apply_guardrails(
            raw_bid_cents=[expected_raw],
            previous_bid_cents=[row.previous_bid_cents],
            inventory_units=[float(op_row.inventory_units)],
            avg_daily_sales=[float(op_row.avg_daily_sales)],
            spend_today_cents=[float(spend_today.get(row.campaign_id, 0))],
            daily_budget_cents=[float(op_row.daily_budget_cents)],
            utc_hour=target_hour.hour,
            config=cfg,
        )
        assert int(recomputed.final_bid_cents[0]) == row.final_bid_cents
        assert recomputed.primary_reasons[0] == row.primary_reason


@pytest.mark.asyncio
async def test_future_leakage_regression_and_midnight_boundary() -> None:
    artifacts, snap = _make_sealed_tiny()
    eu, tel, op = _to_arrays(artifacts)

    # Test midnight UTC: spend_today_cents must be 0 even with heavy 23:00 prior-day spend
    midnight_hour = datetime(2026, 6, 2, 0, 0, tzinfo=UTC)
    base_batch = build_feature_batch_from_arrays(
        snapshot=snap,
        decision_hour=midnight_hour,
        universe=eu,
        telemetry=tel,
        operational=op,
    )
    assert np.all(base_batch.spend_today_cents == 0.0)

    # Inject huge conversions at exact decision hour H and at H + 1h directly into telemetry arrays
    sample_cid = eu.campaign_ids[0]
    sample_term = eu.search_terms[0]
    sample_sku = eu.sku_ids[0]
    sample_clu = eu.cluster_ids[0]

    injected_tel = HourlyTelemetryArrays(
        hour_ts=[*tel.hour_ts, midnight_hour, midnight_hour + timedelta(hours=1)],
        campaign_ids=[*tel.campaign_ids, sample_cid, sample_cid],
        search_terms=[*tel.search_terms, sample_term, sample_term],
        sku_ids=[*tel.sku_ids, sample_sku, sample_sku],
        cluster_ids=[*tel.cluster_ids, sample_clu, sample_clu],
        impressions=np.concatenate([tel.impressions, np.array([1000, 1000], dtype=np.uint32)]),
        clicks=np.concatenate([tel.clicks, np.array([500, 500], dtype=np.uint32)]),
        orders=np.concatenate([tel.orders, np.array([450, 450], dtype=np.uint32)]),
        spend_cents=np.concatenate(
            [tel.spend_cents, np.array([50_000, 50_000], dtype=np.uint64)]
        ),
        revenue_cents=np.concatenate(
            [tel.revenue_cents, np.array([999_999, 999_999], dtype=np.uint64)]
        ),
    )

    leaked_batch = build_feature_batch_from_arrays(
        snapshot=snap,
        decision_hour=midnight_hour,
        universe=eu,
        telemetry=injected_tel,
        operational=op,
    )

    assert np.array_equal(base_batch.clicks, leaked_batch.clicks)
    assert np.array_equal(base_batch.orders, leaked_batch.orders)
    assert np.array_equal(
        base_batch.attributed_revenue_cents, leaked_batch.attributed_revenue_cents
    )
    assert np.array_equal(base_batch.spend_today_cents, leaked_batch.spend_today_cents)

    pg1: Any = InMemoryPostgresRepo(snap)
    ch1: Any = InMemoryClickHouseRepo(eu, tel, op)
    pg2: Any = InMemoryPostgresRepo(snap)
    ch2: Any = InMemoryClickHouseRepo(eu, injected_tel, op)

    req = BiddingRunRequest(decision_hour=midnight_hour, snapshot_id=snap.snapshot_id)
    r1 = await run_bidding(req, settings=Settings(), pg_repo=pg1, ch_repo=ch1)
    r2 = await run_bidding(req, settings=Settings(), pg_repo=pg2, ch_repo=ch2)
    assert r1.decision_checksum == r2.decision_checksum


@pytest.mark.asyncio
async def test_lifecycle_failure_concurrency_and_idempotency() -> None:
    artifacts, snap = _make_sealed_tiny()
    eu, tel, op = _to_arrays(artifacts)
    hour = datetime(2026, 6, 3, 12, 0, tzinfo=UTC)

    # 1. Mid-insert failure leaves run marked 'failed', never 'completed'
    pg_fail: Any = InMemoryPostgresRepo(snap)
    ch_fail: Any = InMemoryClickHouseRepo(eu, tel, op, fail_insert=True)
    with pytest.raises(AdquantError) as exc:
        await run_bidding(
            BiddingRunRequest(decision_hour=hour, snapshot_id=snap.snapshot_id),
            settings=Settings(),
            pg_repo=pg_fail,
            ch_repo=ch_fail,
        )
    assert exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE
    failed_runs = list(pg_fail.runs.values())
    assert len(failed_runs) == 1
    assert failed_runs[0].status == "failed"

    # 2. Idempotent retry returns original run without duplicating CH rows;
    #    reused key with different body raises EXECUTION_CONFLICT;
    #    active running job raises EXECUTION_CONFLICT.
    pg: Any = InMemoryPostgresRepo(snap)
    ch: Any = InMemoryClickHouseRepo(eu, tel, op)
    res1 = await run_bidding(
        BiddingRunRequest(
            decision_hour=hour, snapshot_id=snap.snapshot_id, idempotency_key="req-123"
        ),
        settings=Settings(),
        pg_repo=pg,
        ch_repo=ch,
    )
    assert res1.idempotent_replay is False

    res2 = await run_bidding(
        BiddingRunRequest(
            decision_hour=hour, snapshot_id=snap.snapshot_id, idempotency_key="req-123"
        ),
        settings=Settings(),
        pg_repo=pg,
        ch_repo=ch,
    )
    assert res2.idempotent_replay is True
    assert res2.run_id == res1.run_id
    assert len(ch.decisions_by_run) == 1

    with pytest.raises(AdquantError) as mismatch_exc:
        await run_bidding(
            BiddingRunRequest(
                decision_hour=hour,
                snapshot_id=snap.snapshot_id,
                random_seed=99,
                idempotency_key="req-123",
            ),
            settings=Settings(),
            pg_repo=pg,
            ch_repo=ch,
        )
    assert mismatch_exc.value.code == ErrorCode.EXECUTION_CONFLICT

    # Simulate active running job
    pg.runs[uuid4()] = RunRecord(
        run_id=uuid4(),
        run_type="bidding",
        status="running",
        policy_version="v1",
        snapshot_id=snap.snapshot_id,
        start_ts=hour,
        end_ts=hour + timedelta(hours=1),
        random_seed=42,
        request_payload_hash="other",
    )
    with pytest.raises(AdquantError) as active_exc:
        await run_bidding(
            BiddingRunRequest(decision_hour=hour, snapshot_id=snap.snapshot_id),
            settings=Settings(),
            pg_repo=pg,
            ch_repo=ch,
        )
    assert active_exc.value.code == ErrorCode.EXECUTION_CONFLICT


def test_missing_coverage_fails_and_cli_run_help_works() -> None:
    artifacts, snap = _make_sealed_tiny()
    eu, tel, op = _to_arrays(artifacts)

    # Hour outside eval window fails immediately with SNAPSHOT_INCOMPLETE
    with pytest.raises(AdquantError) as exc:
        build_feature_batch_from_arrays(
            snapshot=snap,
            decision_hour=datetime(2026, 6, 9, 0, 0, tzinfo=UTC),
            universe=eu,
            telemetry=tel,
            operational=op,
        )
    assert exc.value.code == ErrorCode.SNAPSHOT_INCOMPLETE

    help_res = runner.invoke(
        cli_app, ["run", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"}
    )
    assert help_res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    assert "--snapshot" in plain
    assert "--idempotency-key" in plain
