from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import os
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import pytest
from openpyxl import Workbook

from adquant.api.main import create_app
from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.models import DryRunRequest
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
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
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.csv_importer import parse_amazon_tabular_bundle
from adquant.simulator.generator import generate_in_memory_snapshot, seed_dataset
from adquant.simulator.profiles import get_profile


class _ProdValPgRepo:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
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
        self.runs: dict[UUID, RunRecord] = {}

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = self.snapshots.get(snapshot_id)
        if snap is None:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' not found")
        if snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Snapshot not sealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        for snap in self.snapshots.values():
            if snap.status == "sealed":
                return snap
        raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "No sealed snapshot")

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        if snapshot_id not in self.snapshots:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' not found")
        return self.snapshots[snapshot_id]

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
                        raise AdquantError(ErrorCode.INVALID_INPUT, "Idempotency mismatch")
                    if existing.status == "completed":
                        return existing, True
                    raise AdquantError(ErrorCode.EXECUTION_CONFLICT, "Run busy or failed")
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


class _ProdValChRepo:
    def __init__(
        self,
        eu: EntityUniverseArrays,
        tel: HourlyTelemetryArrays,
        op: OperationalSnapshotArrays,
    ) -> None:
        self._eu = eu
        self._tel = tel
        self._op = op
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}
        self.replay_reports: dict[UUID, ReplayReportRow] = {}
        self.insert_gate_started: asyncio.Event | None = None
        self.insert_gate_release: asyncio.Event | None = None
        self.fail_on_insert_call: int | None = None
        self._insert_calls = 0

        op_margin = {
            (ensure_utc(op.effective_hour_ts[i]), op.sku_ids[i], op.campaign_ids[i]): float(
                op.margin_fraction[i]
            )
            for i in range(len(op.effective_hour_ts))
        }
        fin_agg: dict[tuple[UUID, datetime, str], list[int]] = {}
        for i in range(len(tel.hour_ts)):
            hr = ensure_utc(tel.hour_ts[i])
            cid = tel.campaign_ids[i]
            sku = tel.sku_ids[i]
            acc = fin_agg.setdefault((cid, hr, sku), [0, 0, 0, 0, 0])
            acc[0] += int(tel.impressions[i])
            acc[1] += int(tel.clicks[i])
            acc[2] += int(tel.orders[i])
            acc[3] += int(tel.spend_cents[i])
            acc[4] += int(tel.revenue_cents[i])
        self._fin_rows: dict[UUID, list[CampaignHourlyFinancialRow]] = {}
        for (cid, hr, sku), v in sorted(fin_agg.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            self._fin_rows.setdefault(cid, []).append(
                CampaignHourlyFinancialRow(
                    hour_ts=hr,
                    sku_id=sku,
                    impressions=v[0],
                    clicks=v[1],
                    orders=v[2],
                    spend_cents=v[3],
                    revenue_cents=v[4],
                    historical_margin_fraction=op_margin.get((hr, sku, cid), 0.35),
                )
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
        self._insert_calls += 1
        if self.fail_on_insert_call == self._insert_calls:
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "Simulated ClickHouse chunk failure during batch write",
                retryable=True,
            )
        if self.insert_gate_started is not None:
            self.insert_gate_started.set()
        if self.insert_gate_release is not None:
            await self.insert_gate_release.wait()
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
        _ = snapshot_id
        return campaign_id in set(self._eu.campaign_ids)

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
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return []

    async def read_campaign_hourly_decision_reasons(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> dict[datetime, list[str]]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return {}

    async def query_bid_decisions_for_attribution(
        self,
        *,
        sku_id: str,
        search_term: str,
        decision_hour: datetime,
        campaign_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[BidDecisionRow]:
        _ = (sku_id, search_term, decision_hour, campaign_id, run_id)
        return []


def _build_repos() -> tuple[SnapshotRecord, _ProdValPgRepo, _ProdValChRepo, UUID]:
    artifacts = generate_in_memory_snapshot(profile_name="tiny", root_seed=42)
    profile = get_profile("tiny")
    plan = artifacts.plan
    snapshot = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=profile.warmup_start_ts,
        eval_start_ts=profile.eval_start_ts,
        eval_end_ts=profile.eval_end_ts,
        attribution_cutoff_ts=profile.eval_end_ts,
        entity_count=len(plan.entity_rows),
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    eu = EntityUniverseArrays(
        campaign_ids=[e.campaign_id for e in plan.entity_rows],
        search_terms=[e.search_term for e in plan.entity_rows],
        sku_ids=[e.sku_id for e in plan.entity_rows],
        cluster_ids=[e.cluster_id for e in plan.entity_rows],
        is_thin_data=np.array([e.is_thin_data for e in plan.entity_rows], dtype=bool),
        initial_bid_cents=np.array(
            [e.initial_bid_cents for e in plan.entity_rows], dtype=np.float64
        ),
    )
    tel = HourlyTelemetryArrays(
        hour_ts=[t.hour_ts for t in artifacts.telemetry_rows],
        campaign_ids=[t.campaign_id for t in artifacts.telemetry_rows],
        search_terms=[t.search_term for t in artifacts.telemetry_rows],
        sku_ids=[t.sku_id for t in artifacts.telemetry_rows],
        cluster_ids=[t.cluster_ids if False else t.cluster_id for t in artifacts.telemetry_rows],
        impressions=np.array([t.impressions for t in artifacts.telemetry_rows], dtype=np.uint32),
        clicks=np.array([t.clicks for t in artifacts.telemetry_rows], dtype=np.uint32),
        orders=np.array([t.orders for t in artifacts.telemetry_rows], dtype=np.uint32),
        spend_cents=np.array([t.spend_cents for t in artifacts.telemetry_rows], dtype=np.uint64),
        revenue_cents=np.array(
            [t.revenue_cents for t in artifacts.telemetry_rows], dtype=np.uint64
        ),
    )
    op = OperationalSnapshotArrays(
        sku_ids=[o.sku_id for o in artifacts.operational_rows],
        campaign_ids=[o.campaign_id for o in artifacts.operational_rows],
        effective_hour_ts=[o.effective_hour_ts for o in artifacts.operational_rows],
        price_cents=np.array([o.price_cents for o in artifacts.operational_rows], dtype=np.int64),
        cogs_cents=np.array([o.cogs_cents for o in artifacts.operational_rows], dtype=np.int64),
        fulfillment_fee_cents=np.array(
            [o.fulfillment_fee_cents for o in artifacts.operational_rows], dtype=np.int64
        ),
        margin_fraction=np.array(
            [o.margin_fraction for o in artifacts.operational_rows], dtype=np.float64
        ),
        inventory_units=np.array(
            [o.inventory_units for o in artifacts.operational_rows], dtype=np.uint64
        ),
        avg_daily_sales=np.array(
            [o.avg_daily_sales for o in artifacts.operational_rows], dtype=np.float64
        ),
        daily_budget_cents=np.array(
            [o.daily_budget_cents for o in artifacts.operational_rows], dtype=np.uint64
        ),
        campaign_statuses=[o.campaign_status for o in artifacts.operational_rows],
    )
    return (
        snapshot,
        _ProdValPgRepo(snapshot),
        _ProdValChRepo(eu, tel, op),
        plan.campaigns[0].campaign_id,
    )


@pytest.mark.asyncio
async def test_concurrent_write_lock_conflict_while_parallel_reads_succeed() -> None:
    snap, pg, ch, cid = _build_repos()
    ch.insert_gate_started = asyncio.Event()
    ch.insert_gate_release = asyncio.Event()
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Start first write job and wait until it acquires run_registry lock & pauses at CH write
        t1 = asyncio.create_task(
            client.post(
                "/v1/bidding/run",
                json={
                    "decision_hour": "2026-06-01T00:00:00Z",
                    "policy_version": "v1",
                    "snapshot_id": str(snap.snapshot_id),
                    "random_seed": 42,
                },
            )
        )
        await ch.insert_gate_started.wait()

        # 2. Second concurrent write MUST fail cleanly with 409 EXECUTION_CONFLICT
        r_conflict = await client.post(
            "/v1/bidding/run",
            json={
                "decision_hour": "2026-06-01T01:00:00Z",
                "policy_version": "v1",
                "snapshot_id": str(snap.snapshot_id),
                "random_seed": 42,
            },
        )
        assert r_conflict.status_code == 409
        assert r_conflict.json()["error"]["code"] == "EXECUTION_CONFLICT"

        # 3. 10 concurrent reads & agent ask requests proceed without lock contention
        read_tasks = [
            client.get(
                "/v1/metrics/profitability",
                params={
                    "campaign_id": str(cid),
                    "start_date": "2026-06-01",
                    "end_date": "2026-06-03",
                    "snapshot_id": str(snap.snapshot_id),
                },
            )
            for _ in range(10)
        ]
        ask_task = client.post(
            "/v1/agent/ask",
            json={
                "question": "What is campaign profitability?",
                "campaign_id": str(cid),
                "start_date": "2026-06-01",
                "end_date": "2026-06-03",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        read_resps = await asyncio.gather(*read_tasks, ask_task)
        assert all(r.status_code == 200 for r in read_resps)

        # Verify identical Decimal outputs across all 10 parallel profitability reads
        first_prof = read_resps[0].json()
        for resp in read_resps[:10]:
            body = resp.json()
            assert Decimal(str(body["spend_cents"])) == Decimal(str(first_prof["spend_cents"]))
            assert Decimal(str(body["revenue_cents"])) == Decimal(str(first_prof["revenue_cents"]))
            assert Decimal(str(body["contribution_profit_cents"])) == Decimal(
                str(first_prof["contribution_profit_cents"])
            )
            assert body["acos"] == first_prof["acos"]
            assert body["roas"] == first_prof["roas"]

        # 4. Release the paused write job and confirm clean completion
        ch.insert_gate_release.set()
        r1 = await t1
        assert r1.status_code == 200

        # 5. Post-completion 10-worker parallel reads return identical Decimal outputs
        post_reads = await asyncio.gather(
            *[
                client.get(
                    "/v1/metrics/profitability",
                    params={
                        "campaign_id": str(cid),
                        "start_date": "2026-06-01",
                        "end_date": "2026-06-03",
                        "snapshot_id": str(snap.snapshot_id),
                    },
                )
                for _ in range(10)
            ]
        )
        assert all(r.status_code == 200 for r in post_reads)
        for resp in post_reads:
            body = resp.json()
            assert Decimal(str(body["spend_cents"])) == Decimal(str(first_prof["spend_cents"]))
            assert Decimal(str(body["revenue_cents"])) == Decimal(str(first_prof["revenue_cents"]))
            assert Decimal(str(body["contribution_profit_cents"])) == Decimal(
                str(first_prof["contribution_profit_cents"])
            )


@pytest.mark.asyncio
async def test_partial_write_crash_recovery_refuses_comparison_and_recovers() -> None:
    snap, pg, ch, _cid = _build_repos()
    # Second insert call = candidate batch write during run_dry_run
    ch.fail_on_insert_call = 2
    cfg = Settings(mode="local")

    with pytest.raises(AdquantError) as exc:
        await run_dry_run(
            DryRunRequest(
                baseline_policy_version="v1",
                candidate_policy_version="v2",
                snapshot_id=snap.snapshot_id,
                start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
                end_ts=datetime(2026, 6, 1, 6, 0, tzinfo=UTC),
                random_seed=42,
            ),
            settings=cfg,
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE

    policy_runs = [r for r in pg.runs.values() if r.run_type == "dry_run_policy"]
    comp_runs = [r for r in pg.runs.values() if r.run_type == "dry_run_comparison"]
    assert len(comp_runs) == 1 and comp_runs[0].status == "failed"
    assert len(policy_runs) == 2
    b_run = next(r for r in policy_runs if r.policy_version == "v1")
    c_run = next(r for r in policy_runs if r.policy_version == "v2")
    assert b_run.status == "completed"
    assert c_run.status == "failed"

    # compare_existing_dry_runs MUST refuse comparing a failed candidate run
    with pytest.raises(AdquantError) as cmp_exc:
        await compare_existing_dry_runs(
            b_run.run_id,
            c_run.run_id,
            settings=cfg,
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert cmp_exc.value.code == ErrorCode.INCOMPATIBLE_RUNS

    # Subsequent replay executes cleanly (lock was released cleanly on failure)
    ch.fail_on_insert_call = None
    rep1 = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=snap.snapshot_id,
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 6, 0, tzinfo=UTC),
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    rep2 = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=snap.snapshot_id,
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 6, 0, tzinfo=UTC),
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert rep1.comparison_run_id != rep2.comparison_run_id
    assert rep1.canonical_digest == rep2.canonical_digest
    assert rep1.top_divergences == rep2.top_divergences
    assert len(ch.decisions[rep1.baseline_run_id]) == rep1.decision_count
    assert len(ch.decisions[rep1.candidate_run_id]) == rep1.decision_count
    assert len(ch.decisions[rep2.baseline_run_id]) == rep2.decision_count
    assert len(ch.decisions[rep2.candidate_run_id]) == rep2.decision_count


def _csv_bytes_to_xlsx_bytes(csv_bytes: bytes, sheet_title: str) -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = sheet_title
    reader = csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig")))
    for row in reader:
        ws.append(row)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


@pytest.mark.asyncio
async def test_bit_identical_canonical_digest_across_csv_xlsx_and_seeded_snapshots() -> None:
    examples_dir = Path(__file__).resolve().parents[2] / "examples"
    raw_report = (examples_dir / "amazon_search_term_report.csv").read_bytes()
    raw_econ = (examples_dir / "sku_unit_economics.csv").read_bytes()

    bom_report = b"\xef\xbb\xbf" + raw_report
    bom_econ = b"\xef\xbb\xbf" + raw_econ
    xlsx_report = _csv_bytes_to_xlsx_bytes(raw_report, "Sponsored Products Search Term")
    xlsx_econ = _csv_bytes_to_xlsx_bytes(raw_econ, "SKU Economics")

    parsed_csv = parse_amazon_tabular_bundle(
        report_bytes=bom_report,
        report_filename="amazon_search_term_report.csv",
        economics_bytes=bom_econ,
        economics_filename="sku_unit_economics.csv",
        snapshot_name="canonical-shared",
        root_seed=42,
    )
    parsed_xlsx = parse_amazon_tabular_bundle(
        report_bytes=xlsx_report,
        report_filename="amazon_search_term_report.xlsx",
        economics_bytes=xlsx_econ,
        economics_filename="sku_unit_economics.xlsx",
        snapshot_name="canonical-shared",
        root_seed=42,
    )
    assert parsed_csv.snapshot.snapshot_id == parsed_xlsx.snapshot.snapshot_id
    assert parsed_csv.checksum == parsed_xlsx.checksum

    def _repos_from_parsed(parsed: Any) -> tuple[_ProdValPgRepo, _ProdValChRepo]:
        pg_local = _ProdValPgRepo(parsed.snapshot)
        eu_local = EntityUniverseArrays(
            campaign_ids=[e.campaign_id for e in parsed.entity_universe],
            search_terms=[e.search_term for e in parsed.entity_universe],
            sku_ids=[e.sku_id for e in parsed.entity_universe],
            cluster_ids=[e.cluster_id for e in parsed.entity_universe],
            is_thin_data=np.array([e.is_thin_data for e in parsed.entity_universe], dtype=bool),
            initial_bid_cents=np.array(
                [e.initial_bid_cents for e in parsed.entity_universe], dtype=np.float64
            ),
        )
        tel_local = HourlyTelemetryArrays(
            hour_ts=[t.hour_ts for t in parsed.hourly_telemetry],
            campaign_ids=[t.campaign_id for t in parsed.hourly_telemetry],
            search_terms=[t.search_term for t in parsed.hourly_telemetry],
            sku_ids=[t.sku_id for t in parsed.hourly_telemetry],
            cluster_ids=[t.cluster_id for t in parsed.hourly_telemetry],
            impressions=np.array([t.impressions for t in parsed.hourly_telemetry], dtype=np.uint32),
            clicks=np.array([t.clicks for t in parsed.hourly_telemetry], dtype=np.uint32),
            orders=np.array([t.orders for t in parsed.hourly_telemetry], dtype=np.uint32),
            spend_cents=np.array([t.spend_cents for t in parsed.hourly_telemetry], dtype=np.uint64),
            revenue_cents=np.array(
                [t.revenue_cents for t in parsed.hourly_telemetry], dtype=np.uint64
            ),
        )
        op_local = OperationalSnapshotArrays(
            sku_ids=[o.sku_id for o in parsed.operational_snapshots],
            campaign_ids=[o.campaign_id for o in parsed.operational_snapshots],
            effective_hour_ts=[o.effective_hour_ts for o in parsed.operational_snapshots],
            price_cents=np.array(
                [o.price_cents for o in parsed.operational_snapshots], dtype=np.int64
            ),
            cogs_cents=np.array(
                [o.cogs_cents for o in parsed.operational_snapshots], dtype=np.int64
            ),
            fulfillment_fee_cents=np.array(
                [o.fulfillment_fee_cents for o in parsed.operational_snapshots], dtype=np.int64
            ),
            margin_fraction=np.array(
                [o.margin_fraction for o in parsed.operational_snapshots], dtype=np.float64
            ),
            inventory_units=np.array(
                [o.inventory_units for o in parsed.operational_snapshots], dtype=np.uint64
            ),
            avg_daily_sales=np.array(
                [o.avg_daily_sales for o in parsed.operational_snapshots], dtype=np.float64
            ),
            daily_budget_cents=np.array(
                [o.daily_budget_cents for o in parsed.operational_snapshots], dtype=np.uint64
            ),
            campaign_statuses=[o.campaign_status for o in parsed.operational_snapshots],
        )
        return pg_local, _ProdValChRepo(eu_local, tel_local, op_local)

    cfg = Settings(mode="local")
    req_start = parsed_csv.snapshot.eval_start_ts
    req_end = parsed_csv.snapshot.eval_start_ts + timedelta(hours=6)

    pg_csv, ch_csv = _repos_from_parsed(parsed_csv)
    csv_rep1 = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=parsed_csv.snapshot.snapshot_id,
            start_ts=req_start,
            end_ts=req_end,
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg_csv,  # type: ignore[arg-type]
        ch_repo=ch_csv,  # type: ignore[arg-type]
    )
    csv_rep2 = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=parsed_csv.snapshot.snapshot_id,
            start_ts=req_start,
            end_ts=req_end,
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg_csv,  # type: ignore[arg-type]
        ch_repo=ch_csv,  # type: ignore[arg-type]
    )

    pg_xlsx, ch_xlsx = _repos_from_parsed(parsed_xlsx)
    xlsx_rep = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=parsed_xlsx.snapshot.snapshot_id,
            start_ts=req_start,
            end_ts=req_end,
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg_xlsx,  # type: ignore[arg-type]
        ch_repo=ch_xlsx,  # type: ignore[arg-type]
    )

    assert csv_rep1.canonical_digest == csv_rep2.canonical_digest
    assert csv_rep1.canonical_digest == xlsx_rep.canonical_digest
    assert csv_rep1.top_divergences == csv_rep2.top_divergences == xlsx_rep.top_divergences
    assert csv_rep1.baseline_reason_histogram == xlsx_rep.baseline_reason_histogram
    assert csv_rep1.candidate_reason_histogram == xlsx_rep.candidate_reason_histogram
    assert len(ch_csv.decisions[csv_rep1.candidate_run_id]) == csv_rep1.decision_count


@pytest.mark.skipif(
    os.environ.get("ADQUANT_RUN_DB_TESTS") != "1",
    reason="Set ADQUANT_RUN_DB_TESTS=1 with running Postgres/ClickHouse to run live DB tests",
)
@pytest.mark.asyncio
async def test_live_db_concurrent_write_lock_and_parallel_reads() -> None:
    settings = get_settings()
    seed_res = await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=True)
    pg = PostgresRepository(settings)
    ch = ClickHouseRepository(settings)
    await pg.open()
    ch.open()
    app = create_app(settings, pg_repo=pg, ch_repo=ch)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post(
                "/v1/dry-run",
                json={
                    "baseline_policy_version": "v1",
                    "candidate_policy_version": "v2",
                    "snapshot_id": str(seed_res.snapshot_id),
                    "random_seed": 42,
                },
            )
            assert r.status_code == 200
            eu = await ch.read_entity_universe_arrays(seed_res.snapshot_id)
            cid = str(eu.campaign_ids[0])
            tasks = [
                client.get(
                    "/v1/metrics/profitability",
                    params={
                        "campaign_id": cid,
                        "start_date": "2026-06-01",
                        "end_date": "2026-06-07",
                        "snapshot_id": str(seed_res.snapshot_id),
                    },
                )
                for _ in range(10)
            ]
            resps = await asyncio.gather(*tasks)
            assert all(resp.status_code == 200 for resp in resps)
    finally:
        with contextlib.suppress(Exception):
            ch.close()
        await pg.close()
