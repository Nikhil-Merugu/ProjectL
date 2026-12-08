from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import httpx
import numpy as np
from fastmcp import Client
from fastmcp.exceptions import ToolError

from adquant.api.main import create_app
from adquant.bidding.dry_run import run_dry_run
from adquant.bidding.models import DryRunRequest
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
from adquant.mcp.server import create_mcp_server
from adquant.metrics.attribution import explain_bid
from adquant.simulator.generator import generate_in_memory_snapshot
from adquant.simulator.profiles import ProfileName


@dataclass(frozen=True, slots=True)
class WalkthroughSummary:
    steps_completed: int
    health_live: dict[str, str]
    health_ready: dict[str, str]
    snapshot_id: UUID
    profile: ProfileName
    entity_count: int
    first_digest: str
    repeat_digest: str
    canonical_equal: bool
    top_divergence_term: str
    top_divergence_delta_cents: int
    explained_primary_reason: str
    mcp_profitability_spend_cents: int
    ambiguous_error_code: str
    projection_status: str
    benchmarks_present: bool


class _DemoPG:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
        v1_cfg = DbPolicyConfig(prior_strength=20, target_profit_factor=0.80)
        v2_cfg = DbPolicyConfig(prior_strength=40, target_profit_factor=0.70)
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Default Margin-Aware Baseline",
                config=v1_cfg,
                config_digest=v1_cfg.digest(),
                is_active=True,
            ),
            "v2": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000002"),
                version="v2",
                name="Conservative Shrinkage Candidate",
                config=v2_cfg,
                config_digest=v2_cfg.digest(),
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
        return self.snapshots[snapshot_id]

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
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


class _DemoCH:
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

        op_margin: dict[tuple[datetime, str, UUID], float] = {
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
        for (cid, hr, sku), acc in fin_agg.items():
            self._fin_rows.setdefault(cid, []).append(
                CampaignHourlyFinancialRow(
                    hour_ts=hr,
                    sku_id=sku,
                    impressions=acc[0],
                    clicks=acc[1],
                    orders=acc[2],
                    spend_cents=acc[3],
                    revenue_cents=acc[4],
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

    async def insert_bid_decisions(
        self, run_id: UUID, rows: list[BidDecisionRow]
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


async def run_in_memory_walkthrough(
    *,
    profile: ProfileName = "tiny",
    hours: int = 24,
    verbose: bool = True,
) -> WalkthroughSummary:
    """Execute the full 10-step Section 11 demonstration without requiring Docker."""
    cfg = Settings()

    # Step 2 (prepare fixture): Seed deterministic synthetic dataset (seed=42)
    artifacts = generate_in_memory_snapshot(profile, root_seed=42)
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
    eval_start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    eval_days = 7 if profile == "tiny" else 30
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile=profile,
        root_seed=42,
        warmup_start_ts=eval_start - timedelta(days=30),
        eval_start_ts=eval_start,
        eval_end_ts=eval_start + timedelta(days=eval_days),
        attribution_cutoff_ts=eval_start + timedelta(days=eval_days),
        entity_count=len(artifacts.plan.entity_rows),
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    pg = _DemoPG(snap)
    ch = _DemoCH(eu, tel, op)

    # Step 1: Verify /health/live and /health/ready
    rest_app = create_app(
        cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=rest_app), base_url="http://demo"
    ) as client:
        live = (await client.get("/health/live")).json()
        ready = (await client.get("/health/ready")).json()
    assert live == {"status": "alive"}
    assert ready["status"] == "ready"
    if verbose:
        print(f"[Step 1] Services healthy: live={live} ready={ready}")

    if verbose:
        print(
            f"[Step 2] Seeded & sealed snapshot={snap.snapshot_id} profile={profile} "
            f"entities={snap.entity_count} telemetry_rows={snap.telemetry_row_count}"
        )

    # Step 3: Compare v1 (M=20, factor=0.80) vs v2 (M=40, factor=0.70)
    replay_req = DryRunRequest(
        baseline_policy_version="v1",
        candidate_policy_version="v2",
        start_ts=eval_start,
        end_ts=eval_start + timedelta(hours=hours),
        snapshot_id=snap.snapshot_id,
        random_seed=42,
    )
    rep1 = await run_dry_run(
        replay_req,
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    if verbose:
        print(
            f"[Step 3] Replay v1 vs v2: decisions={rep1.decision_count} "
            f"changed={rep1.changed_decision_count} digest={rep1.canonical_digest[:16]}..."
        )

    # Step 4: Inspect top divergence
    assert rep1.top_divergences, "Expected at least one v1 vs v2 divergence"
    top = rep1.top_divergences[0]
    if verbose:
        print(
            f"[Step 4] Top divergence: hour={top.decision_hour.isoformat()} "
            f"campaign={top.campaign_id} term={top.search_term!r} "
            f"v1={top.baseline_final_bid_cents}c -> v2={top.candidate_final_bid_cents}c "
            f"(delta={top.bid_delta_cents:+d}c)"
        )

    # Step 5: Explain exact guardrail trace for top divergence (candidate v2 run)
    explained = await explain_bid(
        sku_id=top.sku_id,
        search_term=top.search_term,
        decision_hour=top.decision_hour,
        campaign_id=top.campaign_id,
        run_id=rep1.candidate_run_id,
        settings=cfg,
        ch_repo=ch,  # type: ignore[arg-type]
    )
    if verbose:
        print(
            f"[Step 5] Guardrail trace: alpha0={explained.alpha0:.3f} "
            f"beta0={explained.beta0:.3f} selected_cvr={explained.selected_cvr:.5f} "
            f"raw={explained.raw_bid_cents:.2f}c -> final={explained.final_bid_cents}c "
            f"primary={explained.primary_reason} bypassed={explained.bypassed_constraints}"
        )

    # Step 6: Repeat dry run and prove canonical equality
    rep2 = await run_dry_run(
        replay_req,
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    canonical_equal = (
        rep1.comparison_run_id != rep2.comparison_run_id
        and rep1.canonical_digest == rep2.canonical_digest
        and rep1.canonical_payload() == rep2.canonical_payload()
    )
    assert canonical_equal
    if verbose:
        print(
            f"[Step 6] Repeatability proven: run1={rep1.comparison_run_id} != "
            f"run2={rep2.comparison_run_id}, canonical_equal={canonical_equal}"
        )

    # Step 7 & 8: Query profitability and demonstrate refused ambiguous request through MCP
    mcp_server = create_mcp_server(
        cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    async with Client(mcp_server) as mcp_client:
        prof_res = await mcp_client.call_tool(
            "get_campaign_profitability",
            {
                "campaign_id": str(top.campaign_id),
                "start_date": "2026-06-01",
                "end_date": "2026-06-03",
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        prof_data = (
            prof_res.data
            if isinstance(getattr(prof_res, "data", None), dict)
            else json.loads(prof_res.content[0].text)  # type: ignore[union-attr]
        )
        if verbose:
            print(
                f"[Step 7] MCP profitability: spend={prof_data['spend_cents']}c "
                f"revenue={prof_data['revenue_cents']}c "
                f"profit={prof_data['contribution_profit_cents']}c "
                f"tacos_status={prof_data['tacos_status']}"
            )

        ambiguous_code = ""
        try:
            await mcp_client.call_tool(
                "explain_bid_change",
                {
                    "sku_id": top.sku_id,
                    "search_term": top.search_term,
                    "decision_hour": top.decision_hour.isoformat(),
                },
            )
        except ToolError as exc:
            err_payload = json.loads(str(exc))
            ambiguous_code = str(err_payload["error"]["code"])
        assert ambiguous_code == "AMBIGUOUS_ATTRIBUTION"
        if verbose:
            print(f"[Step 8] Ambiguous MCP request refused cleanly: code={ambiguous_code}")

    # Step 9: Present measured benchmark tiers from BENCHMARKS.md
    bench_path = Path("BENCHMARKS.md")
    benchmarks_present = bench_path.exists() and "replay_90d_full_108m" in bench_path.read_text(
        encoding="utf-8"
    )
    if verbose:
        print(
            f"[Step 9] Measured benchmarks committed in BENCHMARKS.md: "
            f"present={benchmarks_present}"
        )

    # Step 10: Articulate observational replay limitation
    assert rep1.projection_status == "unavailable"
    assert rep1.projected_spend_delta_cents is None
    assert rep1.projected_profit_delta_cents is None
    if verbose:
        print(
            f"[Step 10] Limitation disclosed: projection_status={rep1.projection_status} "
            f"reason={rep1.projection_reason!r}"
        )

    return WalkthroughSummary(
        steps_completed=10,
        health_live=live,
        health_ready=ready,
        snapshot_id=snap.snapshot_id,
        profile=profile,
        entity_count=snap.entity_count,
        first_digest=rep1.canonical_digest,
        repeat_digest=rep2.canonical_digest,
        canonical_equal=canonical_equal,
        top_divergence_term=top.search_term,
        top_divergence_delta_cents=top.bid_delta_cents,
        explained_primary_reason=explained.primary_reason,
        mcp_profitability_spend_cents=int(prof_data["spend_cents"]),
        ambiguous_error_code=ambiguous_code,
        projection_status=rep1.projection_status,
        benchmarks_present=benchmarks_present,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute the 10-step adquant demonstration.")
    parser.add_argument(
        "--mode",
        choices=["in-memory"],
        default="in-memory",
        help="Execution mode (in-memory runs without Docker).",
    )
    parser.add_argument(
        "--profile",
        choices=["tiny", "demo"],
        default="tiny",
        help="Dataset profile for demonstration.",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=24,
        help="Replay evaluation hours for quick demonstration.",
    )
    args = parser.parse_args(argv)
    profile_arg: Literal["tiny", "demo"] = args.profile
    summary = asyncio.run(
        run_in_memory_walkthrough(profile=profile_arg, hours=args.hours, verbose=True)
    )
    print(f"[demo] completed {summary.steps_completed}/10 steps successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
