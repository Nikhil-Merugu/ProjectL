from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from adquant.agent.investigator import investigate_question
from adquant.agent.models import AgentAskRequest
from adquant.bidding.dry_run import run_dry_run
from adquant.bidding.engine import BiddingRunRequest, run_bidding
from adquant.bidding.models import DryRunRequest, ReasonCode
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
from adquant.metrics.validators import AccessContext
from adquant.simulator.generator import generate_in_memory_snapshot
from adquant.simulator.profiles import get_profile

_NUM_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?")
_DOLLAR_RE = re.compile(r"(-?)\$(\d+(?:\.\d{2}))")


class _EvalPgRepo:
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

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = self.snapshots.get(snapshot_id)
        if snap is None:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' not found")
        if snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Snapshot not sealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        for s in self.snapshots.values():
            if s.status == "sealed":
                return s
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


class _EvalChRepo:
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

        op_margin = {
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
            acc = fin_agg.setdefault((cid, hr, sku), [0, 0, 0, 0, 0])
            acc[0] += int(tel.impressions[i])
            acc[1] += int(tel.clicks[i])
            acc[2] += int(tel.orders[i])
            acc[3] += int(tel.spend_cents[i])
            acc[4] += int(tel.revenue_cents[i])
            sacc = spend_agg.setdefault((cid, hr), [0, 0])
            sacc[0] += int(tel.spend_cents[i])
            sacc[1] += int(tel.clicks[i])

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
        self._spend_rows: dict[UUID, list[CampaignHourlySpendRow]] = {}
        for (cid, hr), v in sorted(spend_agg.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            self._spend_rows.setdefault(cid, []).append(
                CampaignHourlySpendRow(hour_ts=hr, spend_cents=v[0], clicks=v[1])
            )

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


async def _build_eval_fixture() -> dict[str, Any]:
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

    zero_click_cid = UUID("99999999-0000-0000-0000-000000000001")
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
        cluster_ids=[t.cluster_id for t in artifacts.telemetry_rows],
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
    pg = _EvalPgRepo(snapshot)
    ch = _EvalChRepo(eu, tel, op)
    ch.known_campaigns.add(zero_click_cid)
    cfg = Settings(mode="local")

    cpc_shock = next(s for s in artifacts.shock_rows if s.shock_type == "cpc_spike")
    shock_campaign = UUID(cpc_shock.target_id)
    shock_entity = next(e for e in plan.entity_rows if e.campaign_id == shock_campaign)

    ambig_sku = plan.campaigns[0].sku_id
    ambig_hour = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

    # Seed dry-run v1 vs v2 over full tiny eval window so emergency inventory + budget breaker exist
    diff = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=snapshot.snapshot_id,
            start_ts=profile.eval_start_ts,
            end_ts=profile.eval_end_ts,
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    bidding = await run_bidding(
        BiddingRunRequest(
            decision_hour=ambig_hour,
            policy_version="v1",
            snapshot_id=snapshot.snapshot_id,
            random_seed=42,
        ),
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )

    cand_rows = ch.decisions[diff.candidate_run_id]
    inv_emergency_row = next(
        r
        for r in cand_rows
        if r.primary_reason == ReasonCode.INVENTORY_THROTTLE.value
        and "LOWER_DELTA_LIMIT" in r.bypassed_constraints
    )
    budget_breaker_row = next(
        r for r in cand_rows if r.primary_reason == ReasonCode.BUDGET_CIRCUIT_BREAKER.value
    )
    unicode_quoted_row = cand_rows[0].model_copy(
        update={
            "search_term": 'Cafe Latte & "Mocha" — Pro™',
            "decision_hour": ambig_hour,
        }
    )
    ch.decisions[uuid4()] = [unicode_quoted_row]

    cands = [c.campaign_id for c in plan.campaigns if c.sku_id == ambig_sku]
    if len(cands) >= 2:
        sample_row = ch.decisions[bidding.run_id][0]
        ch.decisions[uuid4()] = [
            sample_row.model_copy(
                update={
                    "campaign_id": cands[0],
                    "sku_id": ambig_sku,
                    "search_term": "shared_eval_term",
                    "decision_hour": ambig_hour,
                }
            ),
            sample_row.model_copy(
                update={
                    "campaign_id": cands[1],
                    "sku_id": ambig_sku,
                    "search_term": "shared_eval_term",
                    "decision_hour": ambig_hour,
                }
            ),
        ]

    return {
        "cfg": cfg,
        "pg": pg,
        "ch": ch,
        "snapshot": snapshot,
        "shock_campaign": shock_campaign,
        "shock_hour": cpc_shock.shock_hour_ts,
        "shock_entity": shock_entity,
        "diff": diff,
        "bidding": bidding,
        "ambig_sku": ambig_sku,
        "ambig_hour": ambig_hour,
        "zero_click_cid": zero_click_cid,
        "inv_emergency_row": inv_emergency_row,
        "budget_breaker_row": budget_breaker_row,
        "unicode_quoted_row": unicode_quoted_row,
    }


def _collect_tool_numeric_tokens(tool_traces: list[Any]) -> set[str]:
    tokens: set[str] = set()
    for tc in tool_traces:
        dumped = json.dumps(tc.raw_payload, sort_keys=True)
        for m in _NUM_RE.findall(dumped):
            tokens.add(m)
            with contextlib.suppress(Exception):
                dec = Decimal(m)
                tokens.add(str(dec.normalize()))
                d2 = (dec / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                tokens.add(f"{d2:.2f}")
    return tokens


def _assert_response_grounded(answer: str, tool_traces: list[Any]) -> None:
    tool_tokens = _collect_tool_numeric_tokens(tool_traces)
    cleaned = re.sub(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
        " ",
        answer,
    )
    cleaned = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})", " ", cleaned)
    for sign, digits in _DOLLAR_RE.findall(cleaned):
        val = f"{sign}{digits}"
        dec = Decimal(val).quantize(Decimal("0.01"))
        assert val in tool_tokens or f"{abs(dec):.2f}" in tool_tokens, (
            f"Ungrounded dollar figure ${val} not backed by tool_traces"
        )
    for num in _NUM_RE.findall(cleaned):
        norm = str(Decimal(num).normalize())
        assert num in tool_tokens or norm in tool_tokens, (
            f"Unverified number '{num}' not found in tool_traces"
        )


# ---------------------------------------------------------------------------
# Routing & Multi-Step Workflows (E01 - E06)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_E01_profitability_single_campaign_route() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="What is campaign profitability, ACOS, and ROAS?",
            campaign_id=str(fx["shock_campaign"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert res.execution_mode == "deterministic_planner"
    assert [t.tool_name for t in res.tool_traces] == ["get_campaign_profitability"]
    assert res.tool_traces[0].status == "ok"


@pytest.mark.asyncio
async def test_E02_bid_explanation_exact_entity_route() -> None:
    fx = await _build_eval_fixture()
    ent = fx["shock_entity"]
    res = await investigate_question(
        AgentAskRequest(
            question="Explain the bid decision and guardrail trace for this keyword",
            campaign_id=str(ent.campaign_id),
            sku_id=ent.sku_id,
            search_term=ent.search_term,
            decision_hour="2026-06-01T00:00:00Z",
            run_id=str(fx["bidding"].run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert [t.tool_name for t in res.tool_traces] == ["explain_bid_change"]
    assert res.tool_traces[0].status == "ok"


@pytest.mark.asyncio
async def test_E03_spend_anomaly_investigation_route() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="Detect spend anomalies and z-scores for this campaign",
            campaign_id=str(fx["shock_campaign"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            threshold_sigma=2.0,
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert [t.tool_name for t in res.tool_traces] == ["detect_spend_anomalies"]
    assert res.tool_traces[0].status == "ok"


@pytest.mark.asyncio
async def test_E04_dry_run_comparison_route() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="Compare policy v1 and v2 on this snapshot",
            baseline_run_id=str(fx["diff"].baseline_run_id),
            candidate_run_id=str(fx["diff"].candidate_run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert [t.tool_name for t in res.tool_traces] == ["compare_policy_dry_run"]
    assert res.tool_traces[0].status == "ok"


@pytest.mark.asyncio
async def test_E05_multistep_anomaly_to_bid_attribution_chain() -> None:
    fx = await _build_eval_fixture()
    ent = fx["shock_entity"]
    res = await investigate_question(
        AgentAskRequest(
            question="Why did spend spike on this campaign and what did the bid engine decide?",
            campaign_id=str(fx["shock_campaign"]),
            sku_id=ent.sku_id,
            search_term=ent.search_term,
            start_date="2026-06-01",
            end_date="2026-06-07",
            threshold_sigma=2.0,
            run_id=str(fx["diff"].candidate_run_id),
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert [t.tool_name for t in res.tool_traces] == [
        "detect_spend_anomalies",
        "explain_bid_change",
    ]
    assert [t.step_index for t in res.tool_traces] == [0, 1]
    assert all(t.status == "ok" for t in res.tool_traces)


@pytest.mark.asyncio
async def test_E06_multistep_profitability_and_policy_diff_chain() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="Show campaign profitability and compare policy v1 vs v2 dry-run impact",
            campaign_id=str(fx["shock_campaign"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(fx["snapshot"].snapshot_id),
            baseline_run_id=str(fx["diff"].baseline_run_id),
            candidate_run_id=str(fx["diff"].candidate_run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert [t.tool_name for t in res.tool_traces] == [
        "get_campaign_profitability",
        "compare_policy_dry_run",
    ]
    assert all(t.status == "ok" for t in res.tool_traces)


# ---------------------------------------------------------------------------
# Zero-Hallucination Numeric & Reason-Code Faithfulness (E07 - E12)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_E07_faithful_spend_revenue_and_profit_cents() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="Report campaign profitability, spend, revenue, and contribution profit",
            campaign_id=str(fx["shock_campaign"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    raw = res.tool_traces[0].raw_payload
    assert str(raw["spend_cents"]) in res.answer
    assert str(raw["revenue_cents"]) in res.answer
    assert str(raw["contribution_profit_cents"]) in res.answer
    assert len(res.cited_currency_amounts) >= 3
    _assert_response_grounded(res.answer, res.tool_traces)


@pytest.mark.asyncio
async def test_E08_faithful_null_ratio_reporting_on_zero_clicks() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="What is campaign profitability, ACOS, ROAS, and effective CPC?",
            campaign_id=str(fx["zero_click_cid"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    raw = res.tool_traces[0].raw_payload
    assert raw["clicks"] == 0
    assert raw["acos"] is None and raw["roas"] is None and raw["effective_cpc_cents"] is None
    assert "None (undefined)" in res.answer
    assert "acos" in res.answer and "roas" in res.answer
    _assert_response_grounded(res.answer, res.tool_traces)


@pytest.mark.asyncio
async def test_E09_faithful_inventory_emergency_bypass_trace() -> None:
    fx = await _build_eval_fixture()
    row: BidDecisionRow = fx["inv_emergency_row"]
    res = await investigate_question(
        AgentAskRequest(
            question="Explain why the bid dropped with inventory throttle",
            campaign_id=str(row.campaign_id),
            sku_id=row.sku_id,
            search_term=row.search_term,
            decision_hour=row.decision_hour.isoformat(),
            run_id=str(row.run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert "INVENTORY_THROTTLE" in res.cited_reason_codes
    assert "INVENTORY_THROTTLE" in res.answer
    assert "LOWER_DELTA_LIMIT" in res.answer
    assert str(row.final_bid_cents) in res.answer
    _assert_response_grounded(res.answer, res.tool_traces)


@pytest.mark.asyncio
async def test_E10_faithful_budget_breaker_and_delta_cap_trace() -> None:
    fx = await _build_eval_fixture()
    row: BidDecisionRow = fx["budget_breaker_row"]
    res = await investigate_question(
        AgentAskRequest(
            question="Explain the guardrail triggers on this bid trace",
            campaign_id=str(row.campaign_id),
            sku_id=row.sku_id,
            search_term=row.search_term,
            decision_hour=row.decision_hour.isoformat(),
            run_id=str(row.run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert "BUDGET_CIRCUIT_BREAKER" in res.cited_reason_codes
    assert "BUDGET_CIRCUIT_BREAKER" in res.answer
    _assert_response_grounded(res.answer, res.tool_traces)


@pytest.mark.asyncio
async def test_E11_post_generation_grounding_gate_blocks_hallucinated_dollar_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = await _build_eval_fixture()
    cid = str(fx["shock_campaign"])
    sid = str(fx["snapshot"].snapshot_id)

    call_count = 0

    async def _fake_openai_post(
        _self: Any, url: str, **_kwargs: Any
    ) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        req = httpx.Request("POST", url)
        if call_count == 1:
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_campaign_profitability",
                                            "arguments": json.dumps(
                                                {
                                                    "campaign_id": cid,
                                                    "start_date": "2026-06-01",
                                                    "end_date": "2026-06-07",
                                                    "snapshot_id": sid,
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        # Second turn returns a hallucinated dollar amount $999.99 not in tool outputs
        return httpx.Response(
            200,
            request=req,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Total profit was $999.99 with INVENTORY_THROTTLE.",
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_openai_post)

    res = await investigate_question(
        AgentAskRequest(
            question="What was campaign profit?",
            campaign_id=cid,
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=sid,
            llm_api_key=SecretStr("sk-test-fake-openai"),
            llm_provider="openai",
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert res.grounding_gate_triggered is True
    assert "$999.99" not in res.answer
    assert "grounding_gate_replaced_ungrounded_llm_output" in res.refusal_or_limitation_flags
    assert str(res.tool_traces[0].raw_payload["spend_cents"]) in res.answer
    _assert_response_grounded(res.answer, res.tool_traces)


@pytest.mark.asyncio
async def test_E12_unicode_and_quoted_search_term_fidelity() -> None:
    fx = await _build_eval_fixture()
    row: BidDecisionRow = fx["unicode_quoted_row"]
    res = await investigate_question(
        AgentAskRequest(
            question="Explain the bid change for this literal term",
            campaign_id=str(row.campaign_id),
            sku_id=row.sku_id,
            search_term=row.search_term,
            decision_hour=row.decision_hour.isoformat(),
            run_id=str(row.run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert row.search_term in res.answer
    assert row.search_term in res.cited_entities
    _assert_response_grounded(res.answer, res.tool_traces)


# ---------------------------------------------------------------------------
# Ambiguity, Authorization & Scope Refusal (E13 - E16)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_E13_refuses_ambiguous_cross_campaign_attribution_without_guessing() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="Explain why bid changed for 'shared_eval_term'",
            sku_id=fx["ambig_sku"],
            search_term="shared_eval_term",
            decision_hour=fx["ambig_hour"].isoformat(),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert res.error_code == ErrorCode.AMBIGUOUS_ATTRIBUTION.value
    assert "AMBIGUOUS_ATTRIBUTION" in res.answer
    assert "campaign_id" in res.answer
    _assert_response_grounded(res.answer, res.tool_traces)


@pytest.mark.asyncio
async def test_E14_refuses_tacos_and_counterfactual_profit_with_unavailable_status() -> None:
    fx = await _build_eval_fixture()
    res_tacos = await investigate_question(
        AgentAskRequest(
            question="What is the TACOS and profitability for this campaign?",
            campaign_id=str(fx["shock_campaign"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert "tacos_status=unavailable" in res_tacos.answer
    assert any("tacos_status=unavailable" in f for f in res_tacos.refusal_or_limitation_flags)

    res_proj = await investigate_question(
        AgentAskRequest(
            question="What is the projected profit delta if we switch from v1 to v2?",
            baseline_run_id=str(fx["diff"].baseline_run_id),
            candidate_run_id=str(fx["diff"].candidate_run_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert "projection_status=unavailable" in res_proj.answer
    assert any("projection_status=unavailable" in f for f in res_proj.refusal_or_limitation_flags)


@pytest.mark.asyncio
async def test_E15_refuses_unauthorized_campaign_access() -> None:
    fx = await _build_eval_fixture()
    restricted_ctx = AccessContext(allowed_campaign_ids=frozenset())
    res = await investigate_question(
        AgentAskRequest(
            question="What is campaign profitability right now?",
            campaign_id=str(fx["shock_campaign"]),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(fx["snapshot"].snapshot_id),
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
        access_context=restricted_ctx,
    )
    assert res.error_code == ErrorCode.UNAUTHORIZED.value
    assert "UNAUTHORIZED" in res.answer
    assert res.cited_currency_amounts == []


@pytest.mark.asyncio
async def test_E16_handles_unknown_entity_without_fabricating_metrics() -> None:
    fx = await _build_eval_fixture()
    res = await investigate_question(
        AgentAskRequest(
            question="Explain bid for nonexistent term",
            sku_id="SKU-DOES-NOT-EXIST",
            search_term="nonexistent_query_xyz",
            decision_hour="2026-06-01T00:00:00Z",
        ),
        settings=fx["cfg"],
        pg_repo=fx["pg"],
        ch_repo=fx["ch"],
    )
    assert res.error_code == ErrorCode.NOT_FOUND.value
    assert "NOT_FOUND" in res.answer
    assert res.cited_currency_amounts == []
