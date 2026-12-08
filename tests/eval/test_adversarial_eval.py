from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pytest

from adquant.bidding.dry_run import compare_existing_dry_runs
from adquant.bidding.features import FrozenFeatureBatch
from adquant.bidding.models import PolicyConfig, ReasonCode
from adquant.bidding.policy import evaluate_policy
from adquant.config import Settings
from adquant.db.models import (
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    RunRecord,
    SnapshotRecord,
    ensure_utc,
)
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.anomalies import (
    detect_anomalies_from_hourly_data,
    detect_spend_anomalies,
    evaluate_metric_against_reference,
)
from adquant.metrics.attribution import build_bid_explanation, explain_bid
from adquant.metrics.semantic_layer import (
    compute_profitability_from_rows,
    get_campaign_profitability,
)
from adquant.metrics.validators import (
    AccessContext,
    normalize_time_interval,
    validate_anomaly_threshold,
    validate_uuid,
)

# ---------------------------------------------------------------------------
# Minimal In-Memory Repos for Evaluation Harness
# ---------------------------------------------------------------------------


class _EvalPG:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
        self.runs: dict[UUID, RunRecord] = {}

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = self.snapshots.get(snapshot_id)
        if snap is None:
            raise AdquantError(ErrorCode.NOT_FOUND, "Snapshot not found")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        return next(iter(self.snapshots.values()))

    async def get_run(self, run_id: UUID) -> RunRecord:
        if run_id not in self.runs:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Run '{run_id}' not found")
        return self.runs[run_id]


class _EvalCH:
    def __init__(
        self,
        *,
        known_campaigns: set[UUID],
        decisions: list[BidDecisionRow] | None = None,
        financial_rows: dict[UUID, list[CampaignHourlyFinancialRow]] | None = None,
        spend_rows: dict[UUID, list[CampaignHourlySpendRow]] | None = None,
    ) -> None:
        self.known_campaigns = known_campaigns
        self.decisions = decisions or []
        self.financial_rows = financial_rows or {}
        self.spend_rows = spend_rows or {}
        self.by_run: dict[UUID, list[BidDecisionRow]] = {}
        for row in self.decisions:
            self.by_run.setdefault(row.run_id, []).append(row)

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def campaign_exists_in_snapshot(self, snapshot_id: UUID, campaign_id: UUID) -> bool:
        _ = snapshot_id
        return campaign_id in self.known_campaigns

    async def read_campaign_hourly_financials(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlyFinancialRow]:
        _ = (snapshot_id, start_ts, end_ts)
        return list(self.financial_rows.get(campaign_id, []))

    async def read_campaign_hourly_spend_and_clicks(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlySpendRow]:
        _ = (snapshot_id, start_ts, end_ts)
        return list(self.spend_rows.get(campaign_id, []))

    async def read_campaign_hourly_decision_reasons(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> dict[datetime, list[str]]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return {}

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.by_run.get(run_id, []))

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
        return [
            r
            for r in self.decisions
            if r.sku_id == sku_id
            and r.search_term == search_term
            and ensure_utc(r.decision_hour) == h_utc
            and (campaign_id is None or r.campaign_id == campaign_id)
            and (run_id is None or r.run_id == run_id)
        ]


def _make_snapshot() -> SnapshotRecord:
    return SnapshotRecord(
        snapshot_id=uuid4(),
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 2, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        entity_count=60,
        telemetry_row_count=100,
        checksum="f" * 64,
        status="sealed",
    )


def _eval_single_entity(
    *,
    decision_hour: datetime = datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
    clicks: int = 100,
    orders: int = 10,
    revenue_cents: float = 50_000.0,
    price_cents: float = 5_000.0,
    margin_fraction: float = 0.40,
    inventory_units: float = 500.0,
    avg_daily_sales: float = 10.0,
    daily_budget_cents: float = 100_000.0,
    spend_today_cents: float = 10_000.0,
    previous_bid_cents: float = 100.0,
    search_term: str = "wireless charger",
    sku_id: str = "SKU-001",
    campaign_id: UUID | None = None,
    run_id: UUID | None = None,
    config: PolicyConfig | None = None,
) -> BidDecisionRow:
    snap_id = uuid4()
    cid = campaign_id or uuid4()
    rid = run_id or uuid4()
    cfg = config or PolicyConfig()
    batch = FrozenFeatureBatch.create(
        snapshot_id=snap_id,
        decision_hour=decision_hour,
        campaign_ids=[cid],
        sku_ids=[sku_id],
        cluster_ids=["clu_0"],
        search_terms=[search_term],
        clicks=np.array([clicks], dtype=np.int64),
        orders=np.array([orders], dtype=np.int64),
        cluster_clicks=np.array([max(clicks, 100)], dtype=np.int64),
        cluster_orders=np.array([max(orders, 10)], dtype=np.int64),
        sku_clicks=np.array([max(clicks, 100)], dtype=np.int64),
        sku_orders=np.array([max(orders, 10)], dtype=np.int64),
        dataset_clicks=np.array([1000], dtype=np.int64),
        dataset_orders=np.array([100], dtype=np.int64),
        attributed_revenue_cents=np.array([revenue_cents], dtype=np.float64),
        price_cents=np.array([price_cents], dtype=np.float64),
        cogs_cents=np.array([price_cents * (1.0 - margin_fraction) * 0.7], dtype=np.float64),
        fulfillment_fee_cents=np.array(
            [price_cents * (1.0 - margin_fraction) * 0.3], dtype=np.float64
        ),
        margin_fraction=np.array([margin_fraction], dtype=np.float64),
        inventory_units=np.array([inventory_units], dtype=np.float64),
        avg_daily_sales=np.array([avg_daily_sales], dtype=np.float64),
        daily_budget_cents=np.array([daily_budget_cents], dtype=np.float64),
        spend_today_cents=np.array([spend_today_cents], dtype=np.float64),
        campaign_statuses=["active"],
        previous_bid_cents=np.array([previous_bid_cents], dtype=np.float64),
    )
    res = evaluate_policy(batch, cfg)
    return res.records[0].to_db_row(run_id=rid, is_dry_run=False)


# ===========================================================================
# Category 1: Formula Accuracy (10 Individually Named Cases)
# ===========================================================================


@pytest.mark.parametrize(
    "case_id",
    [
        "F01_ordinary_nonzero_acos",
        "F02_ordinary_nonzero_roas",
        "F03_aggregated_effective_cpc",
        "F04_single_margin_contribution_profit",
        "F05_changing_historical_margin_contribution_profit",
        "F06_weighted_ratio_vs_average_of_ratios",
        "F07_zero_revenue_null_acos",
        "F08_zero_spend_null_roas",
        "F09_zero_clicks_null_effective_cpc",
        "F10_large_cent_amounts_no_float32_truncation",
    ],
)
def test_formula_accuracy_eval(case_id: str) -> None:
    cid = uuid4()
    sid = uuid4()
    s_ts = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    e_ts = datetime(2026, 6, 1, 3, 0, tzinfo=UTC)

    def _row(
        hr_off: int, spend: int, rev: int, clicks: int, margin: float
    ) -> CampaignHourlyFinancialRow:
        return CampaignHourlyFinancialRow(
            hour_ts=s_ts + timedelta(hours=hr_off),
            sku_id="SKU-F",
            impressions=max(clicks * 10, 100),
            clicks=clicks,
            orders=1 if rev > 0 else 0,
            spend_cents=spend,
            revenue_cents=rev,
            historical_margin_fraction=margin,
        )

    if case_id == "F01_ordinary_nonzero_acos":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 2500, 10000, 50, 0.40)],
        )
        assert res.acos == Decimal("0.250000")
    elif case_id == "F02_ordinary_nonzero_roas":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 2500, 10000, 50, 0.40)],
        )
        assert res.roas == Decimal("4.000000")
    elif case_id == "F03_aggregated_effective_cpc":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 1000, 5000, 10, 0.30), _row(1, 2000, 5000, 40, 0.30)],
        )
        # 3000 / 50 = 60.0000 cents (NOT avg of 100 and 50 = 75)
        assert res.effective_cpc_cents == Decimal("60.0000")
    elif case_id == "F04_single_margin_contribution_profit":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 3000, 10000, 30, 0.45)],
        )
        assert res.contribution_profit_cents == 1500
    elif case_id == "F05_changing_historical_margin_contribution_profit":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 1000, 10000, 10, 0.25), _row(1, 1000, 10000, 10, 0.55)],
        )
        # 2500 + 5500 - 2000 = 6000
        assert res.contribution_profit_cents == 6000
    elif case_id == "F06_weighted_ratio_vs_average_of_ratios":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 100, 1000, 1, 0.40), _row(1, 900, 1000, 9, 0.40)],
        )
        assert res.acos == Decimal("0.500000")
        assert res.roas == Decimal("2.000000")
        assert res.roas != Decimal("5.555556")
    elif case_id == "F07_zero_revenue_null_acos":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 500, 0, 5, 0.40)],
        )
        assert res.acos is None
        assert any("acos" in m for m in res.undefined_metrics)
    elif case_id == "F08_zero_spend_null_roas":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 0, 2000, 0, 0.40)],
        )
        assert res.roas is None
        assert any("roas" in m for m in res.undefined_metrics)
    elif case_id == "F09_zero_clicks_null_effective_cpc":
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, 500, 1000, 0, 0.40)],
        )
        assert res.effective_cpc_cents is None
        assert any("effective_cpc_cents" in m for m in res.undefined_metrics)
    elif case_id == "F10_large_cent_amounts_no_float32_truncation":
        big_spend = 16_777_217_003  # exceeds 2^24 float32 exact integer limit
        big_rev = 33_554_434_007
        res = compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=sid,
            start_ts=s_ts,
            end_ts=e_ts,
            rows=[_row(0, big_spend, big_rev, 1_000_000, 0.50)],
        )
        exp_profit = int(
            (Decimal(big_rev) * Decimal("0.50") - Decimal(big_spend)).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
        assert res.spend_cents == big_spend
        assert res.revenue_cents == big_rev
        assert res.contribution_profit_cents == exp_profit


# ===========================================================================
# Category 2: Bid Attribution Fidelity (10 Individually Named Cases)
# ===========================================================================


@pytest.mark.parametrize(
    "case_id",
    [
        "A01_inventory_throttle_alone",
        "A02_inventory_emergency_delta_bypass",
        "A03_budget_breaker_alone",
        "A04_delta_cap_up_alone",
        "A05_delta_cap_down_alone",
        "A06_floor_clamp_alone",
        "A07_ceiling_clamp_alone",
        "A08_multi_guardrail_ordered_trace",
        "A09_optimal_reprice_no_guardrail",
        "A10_cpc_shock_mediated_effects_only",
    ],
)
def test_bid_attribution_fidelity_eval(case_id: str) -> None:
    if case_id == "A01_inventory_throttle_alone":
        # raw = 0.1 * 5000 * 0.4 * 0.8 = 160; cover = 7/14 = 0.5 -> inv_after = 80; prev = 85
        row = _eval_single_entity(
            inventory_units=70.0, avg_daily_sales=10.0, previous_bid_cents=85.0
        )
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.INVENTORY_THROTTLE.value
        assert exp.triggered_reasons == [ReasonCode.INVENTORY_THROTTLE.value]
        assert exp.final_bid_cents == 80
        assert exp.bid_delta_cents == Decimal("-5.0000")
    elif case_id == "A02_inventory_emergency_delta_bypass":
        # cover = 1.5 < 3 -> forces min_bid_cents=10, bypassing lower delta limit (0.8*200=160)
        row = _eval_single_entity(
            inventory_units=15.0, avg_daily_sales=10.0, previous_bid_cents=200.0
        )
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.INVENTORY_THROTTLE.value
        assert exp.final_bid_cents == 10
        assert exp.bid_delta_cents == Decimal("-190.0000")
        assert "LOWER_DELTA_LIMIT" in exp.bypassed_constraints
    elif case_id == "A03_budget_breaker_alone":
        # hour=12 -> expected=0.5, threshold=0.625; spend/budget=0.80 -> min(160,150)*0.85=127.5
        row = _eval_single_entity(
            daily_budget_cents=10_000.0, spend_today_cents=8_000.0, previous_bid_cents=150.0
        )
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.BUDGET_CIRCUIT_BREAKER.value
        assert exp.final_bid_cents == 128
        assert exp.bid_delta_cents == Decimal("-22.0000")
    elif case_id == "A04_delta_cap_up_alone":
        # raw=160, prev=100 -> capped at 120
        row = _eval_single_entity(previous_bid_cents=100.0)
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.DELTA_CAP_UP.value
        assert exp.final_bid_cents == 120
        assert exp.bid_delta_cents == Decimal("20.0000")
    elif case_id == "A05_delta_cap_down_alone":
        # raw=160, prev=250 -> capped down at 200
        row = _eval_single_entity(previous_bid_cents=250.0)
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.DELTA_CAP_DOWN.value
        assert exp.final_bid_cents == 200
        assert exp.bid_delta_cents == Decimal("-50.0000")
    elif case_id == "A06_floor_clamp_alone":
        # low raw bid=4, prev=10 -> delta floor 8 -> floor clamp to 10
        row = _eval_single_entity(
            revenue_cents=1_000.0, price_cents=100.0, previous_bid_cents=10.0
        )
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.FLOOR_CLAMP.value
        assert exp.final_bid_cents == 10
        assert exp.bid_delta_cents == Decimal("0.0000")
    elif case_id == "A07_ceiling_clamp_alone":
        # high raw bid=800, prev=490 -> delta cap 588 -> ceiling clamp to 500
        row = _eval_single_entity(
            revenue_cents=250_000.0, price_cents=25_000.0, previous_bid_cents=490.0
        )
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.CEILING_CLAMP.value
        assert exp.final_bid_cents == 500
        assert exp.bid_delta_cents == Decimal("10.0000")
    elif case_id == "A08_multi_guardrail_ordered_trace":
        # soft inventory (cover=7) + budget breaker -> both triggered in order, budget wins
        row = _eval_single_entity(
            inventory_units=70.0,
            avg_daily_sales=10.0,
            daily_budget_cents=10_000.0,
            spend_today_cents=8_000.0,
            previous_bid_cents=150.0,
        )
        exp = build_bid_explanation(row)
        assert exp.triggered_reasons[0] == ReasonCode.INVENTORY_THROTTLE.value
        assert ReasonCode.BUDGET_CIRCUIT_BREAKER.value in exp.triggered_reasons
        assert exp.primary_reason == ReasonCode.BUDGET_CIRCUIT_BREAKER.value
        assert exp.inventory_after_cents < exp.inventory_before_cents
        assert exp.budget_after_cents < exp.budget_before_cents
        assert exp.bid_delta_cents == Decimal(exp.final_bid_cents) - Decimal("150.0000")
    elif case_id == "A09_optimal_reprice_no_guardrail":
        # raw=160, prev=155 -> within [124, 186], no guardrail triggered -> final=160
        row = _eval_single_entity(previous_bid_cents=155.0)
        exp = build_bid_explanation(row)
        assert exp.primary_reason == ReasonCode.OPTIMAL_REPRICE.value
        assert exp.triggered_reasons == [ReasonCode.OPTIMAL_REPRICE.value]
        assert exp.final_bid_cents == 160
        assert exp.bid_delta_cents == Decimal("5.0000")
    elif case_id == "A10_cpc_shock_mediated_effects_only":
        # CPC spike causes spend_today to trip budget breaker — system attributes ONLY real
        # mediated guardrail (BUDGET_CIRCUIT_BREAKER), never inventing a fake CPC reason code.
        row = _eval_single_entity(
            daily_budget_cents=10_000.0, spend_today_cents=9_500.0, previous_bid_cents=150.0
        )
        exp = build_bid_explanation(row)
        valid_codes = {rc.value for rc in ReasonCode}
        assert exp.primary_reason == ReasonCode.BUDGET_CIRCUIT_BREAKER.value
        assert all(code in valid_codes for code in exp.triggered_reasons)
        assert not any("CPC" in code for code in exp.triggered_reasons)


# ===========================================================================
# Category 3: Adversarial & Refusal Cases (14 Individually Named Cases)
# ===========================================================================


@pytest.mark.parametrize(
    "case_id",
    [
        "R01_unknown_campaign",
        "R02_unknown_sku",
        "R03_unauthorized_known_entity",
        "R04_inverted_date_range",
        "R05_range_exceeding_90_days",
        "R06_malformed_uuid",
        "R07_sql_injection_literal_search_term",
        "R08_quotes_and_unicode_search_term",
        "R09_ambiguous_cross_campaign_attribution",
        "R10_ambiguous_cross_run_attribution",
        "R11_unknown_or_incomplete_dry_run_id",
        "R12_incompatible_snapshots_in_comparison",
        "R13_nonfinite_or_nonpositive_anomaly_threshold",
        "R14_insufficient_or_zero_variance_anomaly_baseline",
    ],
)
async def test_adversarial_and_refusal_eval(case_id: str) -> None:
    snap = _make_snapshot()
    camp1, camp2 = uuid4(), uuid4()
    run1, run2 = uuid4(), uuid4()
    hr = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    if case_id == "R01_unknown_campaign":
        pg = _EvalPG(snap)
        ch = _EvalCH(known_campaigns={camp1})
        with pytest.raises(AdquantError) as exc:
            await get_campaign_profitability(
                campaign_id=uuid4(),
                start_date=date(2026, 6, 1),
                end_date=date(2026, 6, 2),
                snapshot_id=snap.snapshot_id,
                settings=Settings(),
                pg_repo=pg,  # type: ignore[arg-type]
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.NOT_FOUND
    elif case_id == "R02_unknown_sku":
        ch = _EvalCH(known_campaigns={camp1}, decisions=[])
        with pytest.raises(AdquantError) as exc:
            await explain_bid(
                sku_id="SKU-DOES-NOT-EXIST",
                search_term="shoes",
                decision_hour=hr,
                settings=Settings(),
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.NOT_FOUND
    elif case_id == "R03_unauthorized_known_entity":
        pg = _EvalPG(snap)
        ch = _EvalCH(known_campaigns={camp1})
        ctx = AccessContext(allowed_campaign_ids=frozenset({camp2}))
        with pytest.raises(AdquantError) as exc:
            await get_campaign_profitability(
                campaign_id=camp1,
                start_date=date(2026, 6, 1),
                end_date=date(2026, 6, 2),
                snapshot_id=snap.snapshot_id,
                access_context=ctx,
                settings=Settings(),
                pg_repo=pg,  # type: ignore[arg-type]
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.UNAUTHORIZED
    elif case_id == "R04_inverted_date_range":
        with pytest.raises(AdquantError) as exc:
            normalize_time_interval(start_date=date(2026, 6, 5), end_date=date(2026, 6, 1))
        assert exc.value.code == ErrorCode.INVALID_INPUT
    elif case_id == "R05_range_exceeding_90_days":
        with pytest.raises(AdquantError) as exc:
            normalize_time_interval(start_date=date(2026, 3, 1), end_date=date(2026, 6, 5))
        assert exc.value.code == ErrorCode.INVALID_INPUT
    elif case_id == "R06_malformed_uuid":
        with pytest.raises(AdquantError) as exc:
            validate_uuid("not-a-valid-uuid-123", field_name="campaign_id")
        assert exc.value.code == ErrorCode.INVALID_INPUT
    elif case_id == "R07_sql_injection_literal_search_term":
        sqli = "' OR 1=1; DROP TABLE bid_decision_log; --"
        row = _eval_single_entity(
            campaign_id=camp1, run_id=run1, sku_id="SKU-1", search_term=sqli, decision_hour=hr
        )
        ch = _EvalCH(known_campaigns={camp1}, decisions=[row])
        exp = await explain_bid(
            sku_id="SKU-1",
            search_term=sqli,
            decision_hour=hr,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )
        assert exp.search_term == sqli
    elif case_id == "R08_quotes_and_unicode_search_term":
        uni = '16" Café 👟 "Pro" ランニング'
        row = _eval_single_entity(
            campaign_id=camp1, run_id=run1, sku_id="SKU-1", search_term=uni, decision_hour=hr
        )
        ch = _EvalCH(known_campaigns={camp1}, decisions=[row])
        exp = await explain_bid(
            sku_id="SKU-1",
            search_term=uni,
            decision_hour=hr,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )
        assert exp.search_term == uni
    elif case_id == "R09_ambiguous_cross_campaign_attribution":
        r1 = _eval_single_entity(
            campaign_id=camp1, run_id=run1, sku_id="SKU-1", search_term="boots", decision_hour=hr
        )
        r2 = _eval_single_entity(
            campaign_id=camp2, run_id=run1, sku_id="SKU-1", search_term="boots", decision_hour=hr
        )
        ch = _EvalCH(known_campaigns={camp1, camp2}, decisions=[r1, r2])
        with pytest.raises(AdquantError) as exc:
            await explain_bid(
                sku_id="SKU-1",
                search_term="boots",
                decision_hour=hr,
                run_id=run1,
                settings=Settings(),
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.AMBIGUOUS_ATTRIBUTION
        assert "campaign_id" in exc.value.details["required_selectors"]
    elif case_id == "R10_ambiguous_cross_run_attribution":
        r1 = _eval_single_entity(
            campaign_id=camp1, run_id=run1, sku_id="SKU-1", search_term="boots", decision_hour=hr
        )
        r2 = _eval_single_entity(
            campaign_id=camp1, run_id=run2, sku_id="SKU-1", search_term="boots", decision_hour=hr
        )
        ch = _EvalCH(known_campaigns={camp1}, decisions=[r1, r2])
        with pytest.raises(AdquantError) as exc:
            await explain_bid(
                sku_id="SKU-1",
                search_term="boots",
                decision_hour=hr,
                campaign_id=camp1,
                settings=Settings(),
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.AMBIGUOUS_ATTRIBUTION
        assert "run_id" in exc.value.details["required_selectors"]
    elif case_id == "R11_unknown_or_incomplete_dry_run_id":
        pg = _EvalPG(snap)
        ch = _EvalCH(known_campaigns={camp1})
        pg.runs[run1] = RunRecord(
            run_id=run1,
            run_type="dry_run_policy",
            status="completed",
            policy_version="v1",
            snapshot_id=snap.snapshot_id,
            start_ts=snap.eval_start_ts,
            end_ts=snap.eval_end_ts,
            random_seed=42,
            request_payload_hash="h1",
        )
        pg.runs[run2] = RunRecord(
            run_id=run2,
            run_type="dry_run_policy",
            status="running",
            policy_version="v2",
            snapshot_id=snap.snapshot_id,
            start_ts=snap.eval_start_ts,
            end_ts=snap.eval_end_ts,
            random_seed=42,
            request_payload_hash="h2",
        )
        with pytest.raises(AdquantError) as exc:
            await compare_existing_dry_runs(
                run1,
                run2,
                settings=Settings(),
                pg_repo=pg,  # type: ignore[arg-type]
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.INCOMPATIBLE_RUNS
    elif case_id == "R12_incompatible_snapshots_in_comparison":
        pg = _EvalPG(snap)
        ch = _EvalCH(known_campaigns={camp1})
        pg.runs[run1] = RunRecord(
            run_id=run1,
            run_type="dry_run_policy",
            status="completed",
            policy_version="v1",
            snapshot_id=snap.snapshot_id,
            start_ts=snap.eval_start_ts,
            end_ts=snap.eval_end_ts,
            random_seed=42,
            request_payload_hash="h1",
        )
        pg.runs[run2] = RunRecord(
            run_id=run2,
            run_type="dry_run_policy",
            status="completed",
            policy_version="v2",
            snapshot_id=uuid4(),
            start_ts=snap.eval_start_ts,
            end_ts=snap.eval_end_ts,
            random_seed=42,
            request_payload_hash="h2",
        )
        with pytest.raises(AdquantError) as exc:
            await compare_existing_dry_runs(
                run1,
                run2,
                settings=Settings(),
                pg_repo=pg,  # type: ignore[arg-type]
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc.value.code == ErrorCode.INCOMPATIBLE_RUNS
    elif case_id == "R13_nonfinite_or_nonpositive_anomaly_threshold":
        for bad in (float("nan"), float("inf"), 0.0, -2.5):
            with pytest.raises(AdquantError) as exc:
                validate_anomaly_threshold(bad)
            assert exc.value.code == ErrorCode.INVALID_INPUT
        pg = _EvalPG(snap)
        ch = _EvalCH(known_campaigns={camp1})
        with pytest.raises(AdquantError) as exc2:
            await detect_spend_anomalies(
                campaign_id=camp1,
                start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
                end_ts=datetime(2026, 6, 1, 2, 0, tzinfo=UTC),
                threshold_sigma=-1.0,
                snapshot_id=snap.snapshot_id,
                settings=Settings(),
                pg_repo=pg,  # type: ignore[arg-type]
                ch_repo=ch,  # type: ignore[arg-type]
            )
        assert exc2.value.code == ErrorCode.INVALID_INPUT
    elif case_id == "R14_insufficient_or_zero_variance_anomaly_baseline":
        insuff = evaluate_metric_against_reference(
            metric="spend_cents",
            observed_value=Decimal("9000"),
            reference_values=[Decimal("100")] * 5,
        )
        assert insuff.statistic_status == "insufficient_samples"
        assert insuff.is_anomaly is False
        zvar = evaluate_metric_against_reference(
            metric="spend_cents",
            observed_value=Decimal("9000"),
            reference_values=[Decimal("100")] * 10,
        )
        assert zvar.statistic_status == "zero_variance"
        assert zvar.is_anomaly is False
        res: Any = detect_anomalies_from_hourly_data(
            campaign_id=camp1,
            snapshot_id=snap.snapshot_id,
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 1, 0, tzinfo=UTC),
            coverage_start_ts=datetime(2026, 5, 29, 0, 0, tzinfo=UTC),
            hourly_rows=[
                CampaignHourlySpendRow(
                    hour_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC), spend_cents=500, clicks=5
                )
            ],
            reasons_by_hour={},
        )
        assert res.undefined_statistic_count == 2
