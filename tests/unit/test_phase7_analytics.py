from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID, uuid4

import pytest

from adquant.config import Settings
from adquant.db.clickhouse import (
    _SQL_ATTRIBUTION_BASE,
    _SQL_ATTRIBUTION_WITH_CAMPAIGN,
    _SQL_ATTRIBUTION_WITH_CAMPAIGN_AND_RUN,
    _SQL_ATTRIBUTION_WITH_RUN,
    _SQL_READ_CAMPAIGN_HOURLY_FINANCIALS,
)
from adquant.db.models import (
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    SnapshotRecord,
    ensure_utc,
)
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.anomalies import (
    detect_anomalies_from_hourly_data,
    detect_spend_anomalies,
    evaluate_metric_against_reference,
)
from adquant.metrics.attribution import explain_bid
from adquant.metrics.semantic_layer import (
    compute_profitability_from_rows,
    get_campaign_profitability,
)
from adquant.metrics.validators import (
    AccessContext,
    normalize_time_interval,
    validate_anomaly_threshold,
    validate_decision_hour,
    validate_search_term,
    validate_uuid,
)


class InMemoryAnalyticsPostgresRepo:
    def __init__(self, snapshot: SnapshotRecord) -> None:
        self.snapshots: dict[UUID, SnapshotRecord] = {snapshot.snapshot_id: snapshot}
        self.call_count = 0

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        self.call_count += 1
        snap = self.snapshots.get(snapshot_id)
        if snap is None:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' not found")
        if snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "Snapshot not sealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        self.call_count += 1
        for snap in self.snapshots.values():
            if snap.status == "sealed":
                return snap
        raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "No sealed snapshot")


class InMemoryAnalyticsClickHouseRepo:
    def __init__(
        self,
        *,
        known_campaigns: set[UUID],
        financial_rows: dict[UUID, list[CampaignHourlyFinancialRow]] | None = None,
        spend_rows: dict[UUID, list[CampaignHourlySpendRow]] | None = None,
        decision_reasons: dict[UUID, dict[datetime, list[str]]] | None = None,
        decisions: list[BidDecisionRow] | None = None,
    ) -> None:
        self.known_campaigns = known_campaigns
        self.financial_rows = financial_rows or {}
        self.spend_rows = spend_rows or {}
        self.decision_reasons = decision_reasons or {}
        self.decisions = decisions or []
        self.call_count = 0

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def campaign_exists_in_snapshot(
        self, snapshot_id: UUID, campaign_id: UUID
    ) -> bool:
        _ = snapshot_id
        self.call_count += 1
        return campaign_id in self.known_campaigns

    async def read_campaign_hourly_financials(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[CampaignHourlyFinancialRow]:
        _ = snapshot_id
        self.call_count += 1
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        return [
            r
            for r in self.financial_rows.get(campaign_id, [])
            if s_utc <= ensure_utc(r.hour_ts) < e_utc
        ]

    async def read_campaign_hourly_spend_and_clicks(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[CampaignHourlySpendRow]:
        _ = snapshot_id
        self.call_count += 1
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        return [
            r
            for r in self.spend_rows.get(campaign_id, [])
            if s_utc <= ensure_utc(r.hour_ts) < e_utc
        ]

    async def read_campaign_hourly_decision_reasons(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> dict[datetime, list[str]]:
        _ = snapshot_id
        self.call_count += 1
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        raw = self.decision_reasons.get(campaign_id, {})
        return {
            ensure_utc(hr): list(reasons)
            for hr, reasons in raw.items()
            if s_utc <= ensure_utc(hr) < e_utc
        }

    async def query_bid_decisions_for_attribution(
        self,
        *,
        sku_id: str,
        search_term: str,
        decision_hour: datetime,
        campaign_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[BidDecisionRow]:
        self.call_count += 1
        h_utc = ensure_utc(decision_hour)
        out: list[BidDecisionRow] = []
        for r in self.decisions:
            if (
                r.sku_id == sku_id
                and r.search_term == search_term
                and ensure_utc(r.decision_hour) == h_utc
                and (campaign_id is None or r.campaign_id == campaign_id)
                and (run_id is None or r.run_id == run_id)
            ):
                out.append(r)
        return sorted(out, key=lambda r: (str(r.run_id), str(r.campaign_id), r.search_term))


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
        checksum="a" * 64,
        status="sealed",
    )


def _make_decision_row(
    *,
    run_id: UUID,
    snapshot_id: UUID,
    campaign_id: UUID,
    sku_id: str,
    search_term: str,
    decision_hour: datetime,
    previous_bid_cents: float = 100.0,
    final_bid_cents: int = 115,
    primary_reason: str = "OPTIMAL_REPRICE",
) -> BidDecisionRow:
    return BidDecisionRow(
        run_id=run_id,
        snapshot_id=snapshot_id,
        policy_version="v1",
        decision_hour=decision_hour,
        campaign_id=campaign_id,
        sku_id=sku_id,
        search_term=search_term,
        cluster_id="clu_1",
        is_dry_run=False,
        is_actionable=True,
        failure_code="",
        trailing_clicks=25,
        trailing_orders=3,
        cluster_cvr=0.08,
        prior_source="cluster",
        prior_alpha0=1.6,
        prior_beta0=18.4,
        posterior_alpha=4.6,
        posterior_beta=40.4,
        selected_cvr=4.6 / 45.0,
        pricing_mode="posterior_mean",
        aov_cents=3500.0,
        aov_source="trailing_observations",
        margin_fraction=0.40,
        target_profit_factor=0.80,
        expected_contribution_per_click_cents=(4.6 / 45.0) * 3500.0 * 0.40,
        previous_bid_cents=previous_bid_cents,
        raw_bid_cents=(4.6 / 45.0) * 3500.0 * 0.40 * 0.80,
        inventory_before_cents=114.4889,
        inventory_after_cents=114.4889,
        budget_before_cents=114.4889,
        budget_after_cents=114.4889,
        delta_before_cents=114.4889,
        delta_after_cents=114.4889,
        bounds_before_cents=114.4889,
        bounds_after_cents=114.4889,
        pre_round_bid_cents=114.4889,
        final_bid_cents=final_bid_cents,
        triggered_reasons=[primary_reason],
        primary_reason=primary_reason,
        bypassed_constraints=[],
    )


def test_validators_dates_uuids_literal_terms_and_access_context() -> None:
    uid = uuid4()
    assert validate_uuid(str(uid), field_name="campaign_id") == uid
    with pytest.raises(AdquantError) as bad_uuid:
        validate_uuid("not-a-uuid", field_name="campaign_id")
    assert bad_uuid.value.code == ErrorCode.INVALID_INPUT

    # Literal search terms are never trimmed or lowercased
    assert validate_search_term("  Running Shoes  ") == "  Running Shoes  "
    assert validate_search_term("café 👟 '; DROP TABLE x;--") == "café 👟 '; DROP TABLE x;--"
    with pytest.raises(AdquantError):
        validate_search_term("")

    # Threshold validation
    assert validate_anomaly_threshold(2.5) == 2.5
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(AdquantError):
            validate_anomaly_threshold(bad)

    # Inclusive date conversion -> [start_date 00:00Z, (end_date + 1d) 00:00Z)
    s_utc, e_utc = normalize_time_interval(
        start_date=date(2026, 6, 1),
        end_date=date(2026, 6, 7),
        observed_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
    )
    assert s_utc == datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    assert e_utc == datetime(2026, 6, 8, 0, 0, tzinfo=UTC)

    # Reject inverted, >90d, mixed, and future windows
    with pytest.raises(AdquantError):
        normalize_time_interval(start_date=date(2026, 6, 5), end_date=date(2026, 6, 1))
    with pytest.raises(AdquantError):
        normalize_time_interval(
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC) + timedelta(days=91),
        )
    with pytest.raises(AdquantError):
        normalize_time_interval(
            start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_date=date(2026, 6, 2),
        )
    with pytest.raises(AdquantError):
        normalize_time_interval(
            start_ts=datetime(2026, 6, 7, 0, 0, tzinfo=UTC),
            end_ts=datetime(2026, 6, 9, 0, 0, tzinfo=UTC),
            observed_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        )

    # Decision hour alignment
    assert validate_decision_hour("2026-06-01T12:00:00+00:00") == datetime(
        2026, 6, 1, 12, 0, tzinfo=UTC
    )
    with pytest.raises(AdquantError):
        validate_decision_hour(datetime(2026, 6, 1, 12, 30, tzinfo=UTC))

    # AccessContext enforcement
    ctx = AccessContext(allowed_campaign_ids=frozenset({uid}))
    ctx.authorize_campaign(uid)
    with pytest.raises(AdquantError) as unauth:
        ctx.authorize_campaign(uuid4())
    assert unauth.value.code == ErrorCode.UNAUTHORIZED


async def test_independent_decimal_financial_ground_truth() -> None:
    snap = _make_snapshot()
    cid = uuid4()
    empty_cid = uuid4()

    # Multi-hour rows with changing historical margins and large cent values (>2^24 float32 limit)
    rows = [
        CampaignHourlyFinancialRow(
            hour_ts=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
            sku_id="SKU-1",
            impressions=5000,
            clicks=100,
            orders=10,
            spend_cents=100_000_000_123,
            revenue_cents=1_000_000_000_456,
            historical_margin_fraction=0.35,
        ),
        CampaignHourlyFinancialRow(
            hour_ts=datetime(2026, 6, 1, 11, 0, tzinfo=UTC),
            sku_id="SKU-1",
            impressions=8000,
            clicks=300,
            orders=25,
            spend_cents=900_000_000_789,
            revenue_cents=1_000_000_000_111,
            historical_margin_fraction=0.425,
        ),
        CampaignHourlyFinancialRow(
            hour_ts=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
            sku_id="SKU-1",
            impressions=200,
            clicks=10,
            orders=1,
            spend_cents=100_000_000_001,
            revenue_cents=100_000_000_002,
            historical_margin_fraction=0.20,
        ),
    ]

    # Independent ground truth using Decimal
    exp_spend = sum(r.spend_cents for r in rows)
    exp_rev = sum(r.revenue_cents for r in rows)
    exp_clicks = sum(r.clicks for r in rows)
    exp_contrib = int(
        (
            sum(
                Decimal(r.revenue_cents) * Decimal(str(r.historical_margin_fraction))
                for r in rows
            )
            - Decimal(exp_spend)
        ).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )
    exp_acos = (Decimal(exp_spend) / Decimal(exp_rev)).quantize(
        Decimal("0.000001"), rounding=ROUND_HALF_UP
    )
    exp_roas = (Decimal(exp_rev) / Decimal(exp_spend)).quantize(
        Decimal("0.000001"), rounding=ROUND_HALF_UP
    )
    exp_cpc = (Decimal(exp_spend) / Decimal(exp_clicks)).quantize(
        Decimal("0.0001"), rounding=ROUND_HALF_UP
    )

    pg = InMemoryAnalyticsPostgresRepo(snap)
    ch = InMemoryAnalyticsClickHouseRepo(
        known_campaigns={cid, empty_cid},
        financial_rows={cid: rows, empty_cid: []},
    )

    res = await get_campaign_profitability(
        campaign_id=cid,
        start_date=date(2026, 6, 1),
        end_date=date(2026, 6, 1),
        snapshot_id=snap.snapshot_id,
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )

    assert res.spend_cents == exp_spend
    assert res.revenue_cents == exp_rev
    assert res.clicks == exp_clicks
    assert res.contribution_profit_cents == exp_contrib
    assert res.acos == exp_acos
    assert res.roas == exp_roas
    assert res.effective_cpc_cents == exp_cpc
    # Verify weighted ACOS differs from naive unweighted average of hourly ACOS (~0.666667)
    assert res.acos != Decimal("0.666667")
    assert res.tacos is None
    assert res.tacos_status == "unavailable"
    assert res.insufficient_data is False
    assert res.undefined_metrics == []

    # Verify native-grain pre-aggregation CTE exists in ClickHouse SQL template
    assert "WITH telemetry_hourly AS" in _SQL_READ_CAMPAIGN_HOURLY_FINANCIALS
    assert "ops_hourly AS" in _SQL_READ_CAMPAIGN_HOURLY_FINANCIALS

    # Zero denominators: spend=0, revenue=0, clicks=0 (valid entity, empty telemetry)
    empty_res = await get_campaign_profitability(
        campaign_id=empty_cid,
        start_date=date(2026, 6, 1),
        end_date=date(2026, 6, 1),
        snapshot_id=snap.snapshot_id,
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert empty_res.insufficient_data is True
    assert empty_res.spend_cents == 0
    assert empty_res.revenue_cents == 0
    assert empty_res.clicks == 0
    assert empty_res.acos is None
    assert empty_res.roas is None
    assert empty_res.effective_cpc_cents is None
    assert len(empty_res.undefined_metrics) == 3

    # Zero-revenue but positive-spend/clicks -> only ACOS is null
    zero_rev = compute_profitability_from_rows(
        campaign_id=cid,
        snapshot_id=snap.snapshot_id,
        start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        end_ts=datetime(2026, 6, 1, 1, 0, tzinfo=UTC),
        rows=[
            CampaignHourlyFinancialRow(
                hour_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
                sku_id="SKU-1",
                impressions=100,
                clicks=5,
                orders=0,
                spend_cents=500,
                revenue_cents=0,
                historical_margin_fraction=0.40,
            )
        ],
    )
    assert zero_rev.acos is None
    assert zero_rev.roas == Decimal("0.000000")
    assert zero_rev.effective_cpc_cents == Decimal("100.0000")
    assert zero_rev.contribution_profit_cents == -500
    assert len(zero_rev.undefined_metrics) == 1

    # Unknown campaign -> NOT_FOUND
    with pytest.raises(AdquantError) as nf:
        await get_campaign_profitability(
            campaign_id=uuid4(),
            start_date=date(2026, 6, 1),
            end_date=date(2026, 6, 1),
            snapshot_id=snap.snapshot_id,
            settings=Settings(),
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert nf.value.code == ErrorCode.NOT_FOUND

    # AccessContext refusal BEFORE touching DB (never leaks whether campaign exists)
    pg_calls_before = pg.call_count
    ch_calls_before = ch.call_count
    restricted = AccessContext(allowed_campaign_ids=frozenset({cid}))
    with pytest.raises(AdquantError) as unauth:
        await get_campaign_profitability(
            campaign_id=uuid4(),
            start_date=date(2026, 6, 1),
            end_date=date(2026, 6, 1),
            snapshot_id=snap.snapshot_id,
            access_context=restricted,
            settings=Settings(),
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert unauth.value.code == ErrorCode.UNAUTHORIZED
    assert pg.call_count == pg_calls_before
    assert ch.call_count == ch_calls_before


async def test_attribution_exact_reconstruction_ambiguity_and_literal_safety() -> None:
    snap = _make_snapshot()
    run1, run2 = uuid4(), uuid4()
    camp1, camp2 = uuid4(), uuid4()
    hour = datetime(2026, 6, 1, 14, 0, tzinfo=UTC)
    tricky_term = "  Café 👟 '; DROP TABLE bid_decision_log; --  "

    rows = [
        _make_decision_row(
            run_id=run1,
            snapshot_id=snap.snapshot_id,
            campaign_id=camp1,
            sku_id="SKU-A",
            search_term=tricky_term,
            decision_hour=hour,
            previous_bid_cents=100.0,
            final_bid_cents=114,
        ),
        _make_decision_row(
            run_id=run1,
            snapshot_id=snap.snapshot_id,
            campaign_id=camp2,
            sku_id="SKU-A",
            search_term=tricky_term,
            decision_hour=hour,
            previous_bid_cents=80.0,
            final_bid_cents=96,
            primary_reason="DELTA_CAP_UP",
        ),
        _make_decision_row(
            run_id=run2,
            snapshot_id=snap.snapshot_id,
            campaign_id=camp1,
            sku_id="SKU-A",
            search_term=tricky_term,
            decision_hour=hour,
            previous_bid_cents=100.0,
            final_bid_cents=90,
            primary_reason="BUDGET_CIRCUIT_BREAKER",
        ),
        # Distinct case-sensitive term that must NEVER collide with tricky_term
        _make_decision_row(
            run_id=run1,
            snapshot_id=snap.snapshot_id,
            campaign_id=camp1,
            sku_id="SKU-A",
            search_term="Running Shoes",
            decision_hour=hour,
            previous_bid_cents=50.0,
            final_bid_cents=60,
        ),
    ]

    ch = InMemoryAnalyticsClickHouseRepo(known_campaigns={camp1, camp2}, decisions=rows)

    # Verify SQL templates bind literal search_term and never hide ambiguity with LIMIT 1
    for tmpl in (
        _SQL_ATTRIBUTION_BASE,
        _SQL_ATTRIBUTION_WITH_CAMPAIGN,
        _SQL_ATTRIBUTION_WITH_RUN,
        _SQL_ATTRIBUTION_WITH_CAMPAIGN_AND_RUN,
    ):
        assert "{search_term:String}" in tmpl
        assert "LIMIT 1" not in tmpl

    # Unique match by (sku_id, literal search_term, decision_hour)
    exact = await explain_bid(
        sku_id="SKU-A",
        search_term="Running Shoes",
        decision_hour=hour,
        settings=Settings(),
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert exact.final_bid_cents == 60
    assert exact.bid_delta_cents == Decimal("10.0000")

    # Case-sensitivity: lowercase "running shoes" does NOT match "Running Shoes"
    with pytest.raises(AdquantError) as nf:
        await explain_bid(
            sku_id="SKU-A",
            search_term="running shoes",
            decision_hour=hour,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert nf.value.code == ErrorCode.NOT_FOUND

    # Cross-campaign + cross-run collision -> AMBIGUOUS_ATTRIBUTION requiring both selectors
    with pytest.raises(AdquantError) as amb_both:
        await explain_bid(
            sku_id="SKU-A",
            search_term=tricky_term,
            decision_hour=hour,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert amb_both.value.code == ErrorCode.AMBIGUOUS_ATTRIBUTION
    assert set(amb_both.value.details["required_selectors"]) == {"campaign_id", "run_id"}

    # Providing only run1 still collides across camp1 & camp2 -> requires campaign_id
    with pytest.raises(AdquantError) as amb_camp:
        await explain_bid(
            sku_id="SKU-A",
            search_term=tricky_term,
            decision_hour=hour,
            run_id=run1,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert amb_camp.value.code == ErrorCode.AMBIGUOUS_ATTRIBUTION
    assert amb_camp.value.details["required_selectors"] == ["campaign_id"]

    # Providing only camp1 still collides across run1 & run2 -> requires run_id
    with pytest.raises(AdquantError) as amb_run:
        await explain_bid(
            sku_id="SKU-A",
            search_term=tricky_term,
            decision_hour=hour,
            campaign_id=camp1,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert amb_run.value.code == ErrorCode.AMBIGUOUS_ATTRIBUTION
    assert amb_run.value.details["required_selectors"] == ["run_id"]

    # Providing both camp1 and run2 uniquely reconstructs stored decision with tricky literal term
    resolved = await explain_bid(
        sku_id="SKU-A",
        search_term=tricky_term,
        decision_hour=hour,
        campaign_id=camp1,
        run_id=run2,
        settings=Settings(),
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert resolved.run_id == run2
    assert resolved.campaign_id == camp1
    assert resolved.search_term == tricky_term
    assert resolved.final_bid_cents == 90
    assert resolved.bid_delta_cents == Decimal("-10.0000")
    assert resolved.primary_reason == "BUDGET_CIRCUIT_BREAKER"

    # AccessContext prevents unauthorized caller from discovering hidden collisions
    restricted = AccessContext(allowed_campaign_ids=frozenset({camp2}))
    only_camp2 = await explain_bid(
        sku_id="SKU-A",
        search_term=tricky_term,
        decision_hour=hour,
        access_context=restricted,
        settings=Settings(),
        ch_repo=ch,  # type: ignore[arg-type]
    )
    assert only_camp2.campaign_id == camp2


async def test_anomaly_detection_boundaries_and_context() -> None:
    snap = _make_snapshot()
    cid = uuid4()

    # Pure statistic boundary checks: <7 samples, zero variance, positive vs negative deviation
    insuff = evaluate_metric_against_reference(
        metric="spend_cents",
        observed_value=Decimal("5000"),
        reference_values=[Decimal("100")] * 6,
    )
    assert insuff.statistic_status == "insufficient_samples"
    assert insuff.is_anomaly is False
    assert insuff.z_score is None

    zero_var = evaluate_metric_against_reference(
        metric="spend_cents",
        observed_value=Decimal("5000"),
        reference_values=[Decimal("100")] * 10,
    )
    assert zero_var.statistic_status == "zero_variance"
    assert zero_var.reference_pop_stddev == Decimal("0.0000")
    assert zero_var.is_anomaly is False

    neg_dip = evaluate_metric_against_reference(
        metric="spend_cents",
        observed_value=Decimal("0"),
        reference_values=[Decimal("1000"), Decimal("1010"), Decimal("990")] * 4,
    )
    assert neg_dip.statistic_status == "defined"
    assert neg_dip.z_score is not None and neg_dip.z_score < Decimal("-2.5")
    assert neg_dip.is_anomaly is False  # positive deviations only

    # Full 14-day same-UTC-hour scenario across 4 target hours on 2026-06-02:
    # Hour 10:00 -> big positive spend & CPC spike (>2.5 sigma), plus 2 contextual audit reasons
    # Hour 11:00 -> big negative dip (should NOT be flagged)
    # Hour 12:00 -> 0 clicks observed (CPC undefined_observed) + zero-variance spend baseline
    # Hour 13:00 -> only 6 nonzero-click reference days -> CPC insufficient_samples
    target_day = datetime(2026, 6, 2, 0, 0, tzinfo=UTC)
    spend_rows: list[CampaignHourlySpendRow] = []

    for d in range(1, 15):
        ref_day = target_day - timedelta(days=d)
        # Hour 10 baseline: alternating 900/1100 spend, 10 clicks (CPC 90/110 -> mean 100, sigma 10)
        s10 = 900 if d % 2 == 0 else 1100
        spend_rows.append(
            CampaignHourlySpendRow(
                hour_ts=ref_day.replace(hour=10), spend_cents=s10, clicks=10
            )
        )
        # Hour 11 baseline: alternating 900/1100 spend, 10 clicks
        spend_rows.append(
            CampaignHourlySpendRow(
                hour_ts=ref_day.replace(hour=11), spend_cents=s10, clicks=10
            )
        )
        # Hour 12 baseline: constant 500 spend, 5 clicks -> zero variance
        spend_rows.append(
            CampaignHourlySpendRow(
                hour_ts=ref_day.replace(hour=12), spend_cents=500, clicks=5
            )
        )
        # Hour 13 baseline: only 6 days have clicks > 0 (remaining 8 are 0-click hours)
        if d <= 6:
            spend_rows.append(
                CampaignHourlySpendRow(
                    hour_ts=ref_day.replace(hour=13),
                    spend_cents=800 + d * 20,
                    clicks=8,
                )
            )
        else:
            spend_rows.append(
                CampaignHourlySpendRow(
                    hour_ts=ref_day.replace(hour=13), spend_cents=0, clicks=0
                )
            )

    # Target hours on 2026-06-02
    spend_rows.extend(
        [
            # Hour 10: spend=2000 (z = (2000-1000)/100 = +10.0), CPC=200 (z = +10.0)
            CampaignHourlySpendRow(
                hour_ts=target_day.replace(hour=10), spend_cents=2000, clicks=10
            ),
            # Hour 11: negative dip spend=100 (z = -9.0) -> NOT flagged
            CampaignHourlySpendRow(
                hour_ts=target_day.replace(hour=11), spend_cents=100, clicks=10
            ),
            # Hour 12: zero clicks, spend=0 against constant 500 baseline -> zero_variance + undef
            CampaignHourlySpendRow(
                hour_ts=target_day.replace(hour=12), spend_cents=0, clicks=0
            ),
            # Hour 13: CPC spike but only 6 nonzero-click reference days -> insufficient_samples
            CampaignHourlySpendRow(
                hour_ts=target_day.replace(hour=13), spend_cents=500, clicks=1
            ),
        ]
    )

    reasons = {
        target_day.replace(hour=10): ["DELTA_CAP_UP", "OPTIMAL_REPRICE"],
    }

    pg = InMemoryAnalyticsPostgresRepo(snap)
    ch = InMemoryAnalyticsClickHouseRepo(
        known_campaigns={cid},
        spend_rows={cid: spend_rows},
        decision_reasons={cid: reasons},
    )

    res = await detect_spend_anomalies(
        campaign_id=cid,
        start_ts=target_day.replace(hour=10),
        end_ts=target_day.replace(hour=14),
        threshold_sigma=2.5,
        snapshot_id=snap.snapshot_id,
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )

    assert res.evaluated_hours == 4
    # Only hour 10 spend_cents and effective_cpc_cents are flagged (both z=+10.0)
    assert len(res.anomalies) == 2
    assert {a.metric for a in res.anomalies} == {"spend_cents", "effective_cpc_cents"}
    for event in res.anomalies:
        assert event.hour_ts == target_day.replace(hour=10)
        assert event.z_score == Decimal("10.000000")
        assert event.valid_sample_count == 14
        assert event.audit_context_reasons == ["DELTA_CAP_UP", "OPTIMAL_REPRICE"]
        assert "not proof of causation" in event.context_note

    # Hour 11: negative dip -> defined, not anomalous
    h11 = res.hour_diagnostics[1]
    assert h11.spend.statistic_status == "defined"
    assert h11.spend.is_anomaly is False
    assert h11.spend.z_score == Decimal("-9.000000")

    # Hour 12: zero-variance spend + undefined_observed CPC
    h12 = res.hour_diagnostics[2]
    assert h12.spend.statistic_status == "zero_variance"
    assert h12.effective_cpc.statistic_status == "undefined_observed"

    # Hour 13: zero-click hours excluded -> only 6 valid CPC samples -> insufficient_samples
    h13 = res.hour_diagnostics[3]
    assert h13.effective_cpc.valid_sample_count == 6
    assert h13.effective_cpc.statistic_status == "insufficient_samples"
    assert res.undefined_statistic_count == 3

    # Verify early-coverage hours (< 7 days after warmup_start) report insufficient_samples
    early = detect_anomalies_from_hourly_data(
        campaign_id=cid,
        snapshot_id=snap.snapshot_id,
        start_ts=datetime(2026, 5, 5, 10, 0, tzinfo=UTC),
        end_ts=datetime(2026, 5, 5, 11, 0, tzinfo=UTC),
        coverage_start_ts=snap.warmup_start_ts,
        hourly_rows=[],
        reasons_by_hour={},
    )
    assert early.hour_diagnostics[0].spend.valid_sample_count == 3
    assert early.hour_diagnostics[0].spend.statistic_status == "insufficient_samples"
