from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import numpy as np
import pytest
from tests.unit.test_phase6_replay import (
    InMemoryReplayClickHouseRepo,
    InMemoryReplayPostgresRepo,
)

from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.estimator import derive_hourly_rng
from adquant.bidding.features import FrozenFeatureBatch, ReplayFeatureStepper
from adquant.bidding.guardrails import apply_guardrails
from adquant.bidding.models import DryRunRequest, FailureReason, PolicyConfig, ReasonCode
from adquant.bidding.policy import evaluate_policy
from adquant.config import Settings
from adquant.db.models import (
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    OperationalSnapshotArrays,
    PolicyRecord,
    SnapshotRecord,
)
from adquant.db.models import (
    PolicyConfig as DbPolicyConfig,
)


def _make_raw_batch(
    *,
    clicks: list[int],
    orders: list[int],
    previous_bid_cents: list[float],
    reference_bid_cents: list[float],
    campaign_statuses: list[str] | None = None,
) -> FrozenFeatureBatch:
    n = len(clicks)
    snap_id = uuid4()
    hour = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    cids = tuple(UUID(f"00000000-0000-0000-0000-{i + 1:012d}") for i in range(n))
    terms = tuple(f"term_{i}" for i in range(n))
    skus = tuple("SKU-1" for _ in range(n))
    clusters = tuple("core" for _ in range(n))
    statuses = tuple(campaign_statuses or ["active"] * n)

    return FrozenFeatureBatch(
        snapshot_id=snap_id,
        decision_hour=hour,
        campaign_ids=cids,
        sku_ids=skus,
        cluster_ids=clusters,
        search_terms=terms,
        clicks=np.array(clicks, dtype=np.int64),
        orders=np.array(orders, dtype=np.int64),
        cluster_clicks=np.full(n, 100, dtype=np.int64),
        cluster_orders=np.full(n, 10, dtype=np.int64),
        sku_clicks=np.full(n, 100, dtype=np.int64),
        sku_orders=np.full(n, 10, dtype=np.int64),
        dataset_clicks=np.full(n, 100, dtype=np.int64),
        dataset_orders=np.full(n, 10, dtype=np.int64),
        attributed_revenue_cents=np.full(n, 2000.0, dtype=np.float64),
        price_cents=np.full(n, 2500.0, dtype=np.float64),
        cogs_cents=np.full(n, 1000.0, dtype=np.float64),
        fulfillment_fee_cents=np.full(n, 500.0, dtype=np.float64),
        margin_fraction=np.full(n, 0.4, dtype=np.float64),
        inventory_units=np.full(n, 200.0, dtype=np.float64),
        avg_daily_sales=np.full(n, 10.0, dtype=np.float64),
        daily_budget_cents=np.full(n, 10_000.0, dtype=np.float64),
        spend_today_cents=np.zeros(n, dtype=np.float64),
        campaign_statuses=statuses,
        previous_bid_cents=np.array(previous_bid_cents, dtype=np.float64),
        reference_bid_cents=np.array(reference_bid_cents, dtype=np.float64),
    )


def test_policy_isolates_invalid_rows_and_validates_reference_bid() -> None:
    # 2-row batch with reference_bid_cents=0 and valid row -> valid row still receives bid
    batch_zero_ref = _make_raw_batch(
        clicks=[4, 4],
        orders=[1, 1],
        previous_bid_cents=[80.0, 80.0],
        reference_bid_cents=[0.0, 80.0],
    )
    res_zero_ref = evaluate_policy(batch_zero_ref, PolicyConfig())
    assert list(res_zero_ref.is_actionable) == [False, True]
    assert res_zero_ref.records[0].failure_code == FailureReason.INVALID_FINANCIAL_INPUT.value
    assert res_zero_ref.final_bids_cents[0] == 0
    assert res_zero_ref.final_bids_cents[1] == 80

    # 2-row batch with orders > clicks and valid row -> valid row still receives bid
    batch_bad_orders = _make_raw_batch(
        clicks=[2, 4],
        orders=[5, 1],
        previous_bid_cents=[80.0, 80.0],
        reference_bid_cents=[80.0, 80.0],
    )
    res_bad_orders = evaluate_policy(batch_bad_orders, PolicyConfig())
    assert list(res_bad_orders.is_actionable) == [False, True]
    assert res_bad_orders.records[0].failure_code == FailureReason.INVALID_FINANCIAL_INPUT.value
    assert res_bad_orders.final_bids_cents[0] == 0
    assert res_bad_orders.final_bids_cents[1] == 80

    # Non-finite reference_bid_cents is flagged as NONFINITE_NUMERIC without aborting valid rows
    batch_nan_ref = _make_raw_batch(
        clicks=[4, 4],
        orders=[1, 1],
        previous_bid_cents=[80.0, 80.0],
        reference_bid_cents=[math.nan, 80.0],
    )
    res_nan_ref = evaluate_policy(batch_nan_ref, PolicyConfig())
    assert list(res_nan_ref.is_actionable) == [False, True]
    assert res_nan_ref.records[0].failure_code == FailureReason.NONFINITE_NUMERIC.value
    assert res_nan_ref.final_bids_cents[1] == 80

    # Thompson sampling RNG draws on actionable row are unperturbed by non-actionable rows
    ts_cfg = PolicyConfig(pricing_mode="thompson_sampling")
    snap_id = UUID("11111111-1111-1111-1111-111111111111")
    hour = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    only_valid = _make_raw_batch(
        clicks=[4],
        orders=[1],
        previous_bid_cents=[80.0],
        reference_bid_cents=[80.0],
    )
    with_invalid_prefix = _make_raw_batch(
        clicks=[2, 4, 4],
        orders=[5, 1, 1],
        previous_bid_cents=[80.0, 80.0, 80.0],
        reference_bid_cents=[80.0, 0.0, 80.0],
    )
    res_clean = evaluate_policy(only_valid, ts_cfg, derive_hourly_rng(42, snap_id, hour))
    res_mixed = evaluate_policy(with_invalid_prefix, ts_cfg, derive_hourly_rng(42, snap_id, hour))
    assert res_mixed.records[2].selected_cvr == res_clean.records[0].selected_cvr
    assert res_mixed.final_bids_cents[2] == res_clean.final_bids_cents[0]


def test_replay_stepper_revenue_int64_has_no_float64_drift_over_90_days() -> None:
    warmup_start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    eval_start = warmup_start + timedelta(days=30)
    eval_end = eval_start + timedelta(days=90)
    snap = SnapshotRecord(
        snapshot_id=uuid4(),
        profile="full",
        root_seed=42,
        warmup_start_ts=warmup_start,
        eval_start_ts=eval_start,
        eval_end_ts=eval_end,
        attribution_cutoff_ts=eval_end,
        entity_count=1,
        telemetry_row_count=0,
        status="sealed",
    )
    cid = UUID("00000000-0000-0000-0000-000000000001")
    eu = EntityUniverseArrays(
        campaign_ids=[cid],
        search_terms=["term-drift"],
        sku_ids=["SKU-DRIFT"],
        cluster_ids=["core"],
        is_thin_data=np.array([0], dtype=np.uint8),
        initial_bid_cents=np.array([75.0], dtype=np.float64),
    )

    total_hours = 120 * 24
    tel_hours: list[datetime] = []
    tel_revs: list[int] = []
    for h_idx in range(total_hours):
        tel_hours.append(warmup_start + timedelta(hours=h_idx))
        # Alternate huge integer spikes (10^13 cents) and 1-cent rows to trigger float64 drift
        tel_revs.append(10_000_000_000_000 if h_idx % 2 == 0 else 1)

    tel = HourlyTelemetryArrays(
        hour_ts=tel_hours,
        campaign_ids=[cid] * total_hours,
        search_terms=["term-drift"] * total_hours,
        sku_ids=["SKU-DRIFT"] * total_hours,
        cluster_ids=["core"] * total_hours,
        impressions=np.full(total_hours, 10, dtype=np.uint32),
        clicks=np.full(total_hours, 2, dtype=np.uint32),
        orders=np.full(total_hours, 1, dtype=np.uint32),
        spend_cents=np.full(total_hours, 100, dtype=np.uint64),
        revenue_cents=np.array(tel_revs, dtype=np.uint64),
    )

    eval_hours = 90 * 24
    op = OperationalSnapshotArrays(
        sku_ids=["SKU-DRIFT"] * eval_hours,
        campaign_ids=[cid] * eval_hours,
        effective_hour_ts=[eval_start + timedelta(hours=h) for h in range(eval_hours)],
        price_cents=np.full(eval_hours, 4999, dtype=np.int64),
        cogs_cents=np.full(eval_hours, 1500, dtype=np.int64),
        fulfillment_fee_cents=np.full(eval_hours, 500, dtype=np.int64),
        margin_fraction=np.full(eval_hours, 0.5999, dtype=np.float64),
        inventory_units=np.full(eval_hours, 500, dtype=np.uint64),
        avg_daily_sales=np.full(eval_hours, 10.0, dtype=np.float64),
        daily_budget_cents=np.full(eval_hours, 50_000, dtype=np.uint64),
        campaign_statuses=["active"] * eval_hours,
    )

    stepper = ReplayFeatureStepper(
        snapshot=snap,
        start_ts=eval_start,
        end_ts=eval_end,
        universe=eu,
        telemetry=tel,
        operational=op,
    )
    assert stepper._ent_rev.dtype == np.int64

    for step_idx in range(eval_hours):
        state = stepper.step_hour(step_idx)
        assert np.all(state.attributed_revenue_cents >= 0.0)

    # Exactly 360 huge spikes + 360 1-cent rows remain in the final 30-day (720h) window
    expected_final_rev = 360 * 10_000_000_000_000 + 360 * 1
    assert int(stepper._ent_rev[0]) == expected_final_rev


@pytest.mark.asyncio
async def test_compare_existing_dry_runs_uses_candidate_policy_thresholds() -> None:
    warmup_start = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    eval_start = datetime(2026, 5, 31, 0, 0, tzinfo=UTC)
    eval_end = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    snap = SnapshotRecord(
        snapshot_id=uuid4(),
        profile="tiny",
        root_seed=42,
        warmup_start_ts=warmup_start,
        eval_start_ts=eval_start,
        eval_end_ts=eval_end,
        attribution_cutoff_ts=eval_end,
        entity_count=1,
        telemetry_row_count=1,
        status="sealed",
    )
    cid = UUID("00000000-0000-0000-0000-000000000010")
    eu = EntityUniverseArrays(
        campaign_ids=[cid],
        search_terms=["coffee dripper"],
        sku_ids=["SKU-10"],
        cluster_ids=["core"],
        is_thin_data=np.array([0], dtype=np.uint8),
        initial_bid_cents=np.array([100.0], dtype=np.float64),
    )
    tel = HourlyTelemetryArrays(
        hour_ts=[eval_start - timedelta(hours=12)],
        campaign_ids=[cid],
        search_terms=["coffee dripper"],
        sku_ids=["SKU-10"],
        cluster_ids=["core"],
        impressions=np.array([100], dtype=np.uint32),
        clicks=np.array([20], dtype=np.uint32),
        orders=np.array([2], dtype=np.uint32),
        spend_cents=np.array([1000], dtype=np.uint64),
        revenue_cents=np.array([8000], dtype=np.uint64),
    )
    # 4.0 days of inventory cover (40 / 10): NOT emergency under default 3d,
    # but IS emergency under candidate policy inventory_emergency_days=5!
    op_hours = [eval_start + timedelta(hours=h) for h in range(24)]
    op = OperationalSnapshotArrays(
        sku_ids=["SKU-10"] * 24,
        campaign_ids=[cid] * 24,
        effective_hour_ts=op_hours,
        price_cents=np.full(24, 4000, dtype=np.int64),
        cogs_cents=np.full(24, 1500, dtype=np.int64),
        fulfillment_fee_cents=np.full(24, 500, dtype=np.int64),
        margin_fraction=np.full(24, 0.5, dtype=np.float64),
        inventory_units=np.full(24, 40, dtype=np.uint64),
        avg_daily_sales=np.full(24, 10.0, dtype=np.float64),
        daily_budget_cents=np.full(24, 50_000, dtype=np.uint64),
        campaign_statuses=["active"] * 24,
    )

    pg = InMemoryReplayPostgresRepo(snap)
    cand_cfg = DbPolicyConfig(
        prior_strength=40,
        target_profit_factor=0.7,
        inventory_emergency_days=5,
        inventory_soft_days=20,
    )
    pg.policies["v_custom_emerg"] = PolicyRecord(
        policy_id=UUID("00000000-0000-0000-0000-000000000099"),
        version="v_custom_emerg",
        name="Custom 5d Emergency",
        config=cand_cfg,
        config_digest=cand_cfg.digest(),
        is_active=True,
    )
    ch = InMemoryReplayClickHouseRepo(eu, tel, op)

    run_rep = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v_custom_emerg",
            start_ts=eval_start,
            end_ts=eval_end,
            snapshot_id=snap.snapshot_id,
        ),
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    cmp_rep = await compare_existing_dry_runs(
        run_rep.baseline_run_id,
        run_rep.candidate_run_id,
        settings=Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )

    assert run_rep.observational_guardrail_impact is not None
    assert cmp_rep.observational_guardrail_impact is not None
    assert cmp_rep.observational_guardrail_impact.emergency_days_threshold == 5.0
    assert cmp_rep.observational_guardrail_impact.soft_days_threshold == 20.0
    assert cmp_rep.observational_guardrail_impact.emergency_inventory_entity_hours == 24
    assert (
        cmp_rep.observational_guardrail_impact.emergency_inventory_entity_hours
        == run_rep.observational_guardrail_impact.emergency_inventory_entity_hours
    )


def test_budget_breaker_midnight_grace_at_utc_hour_zero() -> None:
    cfg = PolicyConfig()

    # At utc_hour == 0, expected_fraction == 0.0 -> midnight grace prevents false-positive trigger
    res_midnight = apply_guardrails(
        raw_bid_cents=[100.0],
        previous_bid_cents=[100.0],
        inventory_units=[200.0],
        avg_daily_sales=[10.0],
        spend_today_cents=[5_000.0],
        daily_budget_cents=[10_000.0],
        utc_hour=0,
        config=cfg,
    )
    assert res_midnight.expected_pacing_fraction == 0.0
    assert res_midnight.final_bid_cents[0] == 100
    assert res_midnight.primary_reasons[0] == ReasonCode.OPTIMAL_REPRICE.value
    assert not bool(res_midnight.stage_traces[1].affected_mask[0])

    # At utc_hour == 1, expected_fraction == 1/24 and 0.50 > 1.25/24 -> breaker triggers
    res_hour1 = apply_guardrails(
        raw_bid_cents=[100.0],
        previous_bid_cents=[100.0],
        inventory_units=[200.0],
        avg_daily_sales=[10.0],
        spend_today_cents=[5_000.0],
        daily_budget_cents=[10_000.0],
        utc_hour=1,
        config=cfg,
    )
    assert res_hour1.final_bid_cents[0] == 85
    assert res_hour1.primary_reasons[0] == ReasonCode.BUDGET_CIRCUIT_BREAKER.value
    assert bool(res_hour1.stage_traces[1].affected_mask[0])
