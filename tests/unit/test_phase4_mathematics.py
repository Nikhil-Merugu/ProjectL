from __future__ import annotations

import math
from datetime import UTC, datetime
from uuid import UUID, uuid4

import numpy as np
import pytest
from pydantic import ValidationError

from adquant.bidding.estimator import derive_hourly_rng, estimate_cvr
from adquant.bidding.features import FrozenFeatureBatch
from adquant.bidding.guardrails import apply_guardrails, round_half_up_cents
from adquant.bidding.models import FailureReason, PolicyConfig, ReasonCode
from adquant.bidding.policy import evaluate_policy
from adquant.errors import AdquantError, ErrorCode


def test_policy_config_validation() -> None:
    cfg = PolicyConfig()
    assert cfg.policy_version == "v1"
    assert cfg.prior_strength == 20.0
    assert cfg.target_profit_factor == 0.80

    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"min_bid_cents": 600, "max_bid_cents": 500})
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"prior_strength": 0.0})
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"inventory_emergency_days": 14.0, "inventory_soft_days": 14.0})
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"target_profit_factor": math.nan})
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"unknown_key": 1})


def test_bayesian_estimator_fixture_fallback_clamping_and_thompson_repeatability() -> None:
    # Independent fixture: cluster_cvr=0.10, M=20, orders=1, clicks=4 -> posterior_mean=0.125
    res = estimate_cvr(
        clicks=[4],
        orders=[1],
        cluster_clicks=[100],
        cluster_orders=[10],
        prior_strength=20.0,
        pricing_mode="posterior_mean",
    )
    assert res.prior_fallback_sources == ("cluster",)
    assert res.alpha0[0] == pytest.approx(2.0)
    assert res.beta0[0] == pytest.approx(18.0)
    assert res.alpha[0] == pytest.approx(3.0)
    assert res.beta[0] == pytest.approx(21.0)
    assert res.posterior_mean[0] == pytest.approx(0.125)
    assert res.selected_cvr[0] == pytest.approx(0.125)

    # Fallback hierarchy & extreme CVR clamping
    fb = estimate_cvr(
        clicks=[0, 0, 0, 0, 0],
        orders=[0, 0, 0, 0, 0],
        cluster_clicks=[10, 0, 0, 0, 10],
        cluster_orders=[0, 0, 0, 0, 10],
        sku_clicks=[0, 50, 0, 0, 0],
        sku_orders=[0, 10, 0, 0, 0],
        dataset_clicks=[0, 0, 100, 0, 0],
        dataset_orders=[0, 0, 8, 0, 0],
        prior_strength=20.0,
    )
    assert fb.prior_fallback_sources == (
        "cluster",
        "sku",
        "dataset",
        "fixed_fallback",
        "cluster",
    )
    assert fb.prior_cvr[0] == pytest.approx(0.000001)
    assert fb.prior_cvr[1] == pytest.approx(0.20)
    assert fb.prior_cvr[2] == pytest.approx(0.08)
    assert fb.prior_cvr[3] == pytest.approx(0.05)
    assert fb.prior_cvr[4] == pytest.approx(0.999999)

    # Seeded PCG64 Thompson Sampling repeatability
    snap_id = UUID("11111111-1111-1111-1111-111111111111")
    hour = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    rng_a = derive_hourly_rng(42, snap_id, hour)
    rng_b = derive_hourly_rng(42, snap_id, hour)
    rng_other = derive_hourly_rng(43, snap_id, hour)

    ts_a = estimate_cvr(
        clicks=[10, 20],
        orders=[2, 5],
        cluster_clicks=[100, 100],
        cluster_orders=[10, 20],
        pricing_mode="thompson_sampling",
        rng=rng_a,
    )
    ts_b = estimate_cvr(
        clicks=[10, 20],
        orders=[2, 5],
        cluster_clicks=[100, 100],
        cluster_orders=[10, 20],
        pricing_mode="thompson_sampling",
        rng=rng_b,
    )
    ts_other = estimate_cvr(
        clicks=[10, 20],
        orders=[2, 5],
        cluster_clicks=[100, 100],
        cluster_orders=[10, 20],
        pricing_mode="thompson_sampling",
        rng=rng_other,
    )
    assert np.array_equal(ts_a.selected_cvr, ts_b.selected_cvr)
    assert not np.array_equal(ts_a.selected_cvr, ts_other.selected_cvr)


def test_estimator_rejects_invalid_counts_and_nonfinite() -> None:
    with pytest.raises(AdquantError) as exc:
        estimate_cvr(clicks=[4], orders=[5], cluster_clicks=[10], cluster_orders=[1])
    assert exc.value.code == ErrorCode.INVALID_INPUT

    with pytest.raises(AdquantError):
        estimate_cvr(clicks=[-1], orders=[0], cluster_clicks=[10], cluster_orders=[1])

    with pytest.raises(AdquantError):
        estimate_cvr(clicks=[math.nan], orders=[0], cluster_clicks=[10], cluster_orders=[1])

    with pytest.raises(AdquantError):
        estimate_cvr(
            clicks=[4],
            orders=[1],
            cluster_clicks=[10],
            cluster_orders=[1],
            prior_strength=0.0,
        )


def test_guardrail_boundaries_and_safety_precedence() -> None:
    cfg = PolicyConfig()

    # 1. cover == 14 (no change), cover == 3 (throttle only: 100 * 3/14 -> 21.4285 -> 21,
    #    clamped by lower delta 80 -> 80! Wait: with prev_bid=25, lower delta=20, 21.428 stays 21!)
    # 2. Critical emergency fixture: cover < 3 (2.0), prev_bid=100, min_bid=10 -> 10 (NOT 80)
    res = apply_guardrails(
        raw_bid_cents=[100.0, 100.0, 100.0],
        previous_bid_cents=[100.0, 25.0, 100.0],
        inventory_units=[140.0, 30.0, 20.0],
        avg_daily_sales=[10.0, 10.0, 10.0],
        spend_today_cents=[0.0, 0.0, 0.0],
        daily_budget_cents=[10_000.0, 10_000.0, 10_000.0],
        utc_hour=12,
        config=cfg,
    )
    assert list(res.final_bid_cents) == [100, 21, 10]
    assert res.primary_reasons == (
        ReasonCode.OPTIMAL_REPRICE.value,
        ReasonCode.INVENTORY_THROTTLE.value,
        ReasonCode.INVENTORY_THROTTLE.value,
    )
    assert res.bypassed_constraints_per_entity[2] == ("LOWER_DELTA_LIMIT",)

    # Budget circuit breaker boundary at UTC hour 12:
    # expected_fraction = 0.5, threshold = 1.25 * 0.5 = 0.625 of 10_000 = 6250 cents.
    # Exact 6250 -> no trigger; 6251 -> triggers min(bid, prev_bid) * 0.85
    # With raw=60, prev=100 -> min(60, 100) * 0.85 = 51 (<80 lower delta!)
    bud = apply_guardrails(
        raw_bid_cents=[100.0, 60.0],
        previous_bid_cents=[100.0, 100.0],
        inventory_units=[200.0, 200.0],
        avg_daily_sales=[10.0, 10.0],
        spend_today_cents=[6250.0, 6251.0],
        daily_budget_cents=[10_000.0, 10_000.0],
        utc_hour=12,
        config=cfg,
    )
    assert bud.final_bid_cents[0] == 100
    assert bud.primary_reasons[0] == ReasonCode.OPTIMAL_REPRICE.value
    assert bud.final_bid_cents[1] == 51
    assert bud.primary_reasons[1] == ReasonCode.BUDGET_CIRCUIT_BREAKER.value
    assert bud.bypassed_constraints_per_entity[1] == ("LOWER_DELTA_LIMIT",)

    # ±20% delta clamp and [10, 500] absolute floor/ceiling clamps
    bounds = apply_guardrails(
        raw_bid_cents=[200.0, 50.0, 800.0, 5.0],
        previous_bid_cents=[100.0, 100.0, 480.0, 10.0],
        inventory_units=[200.0, 200.0, 200.0, 200.0],
        avg_daily_sales=[10.0, 10.0, 10.0, 10.0],
        spend_today_cents=[0.0, 0.0, 0.0, 0.0],
        daily_budget_cents=[10_000.0, 10_000.0, 10_000.0, 10_000.0],
        utc_hour=12,
        config=cfg,
    )
    assert list(bounds.final_bid_cents) == [120, 80, 500, 10]
    assert bounds.primary_reasons == (
        ReasonCode.DELTA_CAP_UP.value,
        ReasonCode.DELTA_CAP_DOWN.value,
        ReasonCode.CEILING_CLAMP.value,
        ReasonCode.FLOOR_CLAMP.value,
    )


def test_half_up_rounding_and_purity() -> None:
    arr = np.array([10.5, 11.5, 10.49, 10.499999999999998], dtype=np.float64)
    rounded = round_half_up_cents(arr)
    assert list(rounded) == [11, 12, 10, 10]

    # Verify caller arrays are never mutated
    raw = np.array([150.0], dtype=np.float64)
    prev = np.array([100.0], dtype=np.float64)
    raw_copy = raw.copy()
    prev_copy = prev.copy()
    _ = apply_guardrails(
        raw_bid_cents=raw,
        previous_bid_cents=prev,
        inventory_units=np.array([200.0]),
        avg_daily_sales=np.array([10.0]),
        spend_today_cents=np.array([0.0]),
        daily_budget_cents=np.array([10_000.0]),
        utc_hour=12,
        config=PolicyConfig(),
    )
    assert np.array_equal(raw, raw_copy)
    assert np.array_equal(prev, prev_copy)


def test_pure_policy_composition_eligibility_and_audit_trace() -> None:
    snap_id = uuid4()
    hour = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    c1 = UUID("00000000-0000-0000-0000-000000000001")
    c2 = UUID("00000000-0000-0000-0000-000000000002")

    # Mix valid trailing_observations, valid sku_price_fallback, margin <= 0,
    # daily_budget == 0, paused status, and NaN price in one batch
    batch = FrozenFeatureBatch.create(
        snapshot_id=snap_id,
        decision_hour=hour,
        campaign_ids=[c1, c1, c1, c2, c2, c2],
        sku_ids=["S1", "S1", "S1", "S2", "S2", "S2"],
        cluster_ids=["core"] * 6,
        search_terms=[
            "a_valid",
            "b_fallback",
            "c_bad_margin",
            "d_zero_budget",
            "e_paused",
            "f_nan",
        ],
        clicks=[4, 0, 4, 4, 4, 4],
        orders=[1, 0, 1, 1, 1, 1],
        cluster_clicks=[100] * 6,
        cluster_orders=[10] * 6,
        sku_clicks=[100] * 6,
        sku_orders=[10] * 6,
        dataset_clicks=[100] * 6,
        dataset_orders=[10] * 6,
        attributed_revenue_cents=[2000.0, 0.0, 2000.0, 2000.0, 2000.0, 2000.0],
        price_cents=[2500.0, 2500.0, 2500.0, 2500.0, 2500.0, math.nan],
        cogs_cents=[1000.0] * 6,
        fulfillment_fee_cents=[500.0] * 6,
        margin_fraction=[0.4, 0.4, 0.0, 0.4, 0.4, 0.4],
        inventory_units=[200.0] * 6,
        avg_daily_sales=[10.0] * 6,
        daily_budget_cents=[10_000.0, 10_000.0, 10_000.0, 0.0, 10_000.0, 10_000.0],
        spend_today_cents=[0.0] * 6,
        campaign_statuses=["active", "active", "active", "active", "paused", "active"],
        previous_bid_cents=[80.0] * 6,
    )
    assert batch.price_cents.flags.writeable is False

    res = evaluate_policy(batch, PolicyConfig())
    assert list(res.is_actionable) == [True, True, False, False, False, False]

    # Row 0: cvr=0.125, aov=2000, margin=0.4, factor=0.8 -> raw_bid=80.0 -> final=80
    r0 = res.records[0]
    assert r0.aov_source == "trailing_observations"
    assert r0.raw_bid_cents == pytest.approx(80.0)
    assert r0.expected_contribution_per_click_cents == pytest.approx(100.0)
    assert r0.final_bid_cents == 80
    assert r0.primary_reason == ReasonCode.OPTIMAL_REPRICE.value

    # Row 1: orders=0 -> cvr=0.10, aov=2500 (sku_price_fallback), raw=80.0 -> final=80
    r1 = res.records[1]
    assert r1.aov_source == "sku_price_fallback"
    assert r1.aov_cents == pytest.approx(2500.0)
    assert r1.final_bid_cents == 80

    # Ineligible rows have explicit failure codes and convert cleanly to DB rows
    assert res.records[2].failure_code == FailureReason.INVALID_FINANCIAL_INPUT.value
    assert res.records[3].failure_code == FailureReason.ZERO_BUDGET.value
    assert res.records[4].failure_code == FailureReason.CAMPAIGN_INACTIVE.value
    assert res.records[5].failure_code == FailureReason.NONFINITE_NUMERIC.value
    assert res.records[5].to_db_row(run_id=uuid4(), is_dry_run=True).is_actionable is False

    # FrozenFeatureBatch rejects orders > clicks and unsorted entities
    with pytest.raises(AdquantError):
        FrozenFeatureBatch.create(
            snapshot_id=snap_id,
            decision_hour=hour,
            campaign_ids=[c1],
            sku_ids=["S1"],
            cluster_ids=["core"],
            search_terms=["bad"],
            clicks=[2],
            orders=[3],
            cluster_clicks=[10],
            cluster_orders=[1],
            sku_clicks=[10],
            sku_orders=[1],
            dataset_clicks=[10],
            dataset_orders=[1],
            attributed_revenue_cents=[0.0],
            price_cents=[2000.0],
            cogs_cents=[800.0],
            fulfillment_fee_cents=[200.0],
            margin_fraction=[0.5],
            inventory_units=[100.0],
            avg_daily_sales=[5.0],
            daily_budget_cents=[5000.0],
            spend_today_cents=[0.0],
            campaign_statuses=["active"],
            previous_bid_cents=[50.0],
        )


def test_budget_pacing_does_not_compound_across_consecutive_hours() -> None:
    """30% early spend with zero additional spend must hold steady at 85c, not compound to 44c."""
    cfg = PolicyConfig()
    prev_bid = np.array([100.0], dtype=np.float64)
    ref_bid = np.array([100.0], dtype=np.float64)
    bids_by_hour: list[int] = []

    for utc_hour in range(1, 7):
        res = apply_guardrails(
            raw_bid_cents=[100.0],
            previous_bid_cents=prev_bid,
            reference_bid_cents=ref_bid,
            inventory_units=[200.0],
            avg_daily_sales=[10.0],
            spend_today_cents=[3_000.0],  # 30% of 10_000 budget, flat across hours
            daily_budget_cents=[10_000.0],
            utc_hour=utc_hour,
            config=cfg,
        )
        bids_by_hour.append(int(res.final_bid_cents[0]))
        prev_bid = res.final_bid_cents.astype(np.float64)
        budget_active = res.stage_traces[1].affected_mask
        ref_bid = np.where(~budget_active, prev_bid, ref_bid)

    # Hours 1..5: 0.30 > 1.25 * (h / 24) -> breaker active, steady 85c (never compounding)
    assert bids_by_hour[:5] == [85, 85, 85, 85, 85]
    # Hour 6: 0.30 <= 1.25 * (6 / 24) = 0.3125 -> breaker clears, recovers to 100c
    assert bids_by_hour[5] == 100


def test_feature_builder_uses_leave_one_out_prior_counts() -> None:
    """Term's own clicks/orders must be subtracted from cluster, SKU, and dataset priors."""
    from datetime import timedelta

    from adquant.bidding.features import build_feature_batch_from_arrays
    from adquant.db.models import (
        EntityUniverseArrays,
        HourlyTelemetryArrays,
        OperationalSnapshotArrays,
        SnapshotRecord,
    )

    snap_id = uuid4()
    start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    hour = start + timedelta(days=30)
    c1 = UUID("00000000-0000-0000-0000-000000000001")
    c2 = UUID("00000000-0000-0000-0000-000000000002")

    snapshot = SnapshotRecord(
        snapshot_id=snap_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=start,
        eval_start_ts=hour,
        eval_end_ts=hour + timedelta(hours=1),
        attribution_cutoff_ts=hour + timedelta(hours=1),
        status="sealed",
    )
    # Term A is alone in cluster "solo" (SKU1); Term B & C share cluster "shared" (SKU1).
    universe = EntityUniverseArrays(
        campaign_ids=[c1, c2, c2],
        sku_ids=["SKU1", "SKU1", "SKU1"],
        cluster_ids=["solo", "shared", "shared"],
        search_terms=["term_a", "term_b", "term_c"],
        initial_bid_cents=[100, 100, 100],
        is_thin_data=[False, False, False],
    )
    t_hour = hour - timedelta(hours=1)
    telemetry = HourlyTelemetryArrays(
        hour_ts=[t_hour, t_hour, t_hour],
        campaign_ids=[c1, c2, c2],
        sku_ids=["SKU1", "SKU1", "SKU1"],
        cluster_ids=["solo", "shared", "shared"],
        search_terms=["term_a", "term_b", "term_c"],
        impressions=[100, 100, 100],
        clicks=[10, 20, 30],
        orders=[2, 4, 6],
        spend_cents=[500, 500, 500],
        revenue_cents=[4000, 8000, 12000],
    )
    operational = OperationalSnapshotArrays(
        effective_hour_ts=[hour, hour],
        sku_ids=["SKU1", "SKU1"],
        campaign_ids=[c1, c2],
        price_cents=[2000, 2000],
        cogs_cents=[800, 800],
        fulfillment_fee_cents=[200, 200],
        margin_fraction=[0.5, 0.5],
        inventory_units=[200, 200],
        avg_daily_sales=[10.0, 10.0],
        daily_budget_cents=[10_000, 10_000],
        campaign_statuses=["active", "active"],
    )

    batch = build_feature_batch_from_arrays(
        snapshot=snapshot,
        decision_hour=hour,
        universe=universe,
        telemetry=telemetry,
        operational=operational,
    )
    # Sorted by (campaign_id, search_term): term_a (idx 0), term_b (idx 1), term_c (idx 2)
    # term_a: alone in "solo" -> peer cluster_clicks=0, peer sku_clicks=50, peer ds_clicks=50
    assert int(batch.clicks[0]) == 10
    assert int(batch.orders[0]) == 2
    assert int(batch.cluster_clicks[0]) == 0
    assert int(batch.cluster_orders[0]) == 0
    assert int(batch.sku_clicks[0]) == 50
    assert int(batch.sku_orders[0]) == 10
    assert int(batch.dataset_clicks[0]) == 50
    assert int(batch.dataset_orders[0]) == 10

    # term_b: shares "shared" with term_c -> peer cluster_clicks=30, peer cluster_orders=6
    assert int(batch.clicks[1]) == 20
    assert int(batch.cluster_clicks[1]) == 30
    assert int(batch.cluster_orders[1]) == 6
    assert int(batch.sku_clicks[1]) == 40
    assert int(batch.sku_orders[1]) == 8

    # Verify estimate_cvr falls back to SKU for term_a (since peer cluster is empty)
    est = estimate_cvr(
        clicks=batch.clicks,
        orders=batch.orders,
        cluster_clicks=batch.cluster_clicks,
        cluster_orders=batch.cluster_orders,
        sku_clicks=batch.sku_clicks,
        sku_orders=batch.sku_orders,
        dataset_clicks=batch.dataset_clicks,
        dataset_orders=batch.dataset_orders,
    )
    assert est.prior_fallback_sources == ("sku", "cluster", "cluster")

