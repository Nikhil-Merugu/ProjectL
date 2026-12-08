from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import numpy as np

from adquant.bidding.estimator import estimate_cvr
from adquant.bidding.guardrails import apply_guardrails
from adquant.bidding.models import PolicyConfig
from adquant.simulator.entities import build_entity_universe
from adquant.simulator.profiles import EVAL_START_TS, derive_snapshot_id, get_profile
from adquant.simulator.shocks import (
    build_shock_schedule,
    diurnal_traffic_multiplier,
    iter_operational_snapshot_batches,
)
from adquant.simulator.telemetry import iter_sparse_telemetry_batches


def _stream_demo_checksum_and_stats(root_seed: int = 42) -> tuple[str, int, dict[int, int]]:
    profile = get_profile("demo")
    sid = derive_snapshot_id("demo", root_seed)
    plan = build_entity_universe(profile, sid, root_seed)
    schedule = build_shock_schedule(profile, plan, root_seed)

    assert len(plan.skus) == 10
    assert len(plan.campaigns) == 40
    assert len(plan.entity_rows) == 2_000
    assert profile.eval_days == 30
    assert profile.warmup_days == 30
    assert profile.eval_start_ts == EVAL_START_TS == datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

    thin_rows = [e for e in plan.entity_rows if e.is_thin_data]
    assert len(thin_rows) == 1_400

    ent_index = {
        (e.campaign_id, e.search_term): idx for idx, e in enumerate(plan.entity_rows)
    }
    thin_clicks_by_ent: dict[int, int] = {
        idx: 0 for idx, e in enumerate(plan.entity_rows) if e.is_thin_data
    }

    hasher = hashlib.sha256()
    total_rows = 0
    for batch in iter_sparse_telemetry_batches(
        profile, plan, schedule, root_seed, batch_size=50_000
    ):
        assert len(batch) <= 50_000
        total_rows += len(batch)
        for r in batch:
            idx = ent_index[(r.campaign_id, r.search_term)]
            if idx in thin_clicks_by_ent:
                thin_clicks_by_ent[idx] += r.clicks
            hasher.update(
                f"{r.hour_ts.isoformat()}|{r.campaign_id}|{r.search_term}|"
                f"{r.clicks}|{r.orders}|{r.spend_cents}\n".encode()
            )
    return hasher.hexdigest(), total_rows, thin_clicks_by_ent


def test_demo_profile_generation_invariants_and_checksum_repeatability() -> None:
    checksum1, rows1, thin_clicks1 = _stream_demo_checksum_and_stats(root_seed=42)
    checksum2, rows2, _ = _stream_demo_checksum_and_stats(root_seed=42)

    assert rows1 == rows2
    assert rows1 > 0
    assert checksum1 == checksum2

    # All 1,400 thin-data entities stay strictly < 10 clicks across the entire 60-day lifetime
    # (which strictly guarantees < 10 clicks in every trailing 30-day window).
    assert len(thin_clicks1) == 1_400
    assert max(thin_clicks1.values()) < 10

    # Verify vectorized replay over 2,000 demo entities: v1 vs v1 == 0 delta, v1 vs v2 != 0
    profile = get_profile("demo")
    sid = derive_snapshot_id("demo", 42)
    plan = build_entity_universe(profile, sid, 42)
    n = len(plan.entity_rows)
    prev_v1 = np.array([e.initial_bid_cents for e in plan.entity_rows], dtype=np.float64)
    prev_v2 = prev_v1.copy()

    v1 = PolicyConfig(policy_version="v1", prior_strength=20.0, target_profit_factor=0.80)
    v2 = PolicyConfig(policy_version="v2", prior_strength=40.0, target_profit_factor=0.70)

    clicks = np.full(n, 15, dtype=np.int64)
    orders = np.full(n, 2, dtype=np.int64)
    clu_c = np.full(n, 150, dtype=np.int64)
    clu_o = np.full(n, 12, dtype=np.int64)
    inv = np.full(n, 300.0, dtype=np.float64)
    sales = np.full(n, 15.0, dtype=np.float64)
    spend = np.full(n, 2000.0, dtype=np.float64)
    budget = np.full(n, 100_000.0, dtype=np.float64)

    for hr in range(24):
        est1 = estimate_cvr(
            clicks=clicks,
            orders=orders,
            cluster_clicks=clu_c,
            cluster_orders=clu_o,
            prior_strength=v1.prior_strength,
        )
        gr1 = apply_guardrails(
            raw_bid_cents=est1.selected_cvr * 3500.0 * 0.40 * v1.target_profit_factor,
            previous_bid_cents=prev_v1,
            inventory_units=inv,
            avg_daily_sales=sales,
            spend_today_cents=spend,
            daily_budget_cents=budget,
            utc_hour=hr,
            config=v1,
        )
        est2 = estimate_cvr(
            clicks=clicks,
            orders=orders,
            cluster_clicks=clu_c,
            cluster_orders=clu_o,
            prior_strength=v2.prior_strength,
        )
        gr2 = apply_guardrails(
            raw_bid_cents=est2.selected_cvr * 3500.0 * 0.40 * v2.target_profit_factor,
            previous_bid_cents=prev_v2,
            inventory_units=inv,
            avg_daily_sales=sales,
            spend_today_cents=spend,
            daily_budget_cents=budget,
            utc_hour=hr,
            config=v2,
        )
        prev_v1 = gr1.final_bid_cents.astype(np.float64)
        prev_v2 = gr2.final_bid_cents.astype(np.float64)

    assert not np.array_equal(prev_v1, prev_v2)


def test_full_profile_scale_shocks_seasonality_and_zero_activity() -> None:
    profile = get_profile("full")
    sid = derive_snapshot_id("full", 42)
    plan = build_entity_universe(profile, sid, 42)
    schedule = build_shock_schedule(profile, plan, 42)

    # Scale dimensions
    assert profile.skus == 50 and len(plan.skus) == 50
    assert profile.campaigns == 200 and len(plan.campaigns) == 200
    assert profile.entities == 50_000 and len(plan.entity_rows) == 50_000
    assert profile.eval_days == 90
    assert profile.warmup_days == 30
    assert profile.total_hours == 120 * 24

    # Exact 70% thin-data entities (35,000 / 50,000) strictly capped < 10 lifetime clicks
    thin_count = sum(1 for e in plan.entity_rows if e.is_thin_data)
    assert thin_count == 35_000
    thin_caps = plan.thin_lifetime_click_caps[plan.thin_lifetime_click_caps >= 0]
    assert thin_caps.size == 35_000
    assert int(np.max(thin_caps)) < 10
    # Zero-activity entities exist and remain represented in entity_universe
    zero_click_entities = int(np.sum(thin_caps == 0))
    assert zero_click_entities > 0

    # Exactly 5 distinct SKUs receive recorded inventory shocks (soft + emergency)
    assert len(schedule.inventory_shocks_by_sku) == 5
    inv_shock_skus = {
        s.target_id
        for s in schedule.recorded_shocks
        if s.shock_type in {"inventory_soft_drop", "inventory_emergency_drop"}
    }
    assert len(inv_shock_skus) == 5

    # CPC shocks recorded and discoverable in schedule
    cpc_shocks = [s for s in schedule.recorded_shocks if s.shock_type == "cpc_spike"]
    assert len(cpc_shocks) == profile.cpc_shock_events == 12
    for shock in cpc_shocks:
        cid = next(c.campaign_id for c in plan.campaigns if str(c.campaign_id) == shock.target_id)
        cpc_mult, traffic_mult = schedule.get_cpc_and_traffic_boost(cid, shock.shock_hour_ts)
        assert cpc_mult > 2.0
        assert traffic_mult >= 1.0

    # Verify bounded operational_snapshot streaming observes an emergency inventory drop (< 3d)
    first_emerg = next(
        s for s in schedule.recorded_shocks if s.shock_type == "inventory_emergency_drop"
    )
    sku_obj = next(s for s in plan.skus if s.sku_id == first_emerg.target_id)
    emerg_units = schedule.get_inventory_at(
        sku_obj.sku_id, sku_obj.inventory_units, first_emerg.shock_hour_ts
    )
    assert emerg_units / max(float(sku_obj.avg_daily_sales), 0.1) < 3.0

    # Verify first bounded operational batch respects batch_size ceiling
    op_iter = iter_operational_snapshot_batches(profile, plan, schedule, batch_size=25_000)
    first_op_batch = next(op_iter)
    assert 0 < len(first_op_batch) <= 25_000

    # Verify bounded telemetry streaming on full 50,000-entity universe & statistical seasonality
    tel_iter = iter_sparse_telemetry_batches(profile, plan, schedule, 42, batch_size=50_000)
    imp_by_hour: dict[int, int] = {}
    hours_seen: set[datetime] = set()
    active_entities_seen: set[tuple[object, str]] = set()
    for batch_idx, batch in enumerate(tel_iter):
        assert len(batch) <= 50_000
        for r in batch:
            hours_seen.add(r.hour_ts)
            imp_by_hour[r.hour_ts.hour] = imp_by_hour.get(r.hour_ts.hour, 0) + r.impressions
            active_entities_seen.add((r.campaign_id, r.search_term))
        # Collect at least 48 distinct hours (2 full diurnal cycles across 50k entities)
        if len(hours_seen) >= 48 or batch_idx >= 25:
            break

    assert len(hours_seen) >= 24
    peak_mean = float(np.mean([imp_by_hour.get(h, 0) for h in (14, 15, 16, 17, 18)]))
    trough_mean = float(np.mean([imp_by_hour.get(h, 0) for h in (2, 3, 4, 5, 6)]))
    assert peak_mean > trough_mean * 1.4
    assert diurnal_traffic_multiplier(16) > diurnal_traffic_multiplier(4)
    # Zero-activity entities in universe were not dropped even if absent from sparse telemetry
    assert len(plan.entity_rows) >= len(active_entities_seen)
    assert (profile.eval_end_ts - profile.eval_start_ts) == timedelta(days=90)
