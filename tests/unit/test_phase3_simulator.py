from __future__ import annotations

import re
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest
from typer.testing import CliRunner

from adquant.cli import app as cli_app
from adquant.config import Settings
from adquant.db.models import SnapshotRecord
from adquant.errors import AdquantError, ErrorCode
from adquant.simulator.entities import build_entity_universe
from adquant.simulator.generator import generate_in_memory_snapshot
from adquant.simulator.profiles import EVAL_START_TS, WARMUP_START_TS, get_profile
from adquant.simulator.sealer import prepare_snapshot_slot, verify_default_policies
from adquant.simulator.shocks import build_shock_schedule, iter_operational_snapshot_batches
from adquant.simulator.telemetry import iter_sparse_telemetry_batches

runner = CliRunner()


def test_profile_registry_and_fixed_time_anchors() -> None:
    tiny = get_profile("tiny")
    demo = get_profile("demo")
    full = get_profile("full")

    assert (tiny.skus, tiny.campaigns, tiny.entities, tiny.eval_days, tiny.warmup_days) == (
        3,
        6,
        60,
        7,
        30,
    )
    assert (demo.skus, demo.campaigns, demo.entities, demo.eval_days, demo.warmup_days) == (
        10,
        40,
        2_000,
        30,
        30,
    )
    assert (full.skus, full.campaigns, full.entities, full.eval_days, full.warmup_days) == (
        50,
        200,
        50_000,
        90,
        30,
    )
    assert full.inventory_shock_skus == 5
    assert datetime(2026, 5, 2, 0, 0, tzinfo=UTC) == WARMUP_START_TS
    assert datetime(2026, 6, 1, 0, 0, tzinfo=UTC) == EVAL_START_TS


def test_tiny_dataset_is_bit_identical_for_same_seed() -> None:
    run_a = generate_in_memory_snapshot("tiny", root_seed=42)
    run_b = generate_in_memory_snapshot("tiny", root_seed=42)
    run_other = generate_in_memory_snapshot("tiny", root_seed=43)

    assert run_a.snapshot_id == run_b.snapshot_id
    assert run_a.checksum == run_b.checksum
    assert run_a.plan.entity_rows == run_b.plan.entity_rows
    assert run_a.operational_rows == run_b.operational_rows
    assert run_a.telemetry_rows == run_b.telemetry_rows
    assert run_a.shock_rows == run_b.shock_rows
    assert run_a.checksum != run_other.checksum


def test_entity_universe_sorting_literal_terms_and_initial_bids() -> None:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    rows = artifacts.plan.entity_rows

    assert len(rows) == 60
    assert rows == sorted(rows, key=lambda r: (r.campaign_id, r.search_term))
    assert all(30.0 <= r.initial_bid_cents <= 150.0 for r in rows)

    terms = {r.search_term for r in rows}
    assert ' "Pro" Wireless Earbuds — 100% ' in terms
    assert "Wireless Earbuds Pro" in terms
    assert "wireless earbuds pro" in terms
    assert ' café grinder "stainless" 300g ' in terms


def test_strict_70_percent_thin_data_and_trailing_window_invariant() -> None:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    profile = get_profile("tiny")
    rows = artifacts.plan.entity_rows

    thin_entities = {(r.campaign_id, r.search_term) for r in rows if r.is_thin_data}
    assert len(thin_entities) == 42  # exact 70% of 60

    # Independently verify every 30-day (720-hour) sliding window has < 10 clicks
    entity_index = {
        (r.campaign_id, r.search_term): idx for idx, r in enumerate(rows) if r.is_thin_data
    }
    clicks_matrix = np.zeros((len(entity_index), profile.total_hours), dtype=np.int64)
    thin_lookup = {pair: pos for pos, pair in enumerate(entity_index)}

    for t_row in artifacts.telemetry_rows:
        # Bernoulli conversion & sparse activity invariants
        assert 0 <= t_row.orders <= t_row.clicks
        assert t_row.impressions > 0 or t_row.clicks > 0

        key = (t_row.campaign_id, t_row.search_term)
        if key in thin_lookup:
            hr_idx = int((t_row.hour_ts - profile.warmup_start_ts).total_seconds() // 3600)
            clicks_matrix[thin_lookup[key], hr_idx] += t_row.clicks

    window = 30 * 24
    for pos in range(len(entity_index)):
        series = clicks_matrix[pos]
        cumsum = np.concatenate([[0], np.cumsum(series)])
        rolling = cumsum[window:] - cumsum[:-window]
        assert int(np.max(rolling)) < 10


def test_shocks_and_diurnal_seasonality_are_discoverable() -> None:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    op_by_key = {
        (r.sku_id, r.effective_hour_ts): r for r in artifacts.operational_rows
    }

    soft_shocks = [s for s in artifacts.shock_rows if s.shock_type == "inventory_soft_drop"]
    emerg_shocks = [
        s for s in artifacts.shock_rows if s.shock_type == "inventory_emergency_drop"
    ]
    cpc_shocks = [s for s in artifacts.shock_rows if s.shock_type == "cpc_spike"]

    assert len(soft_shocks) == 2
    assert len(emerg_shocks) == 2
    assert len(cpc_shocks) == 2

    for shock in soft_shocks:
        op = op_by_key[(shock.target_id, shock.shock_hour_ts)]
        cover = op.inventory_units / max(op.avg_daily_sales, 0.1)
        assert 3.0 <= cover < 14.0

    for shock in emerg_shocks:
        op = op_by_key[(shock.target_id, shock.shock_hour_ts)]
        cover = op.inventory_units / max(op.avg_daily_sales, 0.1)
        assert cover < 3.0

    # Verify CPC spikes produce sharply higher effective CPC than non-shock campaign mean
    tel_by_camp_hour: dict[tuple[str, datetime], tuple[int, int]] = {}
    for t in artifacts.telemetry_rows:
        k = (str(t.campaign_id), t.hour_ts)
        prev_spend, prev_clicks = tel_by_camp_hour.get(k, (0, 0))
        tel_by_camp_hour[k] = (prev_spend + t.spend_cents, prev_clicks + t.clicks)

    for spike in cpc_shocks:
        s_spend, s_clicks = tel_by_camp_hour[(spike.target_id, spike.shock_hour_ts)]
        assert s_clicks > 0
        shock_cpc = s_spend / s_clicks
        baseline_cpcs = [
            sp / cl
            for (cid_str, hr), (sp, cl) in tel_by_camp_hour.items()
            if cid_str == spike.target_id and hr != spike.shock_hour_ts and cl > 0
        ]
        assert shock_cpc > 2.5 * (sum(baseline_cpcs) / len(baseline_cpcs))

    # Diurnal seasonality check: peak UTC hours 14..18 > trough UTC hours 02..06
    peak_imps = sum(t.impressions for t in artifacts.telemetry_rows if 14 <= t.hour_ts.hour <= 18)
    trough_imps = sum(t.impressions for t in artifacts.telemetry_rows if 2 <= t.hour_ts.hour <= 6)
    assert peak_imps > trough_imps * 1.8


def test_bounded_batch_streaming_matches_unbounded() -> None:
    profile = get_profile("tiny")
    sid = uuid4()
    plan = build_entity_universe(profile, sid, 42)
    schedule = build_shock_schedule(profile, plan, 42)

    op_chunks = list(iter_operational_snapshot_batches(profile, plan, schedule, batch_size=250))
    assert all(len(c) <= 250 for c in op_chunks)
    assert sum(len(c) for c in op_chunks) == profile.campaigns * profile.total_hours

    tel_chunks_small = list(
        iter_sparse_telemetry_batches(profile, plan, schedule, 42, batch_size=120)
    )
    tel_chunks_large = list(
        iter_sparse_telemetry_batches(profile, plan, schedule, 42, batch_size=50_000)
    )
    assert all(len(c) <= 120 for c in tel_chunks_small)
    assert [r for c in tel_chunks_small for r in c] == [
        r for c in tel_chunks_large for r in c
    ]


@pytest.mark.asyncio
async def test_sealer_refuses_duplicate_sealed_snapshot_and_verifies_policies() -> None:
    settings = Settings()
    snap_id = uuid4()
    profile = get_profile("tiny")

    sealed_snap = SnapshotRecord(
        snapshot_id=snap_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=profile.warmup_start_ts,
        eval_start_ts=profile.eval_start_ts,
        eval_end_ts=profile.eval_end_ts,
        attribution_cutoff_ts=profile.eval_end_ts,
        status="sealed",
    )

    pg_repo = AsyncMock()
    ch_repo = AsyncMock()
    pg_repo.find_snapshot.return_value = sealed_snap
    pg_repo.create_snapshot.return_value = sealed_snap

    with pytest.raises(AdquantError) as exc:
        await prepare_snapshot_slot(
            settings=settings,
            pg_repo=pg_repo,
            ch_repo=ch_repo,
            snapshot_id=snap_id,
            profile=profile,
            root_seed=42,
            replace=False,
        )
    assert exc.value.code == ErrorCode.EXECUTION_CONFLICT

    await prepare_snapshot_slot(
        settings=settings,
        pg_repo=pg_repo,
        ch_repo=ch_repo,
        snapshot_id=snap_id,
        profile=profile,
        root_seed=42,
        replace=True,
    )
    ch_repo.delete_snapshot_data.assert_awaited_once_with(snap_id)
    pg_repo.delete_snapshot.assert_awaited_once_with(snap_id)

    await verify_default_policies(pg_repo)
    assert pg_repo.register_policy.await_count == 2


def test_cli_seed_help_shows_replace_flag() -> None:
    res = runner.invoke(cli_app, ["seed", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.stdout)
    assert "--profile" in plain
    assert "--seed" in plain
    assert "--replace" in plain
