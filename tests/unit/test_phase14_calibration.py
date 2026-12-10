from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from typer.testing import CliRunner

from adquant.api.main import create_app
from adquant.bidding.calibration import (
    compute_split_timestamp,
    evaluate_cvr_calibration,
    evaluate_cvr_calibration_from_arrays,
)
from adquant.cli import app as cli_app
from adquant.config import Settings
from adquant.db.local_session import (
    LocalSessionClickHouseRepository,
    LocalSessionPostgresRepository,
    LocalSessionStore,
)
from adquant.db.models import (
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    SnapshotRecord,
    ensure_utc,
)
from adquant.errors import AdquantError
from adquant.ingest.csv_importer import parse_amazon_tabular_bundle
from adquant.mcp.server import create_mcp_server
from adquant.simulator.generator import generate_in_memory_snapshot, seed_dataset
from adquant.simulator.profiles import get_profile

runner = CliRunner()


def _artifacts_to_arrays(profile_name: str, seed: int = 42) -> tuple[
    SnapshotRecord, EntityUniverseArrays, HourlyTelemetryArrays
]:
    art = generate_in_memory_snapshot(profile_name, seed)
    ent_rows = art.plan.entity_rows
    universe = EntityUniverseArrays(
        campaign_ids=[r.campaign_id for r in ent_rows],
        search_terms=[r.search_term for r in ent_rows],
        sku_ids=[r.sku_id for r in ent_rows],
        cluster_ids=[r.cluster_id for r in ent_rows],
        is_thin_data=[r.is_thin_data for r in ent_rows],
        initial_bid_cents=[r.initial_bid_cents for r in ent_rows],
    )
    telemetry = HourlyTelemetryArrays(
        hour_ts=[r.hour_ts for r in art.telemetry_rows],
        campaign_ids=[r.campaign_id for r in art.telemetry_rows],
        search_terms=[r.search_term for r in art.telemetry_rows],
        sku_ids=[r.sku_id for r in art.telemetry_rows],
        cluster_ids=[r.cluster_id for r in art.telemetry_rows],
        impressions=np.array([r.impressions for r in art.telemetry_rows], dtype=np.int64),
        clicks=np.array([r.clicks for r in art.telemetry_rows], dtype=np.int64),
        orders=np.array([r.orders for r in art.telemetry_rows], dtype=np.int64),
        spend_cents=np.array([r.spend_cents for r in art.telemetry_rows], dtype=np.int64),
        revenue_cents=np.array([r.revenue_cents for r in art.telemetry_rows], dtype=np.int64),
    )
    prof = get_profile(profile_name)
    snap = SnapshotRecord(
        snapshot_id=art.snapshot_id,
        profile=prof.name,
        root_seed=seed,
        warmup_start_ts=prof.warmup_start_ts,
        eval_start_ts=prof.eval_start_ts,
        eval_end_ts=prof.eval_end_ts,
        attribution_cutoff_ts=prof.eval_end_ts,
        status="sealed",
    )
    return snap, universe, telemetry


@pytest.mark.parametrize("profile_name", ["tiny", "demo"])
def test_hierarchical_bayes_beats_naive_on_thin_data_holdout(profile_name: str) -> None:
    """On tiny and demo, HB (M=20, M=40) beats naive Brier & Log-Loss on thin data."""
    snapshot, universe, telemetry = _artifacts_to_arrays(profile_name, seed=42)
    report = evaluate_cvr_calibration_from_arrays(
        snapshot=snapshot,
        universe=universe,
        telemetry=telemetry,
        split_ratio=0.7,
        thin_click_threshold=10,
    )

    assert report.evaluated_entity_count > 0
    assert report.thin_entity_count > 0
    assert report.total_holdout_clicks > 0

    by_name = {m.model_name: m for m in report.models}
    naive_thin = by_name["naive_empirical"].thin_data
    hb1_thin = by_name["hierarchical_bayes_v1"].thin_data
    hb2_thin = by_name["hierarchical_bayes_v2"].thin_data

    # Strict out-of-sample superiority on thin-data entities (< 10 training clicks)
    assert hb1_thin.brier_score < naive_thin.brier_score
    assert hb2_thin.brier_score < naive_thin.brier_score
    assert hb1_thin.log_loss < naive_thin.log_loss
    assert hb2_thin.log_loss < naive_thin.log_loss

    imp_by_name = {i.model_name: i for i in report.improvements_vs_naive}
    assert imp_by_name["hierarchical_bayes_v1"].thin_brier_reduction_pct > 0.0
    assert imp_by_name["hierarchical_bayes_v1"].thin_log_loss_reduction_pct > 0.0
    assert imp_by_name["hierarchical_bayes_v2"].thin_brier_reduction_pct > 0.0
    assert imp_by_name["hierarchical_bayes_v2"].thin_log_loss_reduction_pct > 0.0
    assert len(by_name["hierarchical_bayes_v1"].all_entities.reliability_bins) >= 2


def test_zero_future_leakage_invariant() -> None:
    """Modifying holdout conversions after T_split alters ground truth only, never predictions."""
    snapshot, universe, telemetry = _artifacts_to_arrays("tiny", seed=42)
    split_ts = compute_split_timestamp(snapshot.warmup_start_ts, snapshot.eval_end_ts, 0.7)

    rep_orig = evaluate_cvr_calibration_from_arrays(
        snapshot=snapshot,
        universe=universe,
        telemetry=telemetry,
        split_ratio=0.7,
    )

    # Flip all holdout orders (after T_split) to 100% conversion (orders = clicks)
    mutated_orders = telemetry.orders.copy()
    for idx, raw_hr in enumerate(telemetry.hour_ts):
        if ensure_utc(raw_hr) >= split_ts:
            mutated_orders[idx] = telemetry.clicks[idx]

    mutated_tel = HourlyTelemetryArrays(
        hour_ts=telemetry.hour_ts,
        campaign_ids=telemetry.campaign_ids,
        search_terms=telemetry.search_terms,
        sku_ids=telemetry.sku_ids,
        cluster_ids=telemetry.cluster_ids,
        impressions=telemetry.impressions,
        clicks=telemetry.clicks,
        orders=mutated_orders,
        spend_cents=telemetry.spend_cents,
        revenue_cents=telemetry.revenue_cents,
    )

    rep_mut = evaluate_cvr_calibration_from_arrays(
        snapshot=snapshot,
        universe=universe,
        telemetry=mutated_tel,
        split_ratio=0.7,
    )

    # Ground truth realized CVR changed dramatically
    assert rep_mut.total_holdout_orders != rep_orig.total_holdout_orders
    assert rep_mut.models[2].all_entities.mean_realized_cvr == pytest.approx(1.0)
    assert rep_orig.models[2].all_entities.mean_realized_cvr < 0.5

    # Every model's predicted CVR distribution and bin boundaries are bit-identical (zero leakage)
    for m_orig, m_mut in zip(rep_orig.models, rep_mut.models, strict=True):
        assert m_orig.all_entities.mean_predicted_cvr == m_mut.all_entities.mean_predicted_cvr
        assert m_orig.thin_data.mean_predicted_cvr == m_mut.thin_data.mean_predicted_cvr
        assert m_orig.high_volume.mean_predicted_cvr == m_mut.high_volume.mean_predicted_cvr
        for b_orig, b_mut in zip(
            m_orig.all_entities.reliability_bins,
            m_mut.all_entities.reliability_bins,
            strict=True,
        ):
            assert b_orig.lower_bound == b_mut.lower_bound
            assert b_orig.upper_bound == b_mut.upper_bound
            assert b_orig.mean_predicted_cvr == b_mut.mean_predicted_cvr


def test_calibration_works_on_uploaded_seller_csv_bundle() -> None:
    """Uploaded multi-week Amazon Search Term Report CSVs support the same holdout calibration."""
    ex_dir = Path("examples")
    rep_bytes = (ex_dir / "amazon_search_term_report.csv").read_bytes()
    econ_bytes = (ex_dir / "sku_unit_economics.csv").read_bytes()
    parsed = parse_amazon_tabular_bundle(
        report_bytes=rep_bytes,
        economics_bytes=econ_bytes,
        snapshot_name="examples-calib",
    )

    universe = EntityUniverseArrays(
        campaign_ids=[r.campaign_id for r in parsed.entity_universe],
        search_terms=[r.search_term for r in parsed.entity_universe],
        sku_ids=[r.sku_id for r in parsed.entity_universe],
        cluster_ids=[r.cluster_id for r in parsed.entity_universe],
        is_thin_data=[r.is_thin_data for r in parsed.entity_universe],
        initial_bid_cents=[r.initial_bid_cents for r in parsed.entity_universe],
    )
    telemetry = HourlyTelemetryArrays(
        hour_ts=[r.hour_ts for r in parsed.hourly_telemetry],
        campaign_ids=[r.campaign_id for r in parsed.hourly_telemetry],
        search_terms=[r.search_term for r in parsed.hourly_telemetry],
        sku_ids=[r.sku_id for r in parsed.hourly_telemetry],
        cluster_ids=[r.cluster_id for r in parsed.hourly_telemetry],
        impressions=np.array([r.impressions for r in parsed.hourly_telemetry], dtype=np.int64),
        clicks=np.array([r.clicks for r in parsed.hourly_telemetry], dtype=np.int64),
        orders=np.array([r.orders for r in parsed.hourly_telemetry], dtype=np.int64),
        spend_cents=np.array([r.spend_cents for r in parsed.hourly_telemetry], dtype=np.int64),
        revenue_cents=np.array([r.revenue_cents for r in parsed.hourly_telemetry], dtype=np.int64),
    )

    report = evaluate_cvr_calibration_from_arrays(
        snapshot=parsed.snapshot,
        universe=universe,
        telemetry=telemetry,
        split_ratio=0.7,
    )
    assert report.evaluated_entity_count > 0
    assert report.total_holdout_clicks > 0
    assert len(report.models) == 4


@pytest.mark.asyncio
async def test_calibration_rest_mcp_agent_and_cli_interfaces(tmp_path: Path) -> None:
    """Verify REST /v1/metrics/calibration, MCP tool, Ask Clara routing, and CLI help."""
    cfg = Settings(
        mode="local",
        storage_backend="session",
        session_file=str(tmp_path / "phase14_session.json"),
    )
    store = LocalSessionStore(Path(cfg.session_file or ""))
    pg = LocalSessionPostgresRepository(store)
    ch = LocalSessionClickHouseRepository(store)

    seed_res = await seed_dataset(
        cfg,
        profile_name="tiny",
        root_seed=42,
        replace=True,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    snap_id = str(seed_res.snapshot_id)

    direct = await evaluate_cvr_calibration(
        snapshot_id=seed_res.snapshot_id,
        split_ratio=0.7,
        settings=cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )

    # 1. REST endpoint parity + UI card presence
    app = create_app(
        cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        r = client.get(f"/v1/metrics/calibration?snapshot_id={snap_id}&split_ratio=0.7")
        assert r.status_code == 200
        assert r.json() == direct.model_dump(mode="json")

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Calibration &amp; Holdout Proof" in r_ui.text

        # 2. Ask Clara routes calibration proof question to evaluate_cvr_calibration
        r_ask = client.post(
            "/v1/agent/ask",
            json={
                "question": "Prove your CVR estimates actually beat raw orders/clicks",
                "snapshot_id": snap_id,
            },
        )
        assert r_ask.status_code == 200
        ask_body = r_ask.json()
        tool_names = [t["tool_name"] for t in ask_body["tool_traces"]]
        assert "evaluate_cvr_calibration" in tool_names
        assert "Brier" in ask_body["answer"]
        assert "Log-Loss" in ask_body["answer"]

    # 3. Read-only MCP tool parity
    mcp_srv = create_mcp_server(
        cfg,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    async with Client(mcp_srv) as mcp_client:
        res = await mcp_client.call_tool(
            "evaluate_cvr_calibration",
            {"snapshot_id": snap_id, "split_ratio": 0.7},
        )
        assert res.data == direct.model_dump(mode="json")

    # 4. CLI calibrate --help
    # Force plain output: CI captures Rich/ANSI color codes that split option names.
    cli_res = runner.invoke(
        cli_app, ["calibrate", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"}
    )
    assert cli_res.exit_code == 0
    plain_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", cli_res.stdout)
    assert "--split-ratio" in plain_help


def test_split_timestamp_validation() -> None:
    start = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    end = start + timedelta(days=10)
    split = compute_split_timestamp(start, end, split_ratio=0.7)
    assert split == start + timedelta(days=7)

    with pytest.raises(AdquantError):
        compute_split_timestamp(start, end, split_ratio=0.95)
    with pytest.raises(AdquantError):
        compute_split_timestamp(start, start + timedelta(hours=1), split_ratio=0.7)
    _ = uuid4()
