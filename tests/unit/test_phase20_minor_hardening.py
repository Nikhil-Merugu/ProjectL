from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.unit.test_phase6_replay import (
    InMemoryReplayClickHouseRepo,
    InMemoryReplayPostgresRepo,
    _to_arrays,
)

from adquant.agent.investigator import _collect_citations_and_allowed_sets
from adquant.agent.models import ToolInvocationTrace
from adquant.api.main import create_app
from adquant.bidding.calibration import (
    DEFAULT_PRIOR_STRENGTH_SWEEP,
    evaluate_cvr_calibration_from_arrays,
    evaluate_prior_strength_sensitivity_from_arrays,
)
from adquant.bidding.features import load_frozen_features_for_hour
from adquant.config import Settings
from adquant.db.models import HourlyTelemetryArrays, SnapshotRecord, ensure_utc
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.validators import AccessContext
from adquant.simulator.generator import InMemorySnapshotArtifacts, generate_in_memory_snapshot


def _snapshot_from_artifacts(artifacts: InMemorySnapshotArtifacts) -> SnapshotRecord:
    return SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 2, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        entity_count=len(artifacts.plan.entity_rows),
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        manifest_json={
            "campaign_names": {
                str(r.campaign_id): f"Camp {r.campaign_id}" for r in artifacts.plan.entity_rows
            }
        },
        status="sealed",
    )


def test_collect_citations_guards_nonfinite_decimal_quantize() -> None:
    trace = ToolInvocationTrace(
        step_index=0,
        tool_name="detect_spend_anomalies",
        arguments={},
        status="ok",
        raw_payload={
            "metric": "spend_cents",
            "observed_value": "NaN",
            "reference_mean": "Infinity",
            "acos": "-Infinity",
            "margin_fraction": "NaN",
            "split_ratio": "NaN",
            "nested": {
                "metric": "effective_cpc_cents",
                "observed_value": None,
                "reference_mean": "sNaN",
            },
        },
        duration_ms=1.0,
    )
    entities, reasons, ids, currency, allowed_dollars, allowed_pcts = (
        _collect_citations_and_allowed_sets([trace])
    )
    assert entities == []
    assert reasons == []
    assert ids == []
    assert currency == []
    assert len(allowed_dollars) == 0
    assert len(allowed_pcts) == 0


def test_snapshots_and_calibration_respect_access_context_scoping() -> None:
    artifacts1 = generate_in_memory_snapshot("tiny", root_seed=42)
    eu1, tel1, op1 = _to_arrays(artifacts1)
    snap1 = _snapshot_from_artifacts(artifacts1)

    now = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    other_camp = uuid4()
    snap2 = SnapshotRecord(
        snapshot_id=uuid4(),
        profile="tiny",
        root_seed=99,
        warmup_start_ts=now,
        eval_start_ts=now + timedelta(days=7),
        eval_end_ts=now + timedelta(days=14),
        attribution_cutoff_ts=now + timedelta(days=14),
        entity_count=1,
        telemetry_row_count=10,
        checksum="a" * 64,
        manifest_json={"campaign_names": {str(other_camp): "Other Camp"}},
        status="sealed",
    )

    pg = InMemoryReplayPostgresRepo(snap1)
    pg.snapshots[snap2.snapshot_id] = snap2
    pg.list_snapshots = AsyncMock(  # type: ignore[attr-defined]
        side_effect=lambda limit=50: list(pg.snapshots.values())[:limit]
    )
    ch = InMemoryReplayClickHouseRepo(eu1, tel1, op1)

    # 1. Scoped allowed_snapshot_ids filters /v1/snapshots and blocks unauthorized calibration
    snap_scoped_app = create_app(
        Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        access_context_override=AccessContext(
            allowed_snapshot_ids=frozenset({snap1.snapshot_id}),
        ),
    )
    with TestClient(snap_scoped_app) as client:
        r_snaps = client.get("/v1/snapshots")
        assert r_snaps.status_code == 200
        returned_ids = {row["snapshot_id"] for row in r_snaps.json()}
        assert returned_ids == {str(snap1.snapshot_id)}

        r_cal_ok = client.get(
            "/v1/metrics/calibration",
            params={"snapshot_id": str(snap1.snapshot_id), "split_ratio": 0.7},
        )
        assert r_cal_ok.status_code == 200

        ch_spy = AsyncMock(side_effect=AssertionError("CH must not be queried"))
        ch.read_entity_universe_arrays = ch_spy  # type: ignore[method-assign]
        r_cal_denied = client.get(
            "/v1/metrics/calibration",
            params={"snapshot_id": str(snap2.snapshot_id), "split_ratio": 0.7},
        )
        assert r_cal_denied.status_code == 403
        assert r_cal_denied.json()["error"]["code"] == "UNAUTHORIZED"

    # 2. Scoped allowed_campaign_ids filters /v1/snapshots and scopes calibration entities
    allowed_camp = eu1.campaign_ids[0]
    ch_full = InMemoryReplayClickHouseRepo(eu1, tel1, op1)
    camp_scoped_app = create_app(
        Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch_full,  # type: ignore[arg-type]
        access_context_override=AccessContext(
            allowed_campaign_ids=frozenset({allowed_camp}),
        ),
    )
    with TestClient(camp_scoped_app) as client:
        r_camp_snaps = client.get("/v1/snapshots")
        assert r_camp_snaps.status_code == 200
        assert {row["snapshot_id"] for row in r_camp_snaps.json()} == {str(snap1.snapshot_id)}

        r_camp_cal = client.get(
            "/v1/metrics/calibration",
            params={"snapshot_id": str(snap1.snapshot_id), "split_ratio": 0.7},
        )
        assert r_camp_cal.status_code == 200
        expected_camp_entities = sum(1 for cid in eu1.campaign_ids if cid == allowed_camp)
        assert r_camp_cal.json()["evaluated_entity_count"] <= expected_camp_entities

    # 3. Scoped allowed_campaign_ids with zero overlap in snapshot returns 403 UNAUTHORIZED
    zero_overlap_app = create_app(
        Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch_full,  # type: ignore[arg-type]
        access_context_override=AccessContext(
            allowed_campaign_ids=frozenset({other_camp}),
        ),
    )
    with TestClient(zero_overlap_app) as client:
        r_denied_ent = client.get(
            "/v1/metrics/calibration",
            params={"snapshot_id": str(snap1.snapshot_id), "split_ratio": 0.7},
        )
        assert r_denied_ent.status_code == 403
        assert r_denied_ent.json()["error"]["code"] == "UNAUTHORIZED"


def test_prior_strength_sensitivity_sweep_matches_calibration_points() -> None:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    snap = _snapshot_from_artifacts(artifacts)
    eu, tel, _op = _to_arrays(artifacts)

    cal = evaluate_cvr_calibration_from_arrays(
        snapshot=snap,
        universe=eu,
        telemetry=tel,
        split_ratio=0.7,
    )
    sweep = evaluate_prior_strength_sensitivity_from_arrays(
        snapshot=snap,
        universe=eu,
        telemetry=tel,
        prior_strengths=DEFAULT_PRIOR_STRENGTH_SWEEP,
        split_ratio=0.7,
    )
    assert [pt.prior_strength for pt in sweep] == list(DEFAULT_PRIOR_STRENGTH_SWEEP)

    by_m = {pt.prior_strength: pt for pt in sweep}
    v1_summary = next(m for m in cal.models if m.model_name == "hierarchical_bayes_v1")
    v2_summary = next(m for m in cal.models if m.model_name == "hierarchical_bayes_v2")
    assert by_m[20.0].all_entities.brier_score == v1_summary.all_entities.brier_score
    assert by_m[40.0].thin_data.log_loss == v2_summary.thin_data.log_loss

    with pytest.raises(AdquantError) as bad_m:
        evaluate_prior_strength_sensitivity_from_arrays(
            snapshot=snap,
            universe=eu,
            telemetry=tel,
            prior_strengths=[],
        )
    assert bad_m.value.code == ErrorCode.INVALID_INPUT


@pytest.mark.asyncio
async def test_window_sql_pushdown_bucket_shape_matches_hourly_features() -> None:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    eu, tel, op = _to_arrays(artifacts)
    snap = _snapshot_from_artifacts(artifacts)
    decision_hour = ensure_utc(snap.eval_start_ts) + timedelta(hours=14)
    window_start = decision_hour - timedelta(days=30)
    midnight_utc = decision_hour.replace(hour=0, minute=0, second=0, microsecond=0)

    raw_ch = InMemoryReplayClickHouseRepo(eu, tel, op)
    raw_ch.read_operational_snapshots_at_hour = (  # type: ignore[attr-defined]
        lambda sid, hr: raw_ch.read_operational_snapshots_arrays(sid, hr, hr + timedelta(hours=1))
    )
    batch_raw = await load_frozen_features_for_hour(
        ch_repo=raw_ch,  # type: ignore[arg-type]
        snapshot=snap,
        decision_hour=decision_hour,
    )

    # Simulate _SQL_READ_TELEMETRY_WINDOW_AGGREGATES (pre-midnight & today buckets per entity)
    grouped: dict[tuple[datetime, UUID, str, str, str], list[int]] = {}
    for idx, hr_raw in enumerate(tel.hour_ts):
        hr = ensure_utc(hr_raw)
        if hr < window_start or hr >= decision_hour:
            continue
        bucket_ts = midnight_utc if hr >= midnight_utc else window_start
        key = (
            bucket_ts,
            tel.campaign_ids[idx],
            tel.search_terms[idx],
            tel.sku_ids[idx],
            tel.cluster_ids[idx],
        )
        acc = grouped.setdefault(key, [0, 0, 0, 0, 0])
        acc[0] += int(tel.impressions[idx])
        acc[1] += int(tel.clicks[idx])
        acc[2] += int(tel.orders[idx])
        acc[3] += int(tel.spend_cents[idx])
        acc[4] += int(tel.revenue_cents[idx])

    ordered_keys = sorted(grouped.keys(), key=lambda k: (k[1], k[2], k[0]))
    bucketed_tel = HourlyTelemetryArrays(
        hour_ts=[k[0] for k in ordered_keys],
        campaign_ids=[k[1] for k in ordered_keys],
        search_terms=[k[2] for k in ordered_keys],
        sku_ids=[k[3] for k in ordered_keys],
        cluster_ids=[k[4] for k in ordered_keys],
        impressions=np.array([grouped[k][0] for k in ordered_keys], dtype=np.uint32),
        clicks=np.array([grouped[k][1] for k in ordered_keys], dtype=np.uint32),
        orders=np.array([grouped[k][2] for k in ordered_keys], dtype=np.uint32),
        spend_cents=np.array([grouped[k][3] for k in ordered_keys], dtype=np.uint64),
        revenue_cents=np.array([grouped[k][4] for k in ordered_keys], dtype=np.uint64),
    )

    class _PushdownCH(InMemoryReplayClickHouseRepo):
        async def read_operational_snapshots_at_hour(
            self, snapshot_id: UUID, decision_hour_arg: datetime
        ) -> Any:
            return await self.read_operational_snapshots_arrays(
                snapshot_id, decision_hour_arg, decision_hour_arg + timedelta(hours=1)
            )

        async def read_window_telemetry_arrays(
            self, _snapshot_id: UUID, _start_ts: datetime, _end_ts: datetime
        ) -> HourlyTelemetryArrays:
            return bucketed_tel

    push_ch = _PushdownCH(eu, tel, op)
    batch_push = await load_frozen_features_for_hour(
        ch_repo=push_ch,  # type: ignore[arg-type]
        snapshot=snap,
        decision_hour=decision_hour,
    )
    assert np.array_equal(batch_push.clicks, batch_raw.clicks)
    assert np.array_equal(batch_push.orders, batch_raw.orders)
    assert np.array_equal(batch_push.cluster_clicks, batch_raw.cluster_clicks)
    assert np.array_equal(batch_push.sku_clicks, batch_raw.sku_clicks)
    assert np.array_equal(batch_push.dataset_clicks, batch_raw.dataset_clicks)
    assert np.array_equal(batch_push.spend_today_cents, batch_raw.spend_today_cents)
    assert np.array_equal(
        batch_push.attributed_revenue_cents, batch_raw.attributed_revenue_cents
    )
