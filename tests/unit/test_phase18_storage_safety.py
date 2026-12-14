from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from tests.unit.test_phase6_replay import (
    InMemoryReplayClickHouseRepo,
    InMemoryReplayPostgresRepo,
    _to_arrays,
)

from adquant.api.main import create_app
from adquant.bidding.dry_run import run_dry_run
from adquant.bidding.engine import BiddingRunRequest, run_bidding
from adquant.bidding.models import DryRunRequest
from adquant.config import Settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import (
    LocalSessionPostgresRepository,
    LocalSessionStore,
    clear_local_session_cache,
)
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    EntityUniverseRow,
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    PolicyRecord,
    RunRecord,
    SnapshotRecord,
)
from adquant.db.models import (
    PolicyConfig as DbPolicyConfig,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.csv_importer import import_tabular_snapshot
from adquant.simulator.generator import generate_in_memory_snapshot


def _make_sample_csv() -> bytes:
    return (
        b"Start Date,End Date,Campaign Name,Ad Group Name,Customer Search Term,"
        b"Impressions,Clicks,Spend,7 Day Total Sales,7 Day Total Orders (#)\n"
        b"2026-05-01,2026-05-01,Camp A,Core,espresso grinder,100,10,5.00,50.00,1\n"
    )


def _make_sample_econ_csv() -> bytes:
    return (
        b"campaign_name,sku_id,price,cogs,fba_fee,inventory_units,avg_daily_sales,daily_budget\n"
        b"Camp A,SKU-A,50.00,15.00,5.00,100,5.0,100.00\n"
    )


@pytest.mark.asyncio
async def test_postgres_fail_run_requires_running_status_and_returns_none() -> None:
    executed_sql: list[str] = []

    fake_cur = MagicMock()
    fake_cur.execute = AsyncMock(side_effect=lambda sql, _params=None: executed_sql.append(sql))
    fake_cur.fetchone = AsyncMock(return_value=None)
    fake_cur.__aenter__ = AsyncMock(return_value=fake_cur)
    fake_cur.__aexit__ = AsyncMock(return_value=False)

    fake_tx = MagicMock()
    fake_tx.__aenter__ = AsyncMock(return_value=fake_tx)
    fake_tx.__aexit__ = AsyncMock(return_value=False)

    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cur
    fake_conn.transaction.return_value = fake_tx
    fake_conn.__aenter__ = AsyncMock(return_value=fake_conn)
    fake_conn.__aexit__ = AsyncMock(return_value=False)

    fake_pool = MagicMock()
    fake_pool.connection.return_value = fake_conn

    pg = PostgresRepository(Settings())
    pg._pool = fake_pool

    res = await pg.fail_run(
        run_id=uuid4(),
        error_code="EXECUTION_CONFLICT",
        error_message="already completed",
        actual_row_count=0,
    )
    assert res is None
    assert executed_sql
    assert "AND status = 'running'" in executed_sql[0]


@pytest.mark.asyncio
async def test_local_session_fail_run_leaves_completed_untouched() -> None:
    store = LocalSessionStore(session_path=None)
    pg = LocalSessionPostgresRepository(store)
    await pg.open()

    snap_id = uuid4()
    run_id = uuid4()
    now = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    await pg.create_snapshot(
        SnapshotRecord(
            snapshot_id=snap_id,
            profile="tiny",
            root_seed=42,
            warmup_start_ts=now - timedelta(days=30),
            eval_start_ts=now,
            eval_end_ts=now + timedelta(days=1),
            attribution_cutoff_ts=now + timedelta(days=1),
            status="sealed",
        )
    )
    await pg.acquire_run_lock(
        run_id=run_id,
        run_type="bidding",
        snapshot_id=snap_id,
        start_ts=now,
        end_ts=now + timedelta(hours=1),
        random_seed=42,
        request_payload_hash="h1",
        policy_version="v1",
    )
    completed = await pg.complete_run(
        run_id=run_id,
        expected_row_count=10,
        actual_row_count=10,
        output_checksum="a" * 64,
    )
    assert completed.status == "completed"

    # Calling fail_run on an already-completed run returns None and preserves 'completed'
    assert (
        await pg.fail_run(
            run_id=run_id,
            error_code="CANCELLED",
            error_message="late cleanup",
        )
        is None
    )
    assert (await pg.get_run(run_id)).status == "completed"


@pytest.mark.asyncio
async def test_engine_shields_fail_run_on_cancellation_and_dry_run_skips_racy_get_run() -> None:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 2, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        entity_count=60,
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    eu, tel, op = _to_arrays(artifacts)
    pg = InMemoryReplayPostgresRepo(snap)
    ch = InMemoryReplayClickHouseRepo(eu, tel, op)
    ch.read_operational_snapshots_at_hour = (  # type: ignore[attr-defined]
        lambda sid, hr: ch.read_operational_snapshots_arrays(sid, hr, hr + timedelta(hours=1))
    )

    fail_calls: list[UUID] = []
    orig_fail = pg.fail_run

    async def slow_fail_run(
        *,
        run_id: UUID,
        error_code: str,
        error_message: str,
        actual_row_count: int = 0,
    ) -> RunRecord:
        await asyncio.sleep(0.02)
        fail_calls.append(run_id)
        return await orig_fail(
            run_id=run_id,
            error_code=error_code,
            error_message=error_message,
            actual_row_count=actual_row_count,
        )

    pg.fail_run = slow_fail_run  # type: ignore[method-assign]

    async def cancel_insert(
        _run_id: UUID, _rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        raise asyncio.CancelledError

    ch.insert_bid_decisions = cancel_insert  # type: ignore[method-assign]

    with pytest.raises(asyncio.CancelledError):
        await run_bidding(
            BiddingRunRequest(
                decision_hour=datetime(2026, 6, 3, 15, 0, tzinfo=UTC),
                policy_version="v1",
                snapshot_id=snap.snapshot_id,
            ),
            settings=Settings(),
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert len(fail_calls) == 1
    assert pg.runs[fail_calls[0]].status == "failed"

    # Dry-run failure cleanup calls fail_run directly without racy get_run pre-check
    pg2 = InMemoryReplayPostgresRepo(snap)
    ch2 = InMemoryReplayClickHouseRepo(eu, tel, op)
    get_run_calls: list[UUID] = []
    orig_get_run = pg2.get_run

    async def tracked_get_run(run_id: UUID) -> RunRecord:
        get_run_calls.append(run_id)
        return await orig_get_run(run_id)

    pg2.get_run = tracked_get_run  # type: ignore[method-assign]

    insert_attempt = 0

    async def fail_second_insert(
        run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        nonlocal insert_attempt
        insert_attempt += 1
        if insert_attempt == 2:
            raise AdquantError(ErrorCode.DEPENDENCY_UNAVAILABLE, "simulated mid-dry-run error")
        row_list = list(rows)
        ch2.decisions_by_run[run_id] = row_list
        return BatchVerificationResult(
            expected_rows=len(row_list),
            verified_rows=len(row_list),
            checksum="ok",
        )

    ch2.insert_bid_decisions = fail_second_insert  # type: ignore[method-assign]

    with pytest.raises(AdquantError):
        await run_dry_run(
            DryRunRequest(
                baseline_policy_version="v1",
                candidate_policy_version="v2",
                start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
                end_ts=datetime(2026, 6, 1, 2, 0, tzinfo=UTC),
                snapshot_id=snap.snapshot_id,
            ),
            settings=Settings(),
            pg_repo=pg2,  # type: ignore[arg-type]
            ch_repo=ch2,  # type: ignore[arg-type]
        )
    assert get_run_calls == []
    statuses = sorted(r.status for r in pg2.runs.values())
    assert statuses == ["completed", "failed", "failed"]


@pytest.mark.asyncio
async def test_clickhouse_repository_isolates_clients_per_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_clients: list[MagicMock] = []
    active_threads_by_client: dict[int, set[int]] = {}
    client_lock = threading.Lock()

    def fake_get_client(**kwargs: Any) -> MagicMock:
        _ = kwargs
        client = MagicMock()
        cid = id(client)

        def fake_query(*_a: Any, **_kw: Any) -> MagicMock:
            tid = threading.get_ident()
            with client_lock:
                active_threads_by_client.setdefault(cid, set()).add(tid)
            time.sleep(0.02)
            res = MagicMock()
            res.result_columns = [
                [str(uuid4())],
                ["term"],
                ["SKU-1"],
                ["core"],
                [0],
                [75.0],
            ]
            return res

        client.query.side_effect = fake_query
        with client_lock:
            created_clients.append(client)
        return client

    monkeypatch.setattr("adquant.db.clickhouse.clickhouse_connect.get_client", fake_get_client)

    ch = ClickHouseRepository(Settings())
    ch.open()
    try:
        sid = uuid4()
        results = await asyncio.gather(
            *(ch.read_entity_universe_arrays(sid) for _ in range(10))
        )
        assert len(results) == 10
        assert all(r.sku_ids == ["SKU-1"] for r in results)
        # No single ClickHouse client instance was ever shared across multiple worker threads
        assert all(len(tids) == 1 for tids in active_threads_by_client.values())
    finally:
        ch.close()

    assert all(c.close.call_count == 1 for c in created_clients)


@pytest.mark.asyncio
async def test_import_tabular_snapshot_rolls_back_pg_and_ch_on_failure() -> None:
    snap = SnapshotRecord(
        snapshot_id=uuid4(),
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 1, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 5, 31, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        status="sealed",
    )

    class _AtomicPgRepo:
        def __init__(self) -> None:
            self.snapshots: dict[UUID, SnapshotRecord] = {}
            v1 = DbPolicyConfig(prior_strength=20, target_profit_factor=0.8)
            self.policies = {
                "v1": PolicyRecord(
                    policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                    version="v1",
                    name="v1",
                    config=v1,
                    config_digest=v1.digest(),
                    is_active=True,
                ),
            }

        async def open(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def register_policy(self, **_kw: Any) -> PolicyRecord:
            return self.policies["v1"]

        async def get_policy(self, version: str) -> PolicyRecord:
            if version not in self.policies:
                raise AdquantError(ErrorCode.NOT_FOUND, f"Policy '{version}' not found")
            return self.policies[version]

        async def find_snapshot(self, snapshot_id: UUID) -> SnapshotRecord | None:
            return self.snapshots.get(snapshot_id)

        async def delete_snapshot(self, snapshot_id: UUID) -> None:
            self.snapshots.pop(snapshot_id, None)

        async def upsert_skus(self, _skus: Any) -> None:
            return None

        async def upsert_campaigns(self, _camps: Any) -> None:
            return None

        async def create_snapshot(self, s: SnapshotRecord) -> SnapshotRecord:
            self.snapshots[s.snapshot_id] = s
            return s

    class _AtomicChRepo:
        def __init__(self) -> None:
            self.eu: dict[UUID, list[EntityUniverseRow]] = {}
            self.op: dict[UUID, list[OperationalSnapshotRow]] = {}
            self.tel: dict[UUID, list[HourlyTelemetryRow]] = {}
            self.deleted: list[UUID] = []

        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
            self.deleted.append(snapshot_id)
            self.eu.pop(snapshot_id, None)
            self.op.pop(snapshot_id, None)
            self.tel.pop(snapshot_id, None)

        async def insert_entity_universe(
            self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
        ) -> BatchVerificationResult:
            self.eu[snapshot_id] = list(rows)
            return BatchVerificationResult(len(rows), len(rows), "eu")

        async def insert_operational_snapshots(
            self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
        ) -> BatchVerificationResult:
            self.op[snapshot_id] = list(rows)
            return BatchVerificationResult(len(rows), len(rows), "op")

        async def insert_hourly_telemetry(
            self, _snapshot_id: UUID, _rows: Sequence[HourlyTelemetryRow]
        ) -> BatchVerificationResult:
            raise AdquantError(ErrorCode.DEPENDENCY_UNAVAILABLE, "CH telemetry write failed")

    pg = _AtomicPgRepo()
    ch = _AtomicChRepo()

    with pytest.raises(AdquantError) as exc:
        await import_tabular_snapshot(
            report_bytes=_make_sample_csv(),
            report_filename="report.csv",
            economics_bytes=_make_sample_econ_csv(),
            economics_filename="econ.csv",
            pg_repo=pg,  # type: ignore[arg-type]
            ch_repo=ch,  # type: ignore[arg-type]
        )
    assert exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE
    assert len(ch.deleted) == 1
    assert pg.snapshots == {}
    assert ch.eu == {}
    assert ch.op == {}

    # confirm-and-run validates policy versions BEFORE creating any snapshot or CH data
    _ = snap
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.post(
            "/v1/ingest/confirm-and-run",
            json={
                "search_term_csv": _make_sample_csv().decode("utf-8"),
                "sku_economics_csv": _make_sample_econ_csv().decode("utf-8"),
                "baseline_policy_version": "v1",
                "candidate_policy_version": "v_does_not_exist",
            },
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"
        assert pg.snapshots == {}
        assert ch.eu == {}


def test_local_session_backs_up_corrupt_json_and_warns_above_50k_rows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clear_local_session_cache()
    sess_file = tmp_path / "session.json"
    sess_file.write_text("{corrupt-json", encoding="utf-8")

    store = LocalSessionStore(session_path=sess_file)
    with caplog.at_level(logging.WARNING, logger="adquant.local_session"):
        store.ensure_loaded()

    backups = list(tmp_path.glob("session.json.corrupt.*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{corrupt-json"
    assert not sess_file.exists()

    # Populate > 50,000 bulk rows and verify persist() logs a clear warning instead of silent skip
    snap_id = uuid4()
    now = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    cid = uuid4()
    store.operational_snapshots[snap_id] = [
        OperationalSnapshotRow.model_construct(
            snapshot_id=snap_id,
            sku_id="SKU-1",
            campaign_id=cid,
            effective_hour_ts=now,
            price_cents=1000,
            cogs_cents=300,
            fulfillment_fee_cents=100,
            margin_fraction=0.6,
            inventory_units=50,
            avg_daily_sales=5.0,
            daily_budget_cents=5000,
            campaign_status="active",
        )
    ] * 50_001

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="adquant.local_session"):
        store.persist()

    assert any("50,000" in rec.message for rec in caplog.records)
    assert not sess_file.exists()
