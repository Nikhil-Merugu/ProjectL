from __future__ import annotations

import math
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from adquant.api.main import create_app
from adquant.cli import app as cli_app
from adquant.config import Settings, resolve_project_dir
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.migrate import (
    apply_clickhouse_migrations,
    apply_postgres_migrations,
    default_migrations_root,
    discover_migrations,
    split_sql_statements,
)
from adquant.db.models import (
    BidDecisionRow,
    CampaignRecord,
    EntityUniverseRow,
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    PolicyConfig,
    SkuRecord,
    compute_decision_checksum,
    compute_telemetry_checksum,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode

runner = CliRunner()


def test_discover_and_split_migrations() -> None:
    root = default_migrations_root()
    pg_migs = discover_migrations(root / "postgres")
    ch_migs = discover_migrations(root / "clickhouse")

    assert [m.version for m in pg_migs] == [
        "001_init.sql",
        "002_snapshot_replace_guard.sql",
    ]
    assert [m.version for m in ch_migs] == ["001_init.sql"]

    pg_stmts = split_sql_statements(pg_migs[0].sql)
    ch_stmts = split_sql_statements(ch_migs[0].sql)

    assert any("CREATE OR REPLACE FUNCTION prevent_policy_mutation()" in s for s in pg_stmts)
    assert any("uq_run_registry_single_active" in s for s in pg_stmts)
    assert len(ch_stmts) >= 7
    assert any("CREATE TABLE IF NOT EXISTS bid_decision_log" in s for s in ch_stmts)


def test_split_sql_statements_preserves_dollar_quotes_and_comments() -> None:
    sql = """
    -- leading comment; ignored
    CREATE TABLE t (id INT);
    CREATE FUNCTION f() RETURNS TRIGGER AS $$
    BEGIN
        RAISE EXCEPTION 'bad; value';
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    /* block ; comment */
    INSERT INTO t VALUES (1);
    """
    stmts = split_sql_statements(sql)
    assert len(stmts) == 3
    assert "RAISE EXCEPTION 'bad; value';" in stmts[1]


def test_seeded_policy_digests_match_postgres_migration() -> None:
    v1 = PolicyConfig(prior_strength=20, target_profit_factor=0.8)
    v2 = PolicyConfig(prior_strength=40, target_profit_factor=0.7)
    pg_sql = (default_migrations_root() / "postgres" / "001_init.sql").read_text(encoding="utf-8")

    assert v1.digest() in pg_sql
    assert v2.digest() in pg_sql
    assert v1.digest() != v2.digest()


def test_policy_config_rejects_invalid_bounds_and_nonfinite() -> None:
    with pytest.raises(ValidationError):
        PolicyConfig(min_bid_cents=600, max_bid_cents=500)
    with pytest.raises(ValidationError):
        PolicyConfig(inventory_emergency_days=14, inventory_soft_days=14)
    with pytest.raises(ValidationError):
        PolicyConfig(target_profit_factor=math.nan)


def test_telemetry_and_operational_contracts_enforce_rules() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    cid = uuid4()
    sid = uuid4()

    # Valid literal search term with quotes, Unicode, and spaces
    row = HourlyTelemetryRow(
        snapshot_id=sid,
        hour_ts=now,
        campaign_id=cid,
        search_term=' "Pro" Running Shoe — 100% ',
        sku_id="SKU-001",
        cluster_id="running",
        impressions=100,
        clicks=10,
        orders=10,
        spend_cents=450,
        revenue_cents=2000,
    )
    assert row.search_term == ' "Pro" Running Shoe — 100% '

    # orders > clicks must fail
    with pytest.raises(ValidationError, match="orders"):
        HourlyTelemetryRow(
            snapshot_id=sid,
            hour_ts=now,
            campaign_id=cid,
            search_term="shoe",
            sku_id="SKU-001",
            cluster_id="running",
            impressions=100,
            clicks=5,
            orders=6,
            spend_cents=100,
            revenue_cents=500,
        )

    # Naive timestamp must fail
    with pytest.raises(ValidationError, match="UTC"):
        HourlyTelemetryRow(
            snapshot_id=sid,
            hour_ts=datetime(2026, 6, 1, 12, 0),
            campaign_id=cid,
            search_term="shoe",
            sku_id="SKU-001",
            cluster_id="running",
            impressions=10,
            clicks=1,
            orders=0,
            spend_cents=50,
            revenue_cents=0,
        )

    # Negative/zero price must fail
    with pytest.raises(ValidationError):
        SkuRecord.model_validate(
            {
                "sku_id": "SKU-BAD",
                "price_cents": 0,
                "cogs_cents": 100,
                "fulfillment_fee_cents": 50,
                "inventory_units": 10,
                "avg_daily_sales": Decimal("1.5"),
            }
        )

    with pytest.raises(ValidationError):
        OperationalSnapshotRow.model_validate(
            {
                "snapshot_id": sid,
                "sku_id": "SKU-001",
                "campaign_id": cid,
                "effective_hour_ts": now,
                "price_cents": -10,
                "cogs_cents": 0,
                "fulfillment_fee_cents": 0,
                "margin_fraction": 0.5,
                "inventory_units": 10,
                "avg_daily_sales": 1.0,
                "daily_budget_cents": 1000,
                "campaign_status": "active",
            }
        )

    with pytest.raises(ValidationError):
        EntityUniverseRow.model_validate(
            {
                "snapshot_id": sid,
                "campaign_id": cid,
                "search_term": "shoe",
                "sku_id": "SKU-001",
                "cluster_id": "running",
                "is_thin_data": True,
                "initial_bid_cents": 20.0,  # below [30, 150]
            }
        )

    with pytest.raises(ValidationError):
        CampaignRecord.model_validate(
            {
                "campaign_id": cid,
                "sku_id": "SKU-001",
                "daily_budget_cents": -1,
            }
        )


def test_canonical_checksums_are_order_independent() -> None:
    sid = uuid4()
    rid = uuid4()
    c1 = UUID("00000000-0000-0000-0000-000000000010")
    c2 = UUID("00000000-0000-0000-0000-000000000020")
    h1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    h2 = h1 + timedelta(hours=1)

    t1 = HourlyTelemetryRow(
        snapshot_id=sid,
        hour_ts=h1,
        campaign_id=c1,
        search_term="alpha",
        sku_id="S1",
        cluster_id="C1",
        impressions=10,
        clicks=2,
        orders=1,
        spend_cents=100,
        revenue_cents=500,
    )
    t2 = HourlyTelemetryRow(
        snapshot_id=sid,
        hour_ts=h2,
        campaign_id=c2,
        search_term="beta",
        sku_id="S2",
        cluster_id="C1",
        impressions=20,
        clicks=4,
        orders=2,
        spend_cents=200,
        revenue_cents=1000,
    )
    assert compute_telemetry_checksum([t1, t2]) == compute_telemetry_checksum([t2, t1])

    d1 = BidDecisionRow(
        run_id=rid,
        snapshot_id=sid,
        policy_version="v1",
        decision_hour=h1,
        campaign_id=c1,
        sku_id="S1",
        search_term="alpha",
        cluster_id="C1",
        is_dry_run=True,
        is_actionable=True,
        trailing_clicks=4,
        trailing_orders=1,
        cluster_cvr=0.1,
        prior_source="cluster",
        prior_alpha0=2.0,
        prior_beta0=18.0,
        posterior_alpha=3.0,
        posterior_beta=21.0,
        selected_cvr=0.125,
        pricing_mode="posterior_mean",
        aov_cents=2000.0,
        aov_source="trailing_observations",
        margin_fraction=0.4,
        target_profit_factor=0.8,
        expected_contribution_per_click_cents=100.0,
        previous_bid_cents=75.0,
        raw_bid_cents=80.0,
        inventory_before_cents=80.0,
        inventory_after_cents=80.0,
        budget_before_cents=80.0,
        budget_after_cents=80.0,
        delta_before_cents=80.0,
        delta_after_cents=80.0,
        bounds_before_cents=80.0,
        bounds_after_cents=80.0,
        pre_round_bid_cents=80.0,
        final_bid_cents=80,
        triggered_reasons=["OPTIMAL_REPRICE"],
        primary_reason="OPTIMAL_REPRICE",
    )
    d2 = d1.model_copy(update={"campaign_id": c2, "decision_hour": h2, "final_bid_cents": 85})
    assert compute_decision_checksum([d1, d2]) == compute_decision_checksum([d2, d1])


@pytest.mark.asyncio
async def test_repositories_require_explicit_open_and_enforce_row_count() -> None:
    settings = Settings()
    pg = PostgresRepository(settings)
    ch = ClickHouseRepository(settings)

    with pytest.raises(AdquantError) as pg_exc:
        await pg.get_policy("v1")
    assert pg_exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE

    with pytest.raises(AdquantError) as ch_exc:
        await ch.read_entity_universe_arrays(uuid4())
    assert ch_exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE

    with pytest.raises(AdquantError) as count_exc:
        await pg.complete_run(
            run_id=uuid4(),
            expected_row_count=100,
            actual_row_count=99,
            output_checksum="abc",
        )
    assert count_exc.value.code == ErrorCode.SNAPSHOT_INCOMPLETE


def test_clickhouse_repository_separate_clients_and_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_users: list[str] = []

    def fake_get_client(**kwargs: Any) -> MagicMock:
        created_users.append(str(kwargs["username"]))
        mock_client = MagicMock()
        mock_res = MagicMock()
        mock_res.result_rows = [[1]]
        mock_res.result_columns = [
            [str(uuid4())],
            ["term"],
            ["SKU-1"],
            ["cluster"],
            [1],
            [75.0],
        ]
        mock_client.query.return_value = mock_res
        return mock_client

    monkeypatch.setattr("adquant.db.clickhouse.clickhouse_connect.get_client", fake_get_client)

    settings = Settings()
    ch = ClickHouseRepository(settings)
    ch.open()
    assert created_users == [settings.ch_ingest_user, settings.ch_analytics_user]
    ch.close()


@pytest.mark.asyncio
async def test_clickhouse_array_reader_returns_float64_and_uint8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cid = uuid4()
    sid = uuid4()
    mock_client = MagicMock()
    mock_res = MagicMock()
    mock_res.result_columns = [
        [cid],
        ['"quoted" — term'],
        ["SKU-1"],
        ["cluster-a"],
        [1],
        [88.5],
    ]
    mock_client.query.return_value = mock_res

    monkeypatch.setattr(
        "adquant.db.clickhouse.clickhouse_connect.get_client",
        lambda **_: mock_client,
    )

    ch = ClickHouseRepository(Settings())
    ch.open()
    arrays = await ch.read_entity_universe_arrays(sid)
    assert arrays.campaign_ids == [cid]
    assert arrays.search_terms == ['"quoted" — term']
    assert arrays.is_thin_data.dtype == np.uint8
    assert arrays.initial_bid_cents.dtype == np.float64
    ch.close()


def test_migration_checksum_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mig_dir = tmp_path / "pg"
    mig_dir.mkdir()
    (mig_dir / "001_init.sql").write_text("SELECT 1;", encoding="utf-8")

    fake_cur = MagicMock()
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.fetchall.return_value = [("001_init.sql", "wrong-checksum")]

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value = fake_cur

    monkeypatch.setattr("adquant.db.migrate.psycopg.connect", lambda *_: fake_conn)

    with pytest.raises(AdquantError) as exc:
        apply_postgres_migrations(Settings(), mig_dir)
    assert exc.value.code == ErrorCode.INVALID_INPUT

    ch_dir = tmp_path / "ch"
    ch_dir.mkdir()
    (ch_dir / "001_init.sql").write_text("SELECT 1;", encoding="utf-8")

    fake_ch = MagicMock()
    fake_ch.query.return_value.result_rows = [("001_init.sql", "wrong-checksum")]
    monkeypatch.setattr(
        "adquant.db.migrate.clickhouse_connect.get_client", lambda **_: fake_ch
    )

    with pytest.raises(AdquantError) as ch_exc:
        apply_clickhouse_migrations(Settings(), ch_dir)
    assert ch_exc.value.code == ErrorCode.INVALID_INPUT


def test_api_health_endpoints_and_cli_migrate_help(monkeypatch: pytest.MonkeyPatch) -> None:
    async def noop_open(self: PostgresRepository) -> None:
        return None

    async def noop_close(self: PostgresRepository) -> None:
        return None

    async def pg_ping_fail(self: PostgresRepository) -> bool:
        return False

    async def ch_ping_ok(self: ClickHouseRepository) -> bool:
        return True

    monkeypatch.setattr(PostgresRepository, "open", noop_open)
    monkeypatch.setattr(PostgresRepository, "close", noop_close)
    monkeypatch.setattr(PostgresRepository, "ping_and_check_migrations", pg_ping_fail)
    monkeypatch.setattr(ClickHouseRepository, "open", lambda self: None)
    monkeypatch.setattr(ClickHouseRepository, "close", lambda self: None)
    monkeypatch.setattr(ClickHouseRepository, "ping_and_check_migrations", ch_ping_ok)

    with TestClient(create_app(Settings())) as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "alive"}

        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["postgres"] == "unavailable"
        assert "postgresql://" not in ready.text

    help_res = runner.invoke(
        cli_app, ["migrate", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"}
    )
    assert help_res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    assert "--target" in plain


@pytest.mark.asyncio
async def test_postgres_acquire_run_lock_idempotency_and_conflict() -> None:
    run_id = uuid4()
    snap_id = uuid4()
    start_ts = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    end_ts = start_ts + timedelta(hours=1)
    now = datetime.now(UTC)

    completed_row = {
        "run_id": run_id,
        "parent_run_id": None,
        "run_type": "bidding",
        "status": "completed",
        "policy_version": "v1",
        "snapshot_id": snap_id,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "random_seed": 42,
        "idempotency_key": "k1",
        "request_payload_hash": "hash-a",
        "reproducibility_manifest": {},
        "expected_row_count": 10,
        "actual_row_count": 10,
        "output_checksum": "chk",
        "error_code": None,
        "error_message": None,
        "created_at": now,
        "completed_at": now,
    }

    class FakeCursor:
        async def __aenter__(self) -> FakeCursor:
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

        async def execute(self, *_args: Any) -> None:
            return None

        async def fetchone(self) -> dict[str, Any]:
            return completed_row

    class FakeCtx:
        async def __aenter__(self) -> FakeCtx:
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

    class FakeConn:
        async def __aenter__(self) -> FakeConn:
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

        def transaction(self) -> FakeCtx:
            return FakeCtx()

        def cursor(self) -> FakeCursor:
            return FakeCursor()

    class FakePool:
        def connection(self) -> FakeConn:
            return FakeConn()

    pg = PostgresRepository(Settings())
    pg._pool = FakePool()  # type: ignore[assignment]

    hit, is_hit = await pg.acquire_run_lock(
        run_id=uuid4(),
        run_type="bidding",
        snapshot_id=snap_id,
        start_ts=start_ts,
        end_ts=end_ts,
        random_seed=42,
        request_payload_hash="hash-a",
        policy_version="v1",
        idempotency_key="k1",
    )
    assert is_hit is True
    assert hit.run_id == run_id

    with pytest.raises(AdquantError) as conflict_exc:
        await pg.acquire_run_lock(
            run_id=uuid4(),
            run_type="bidding",
            snapshot_id=snap_id,
            start_ts=start_ts,
            end_ts=end_ts,
            random_seed=42,
            request_payload_hash="hash-different",
            policy_version="v1",
            idempotency_key="k1",
        )
    assert conflict_exc.value.code == ErrorCode.EXECUTION_CONFLICT


def test_resolve_project_dir_falls_back_to_cwd_for_non_editable_installs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import adquant.config as cfg_mod

    fake_pkg = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages" / "adquant"
    fake_pkg.mkdir(parents=True)
    app_root = tmp_path / "app"
    (app_root / "migrations").mkdir(parents=True)
    (app_root / "examples").mkdir(parents=True)

    monkeypatch.setattr(cfg_mod, "__file__", str(fake_pkg / "config.py"))
    monkeypatch.chdir(app_root)

    assert resolve_project_dir("migrations") == app_root / "migrations"
    assert resolve_project_dir("examples") == app_root / "examples"


def test_apply_postgres_migrations_fails_loudly_when_default_dir_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_root = tmp_path / "empty_migrations"
    (empty_root / "postgres").mkdir(parents=True)
    monkeypatch.setattr("adquant.db.migrate.default_migrations_root", lambda: empty_root)

    with pytest.raises(AdquantError) as exc:
        apply_postgres_migrations(Settings())
    assert exc.value.code == ErrorCode.NOT_FOUND


def test_apply_postgres_migrations_grants_runtime_app_privileges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mig_dir = tmp_path / "pg"
    mig_dir.mkdir()
    (mig_dir / "001_init.sql").write_text("SELECT 1;", encoding="utf-8")

    executed_sql: list[object] = []
    fake_cur = MagicMock()
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.fetchall.return_value = []
    fake_cur.execute.side_effect = lambda sql, *args: executed_sql.append(sql)

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value = fake_cur
    monkeypatch.setattr("adquant.db.migrate.psycopg.connect", lambda *_: fake_conn)

    res = apply_postgres_migrations(Settings(), mig_dir)
    assert res.applied == ["001_init.sql"]
    assert any("GRANT SELECT, INSERT, UPDATE, DELETE" in str(stmt) for stmt in executed_sql)
