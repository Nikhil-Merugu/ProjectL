from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

from adquant.bidding.engine import BiddingRunRequest, run_bidding
from adquant.config import get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.migrate import apply_all_migrations
from adquant.db.postgres import PostgresRepository
from adquant.simulator.generator import seed_dataset

pytestmark = pytest.mark.skipif(
    os.getenv("ADQUANT_RUN_INTEGRATION_TESTS") != "1",
    reason="Set ADQUANT_RUN_INTEGRATION_TESTS=1 with running Docker services to execute DB tests",
)


@pytest.mark.asyncio
async def test_phase5_real_database_audited_execution() -> None:
    settings = get_settings()
    apply_all_migrations(settings)
    seed_res = await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=True)

    hour = datetime(2026, 6, 3, 15, 0, tzinfo=UTC)
    req = BiddingRunRequest(
        decision_hour=hour,
        policy_version="v1",
        snapshot_id=seed_res.snapshot_id,
        random_seed=42,
        idempotency_key=f"phase5-{seed_res.snapshot_id}",
    )
    res1 = await run_bidding(req, settings=settings)
    assert res1.entities_evaluated == 60
    assert res1.decisions_persisted == 60

    # Idempotent retry
    res2 = await run_bidding(req, settings=settings)
    assert res2.idempotent_replay is True
    assert res2.run_id == res1.run_id
    assert res2.decision_checksum == res1.decision_checksum

    pg = PostgresRepository(settings)
    ch = ClickHouseRepository(settings)
    await pg.open()
    ch.open()
    try:
        run_rec = await pg.get_run(res1.run_id)
        assert run_rec.status == "completed"
        assert run_rec.actual_row_count == 60
        rows = await ch.read_bid_decisions(res1.run_id)
        assert len(rows) == 60
    finally:
        ch.close()
        await pg.close()
