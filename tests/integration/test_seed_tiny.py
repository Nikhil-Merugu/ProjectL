from __future__ import annotations

import os

import pytest

from adquant.config import get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.migrate import apply_all_migrations
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.simulator.generator import seed_dataset

pytestmark = pytest.mark.skipif(
    os.getenv("ADQUANT_RUN_INTEGRATION_TESTS") != "1",
    reason="Set ADQUANT_RUN_INTEGRATION_TESTS=1 with running Docker services to execute DB tests",
)


@pytest.mark.asyncio
async def test_seed_tiny_profile_idempotent_and_repeatable() -> None:
    settings = get_settings()
    apply_all_migrations(settings)

    res1 = await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=True)
    assert res1.sku_count == 3
    assert res1.campaign_count == 6
    assert res1.entity_count == 60
    assert res1.thin_entity_count == 42

    # Second run without --replace must fail explicitly
    with pytest.raises(AdquantError) as exc:
        await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=False)
    assert exc.value.code == ErrorCode.EXECUTION_CONFLICT

    # Replace rerun must yield identical checksum and counts
    res2 = await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=True)
    assert res2.snapshot_id == res1.snapshot_id
    assert res2.checksum == res1.checksum
    assert res2.telemetry_row_count == res1.telemetry_row_count

    pg = PostgresRepository(settings)
    ch = ClickHouseRepository(settings)
    await pg.open()
    ch.open()
    try:
        snap = await pg.verify_snapshot_sealed(res2.snapshot_id)
        assert snap.checksum == res2.checksum
        shocks = await ch.read_snapshot_shocks(res2.snapshot_id)
        assert len(shocks) == res2.shock_count
    finally:
        ch.close()
        await pg.close()
