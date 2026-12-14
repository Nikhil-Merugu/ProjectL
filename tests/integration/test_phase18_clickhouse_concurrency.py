from __future__ import annotations

import asyncio
import os

import pytest

from adquant.config import get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.migrate import apply_all_migrations
from adquant.simulator.generator import seed_dataset

pytestmark = pytest.mark.skipif(
    os.getenv("ADQUANT_RUN_INTEGRATION_TESTS") != "1",
    reason="Set ADQUANT_RUN_INTEGRATION_TESTS=1 with running Docker services to execute DB tests",
)


@pytest.mark.asyncio
async def test_clickhouse_repository_10_parallel_queries_thread_safe() -> None:
    settings = get_settings()
    apply_all_migrations(settings)
    seed_res = await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=True)

    ch = ClickHouseRepository(settings)
    ch.open()
    try:
        results = await asyncio.gather(
            *(ch.read_entity_universe_arrays(seed_res.snapshot_id) for _ in range(10))
        )
        assert len(results) == 10
        for res in results:
            assert len(res.campaign_ids) == 60
            assert res.search_terms == results[0].search_terms
    finally:
        ch.close()
