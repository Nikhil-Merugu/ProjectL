from __future__ import annotations

import os

import pytest

from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.models import DryRunRequest
from adquant.config import get_settings
from adquant.db.migrate import apply_all_migrations
from adquant.simulator.generator import seed_dataset

pytestmark = pytest.mark.skipif(
    os.getenv("ADQUANT_RUN_INTEGRATION_TESTS") != "1",
    reason="Set ADQUANT_RUN_INTEGRATION_TESTS=1 with running Docker services to execute DB tests",
)


@pytest.mark.asyncio
async def test_phase6_real_database_replay_and_comparison() -> None:
    settings = get_settings()
    apply_all_migrations(settings)
    seed_res = await seed_dataset(settings, profile_name="tiny", root_seed=42, replace=True)

    rep_same = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v1",
            snapshot_id=seed_res.snapshot_id,
        ),
        settings=settings,
    )
    assert rep_same.decision_count == 60 * 168
    assert rep_same.changed_decision_count == 0

    rep_diff = await run_dry_run(
        DryRunRequest(
            baseline_policy_version="v1",
            candidate_policy_version="v2",
            snapshot_id=seed_res.snapshot_id,
        ),
        settings=settings,
    )
    assert rep_diff.changed_decision_count > 0
    assert rep_diff.projection_status == "unavailable"

    compared = await compare_existing_dry_runs(
        rep_diff.baseline_run_id, rep_diff.candidate_run_id, settings=settings
    )
    assert compared.canonical_digest == rep_diff.canonical_digest
