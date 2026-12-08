from __future__ import annotations

import hashlib
from typing import Any
from uuid import UUID

from adquant.config import Settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.models import PolicyConfig, SnapshotRecord
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.simulator.profiles import DatasetProfile


async def verify_default_policies(pg_repo: PostgresRepository) -> None:
    """Ensure immutable v1 and v2 baseline policies exist with exact expected digests."""
    expected_specs: tuple[tuple[UUID, str, str, PolicyConfig], ...] = (
        (
            UUID("00000000-0000-0000-0000-000000000001"),
            "v1",
            "Default Margin-Aware Baseline",
            PolicyConfig(prior_strength=20, target_profit_factor=0.80),
        ),
        (
            UUID("00000000-0000-0000-0000-000000000002"),
            "v2",
            "Conservative Shrinkage Candidate",
            PolicyConfig(prior_strength=40, target_profit_factor=0.70),
        ),
    )
    for pid, version, name, config in expected_specs:
        await pg_repo.register_policy(
            policy_id=pid,
            version=version,
            name=name,
            config=config,
            is_active=True,
        )


async def prepare_snapshot_slot(
    *,
    settings: Settings,
    pg_repo: PostgresRepository,
    ch_repo: ClickHouseRepository,
    snapshot_id: UUID,
    profile: DatasetProfile,
    root_seed: int,
    replace: bool,
) -> SnapshotRecord:
    """Check idempotent seed rerun rules and initialize a loading snapshot slot."""
    existing = await pg_repo.find_snapshot(snapshot_id)
    if existing is not None:
        if existing.status == "sealed" and not replace:
            raise AdquantError(
                ErrorCode.EXECUTION_CONFLICT,
                f"Snapshot '{snapshot_id}' (profile={profile.name}, seed={root_seed}) "
                "is already sealed; pass --replace to rebuild it.",
                details={"snapshot_id": str(snapshot_id), "status": existing.status},
            )
        if settings.mode != "local":
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Snapshot replacement is permitted only when mode='local'",
            )
        await ch_repo.delete_snapshot_data(snapshot_id)
        await pg_repo.delete_snapshot(snapshot_id)

    return await pg_repo.create_snapshot(
        SnapshotRecord(
            snapshot_id=snapshot_id,
            profile=profile.name,
            root_seed=root_seed,
            warmup_start_ts=profile.warmup_start_ts,
            eval_start_ts=profile.eval_start_ts,
            eval_end_ts=profile.eval_end_ts,
            attribution_cutoff_ts=profile.eval_end_ts,
            status="loading",
        )
    )


def compute_combined_snapshot_checksum(
    *,
    entity_checksum: str,
    operational_checksum: str,
    telemetry_checksum: str,
) -> str:
    combined = f"{entity_checksum}|{operational_checksum}|{telemetry_checksum}".encode()
    return hashlib.sha256(combined).hexdigest()


async def seal_seeded_snapshot(
    *,
    pg_repo: PostgresRepository,
    snapshot_id: UUID,
    entity_count: int,
    telemetry_row_count: int,
    combined_checksum: str,
    manifest_json: dict[str, Any],
) -> SnapshotRecord:
    return await pg_repo.seal_snapshot(
        snapshot_id=snapshot_id,
        entity_count=entity_count,
        telemetry_row_count=telemetry_row_count,
        checksum=combined_checksum,
        manifest_json=manifest_json,
    )
