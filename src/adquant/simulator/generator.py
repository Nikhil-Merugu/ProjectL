from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from adquant.config import Settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import (
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    SnapshotShockRow,
)
from adquant.db.postgres import PostgresRepository
from adquant.simulator.entities import EntityGenerationPlan, build_entity_universe
from adquant.simulator.profiles import ProfileName, derive_snapshot_id, get_profile
from adquant.simulator.sealer import (
    compute_combined_snapshot_checksum,
    prepare_snapshot_slot,
    seal_seeded_snapshot,
    verify_default_policies,
)
from adquant.simulator.shocks import (
    ShockSchedule,
    build_shock_schedule,
    iter_operational_snapshot_batches,
)
from adquant.simulator.telemetry import iter_sparse_telemetry_batches


@dataclass(frozen=True, slots=True)
class SeedResult:
    snapshot_id: UUID
    profile: ProfileName
    root_seed: int
    warmup_start_ts: str
    eval_start_ts: str
    eval_end_ts: str
    sku_count: int
    campaign_count: int
    entity_count: int
    thin_entity_count: int
    operational_row_count: int
    telemetry_row_count: int
    shock_count: int
    checksum: str


@dataclass(frozen=True, slots=True)
class InMemorySnapshotArtifacts:
    snapshot_id: UUID
    plan: EntityGenerationPlan
    schedule: ShockSchedule
    operational_rows: list[OperationalSnapshotRow]
    telemetry_rows: list[HourlyTelemetryRow]
    shock_rows: list[SnapshotShockRow]
    checksum: str


def generate_in_memory_snapshot(
    profile_name: ProfileName = "tiny",
    root_seed: int = 42,
) -> InMemorySnapshotArtifacts:
    """Generate a complete small snapshot in memory for deterministic unit verification."""
    profile = get_profile(profile_name)
    snapshot_id = derive_snapshot_id(profile.name, root_seed)
    plan = build_entity_universe(profile, snapshot_id, root_seed)
    schedule = build_shock_schedule(profile, plan, root_seed)

    eu_hash = hashlib.sha256()
    for eu_row in plan.entity_rows:
        eu_hash.update(
            (
                f"{eu_row.campaign_id}|{eu_row.search_term}|{eu_row.sku_id}|"
                f"{eu_row.cluster_id}|{int(eu_row.is_thin_data)}|"
                f"{eu_row.initial_bid_cents:.4f}\n"
            ).encode()
        )

    op_rows: list[OperationalSnapshotRow] = []
    op_hash = hashlib.sha256()
    for op_chunk in iter_operational_snapshot_batches(profile, plan, schedule):
        for op_row in op_chunk:
            op_rows.append(op_row)
            op_hash.update(
                (
                    f"{op_row.sku_id}|{op_row.campaign_id}|"
                    f"{op_row.effective_hour_ts.isoformat()}|{op_row.price_cents}|"
                    f"{op_row.inventory_units}|{op_row.daily_budget_cents}\n"
                ).encode()
            )

    tel_rows: list[HourlyTelemetryRow] = []
    tel_hash = hashlib.sha256()
    for tel_chunk in iter_sparse_telemetry_batches(profile, plan, schedule, root_seed):
        for tel_row in tel_chunk:
            tel_rows.append(tel_row)
            tel_hash.update(
                (
                    f"{tel_row.campaign_id}|{tel_row.search_term}|"
                    f"{tel_row.hour_ts.isoformat()}|{tel_row.impressions}|"
                    f"{tel_row.clicks}|{tel_row.orders}|"
                    f"{tel_row.spend_cents}|{tel_row.revenue_cents}\n"
                ).encode()
            )

    shock_rows = [
        SnapshotShockRow(
            snapshot_id=snapshot_id,
            shock_type=s.shock_type,
            target_id=s.target_id,
            shock_hour_ts=s.shock_hour_ts,
            before_value=s.before_value,
            after_value=s.after_value,
            notes=s.notes,
        )
        for s in schedule.recorded_shocks
    ]
    combined = compute_combined_snapshot_checksum(
        entity_checksum=eu_hash.hexdigest(),
        operational_checksum=op_hash.hexdigest(),
        telemetry_checksum=tel_hash.hexdigest(),
    )
    return InMemorySnapshotArtifacts(
        snapshot_id=snapshot_id,
        plan=plan,
        schedule=schedule,
        operational_rows=op_rows,
        telemetry_rows=tel_rows,
        shock_rows=shock_rows,
        checksum=combined,
    )


async def seed_dataset(
    settings: Settings,
    *,
    profile_name: ProfileName = "demo",
    root_seed: int = 42,
    replace: bool = False,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> SeedResult:
    """Generate, stream, verify, and seal a deterministic synthetic snapshot."""
    profile = get_profile(profile_name)
    snapshot_id = derive_snapshot_id(profile.name, root_seed)

    pg_resolved, ch_resolved, owns_pg, owns_ch = resolve_pg_ch(
        settings, pg_repo=pg_repo, ch_repo=ch_repo
    )
    if owns_pg:
        await pg_resolved.open()
    if owns_ch:
        ch_resolved.open()

    try:
        await verify_default_policies(pg_resolved)
        await prepare_snapshot_slot(
            settings=settings,
            pg_repo=pg_resolved,
            ch_repo=ch_resolved,
            snapshot_id=snapshot_id,
            profile=profile,
            root_seed=root_seed,
            replace=replace,
        )

        plan = build_entity_universe(profile, snapshot_id, root_seed)
        schedule = build_shock_schedule(profile, plan, root_seed)

        await pg_resolved.upsert_skus(plan.skus)
        await pg_resolved.upsert_campaigns(plan.campaigns)

        eu_ver = await ch_resolved.insert_entity_universe(snapshot_id, plan.entity_rows)
        op_ver = await ch_resolved.stream_operational_snapshots(
            snapshot_id,
            iter_operational_snapshot_batches(
                profile, plan, schedule, batch_size=settings.ch_batch_size
            ),
        )
        tel_ver = await ch_resolved.stream_hourly_telemetry(
            snapshot_id,
            iter_sparse_telemetry_batches(
                profile, plan, schedule, root_seed, batch_size=settings.ch_batch_size
            ),
        )

        shock_rows = [
            SnapshotShockRow(
                snapshot_id=snapshot_id,
                shock_type=s.shock_type,
                target_id=s.target_id,
                shock_hour_ts=s.shock_hour_ts,
                before_value=s.before_value,
                after_value=s.after_value,
                notes=s.notes,
            )
            for s in schedule.recorded_shocks
        ]
        shock_ver = await ch_resolved.insert_snapshot_shocks(snapshot_id, shock_rows)

        combined_checksum = compute_combined_snapshot_checksum(
            entity_checksum=eu_ver.checksum,
            operational_checksum=op_ver.checksum,
            telemetry_checksum=tel_ver.checksum,
        )
        manifest: dict[str, Any] = {
            "profile": profile.name,
            "root_seed": root_seed,
            "skus": len(plan.skus),
            "campaigns": len(plan.campaigns),
            "campaign_names": {
                str(c.campaign_id): f"{c.sku_id} ({str(c.campaign_id)[:8]})"
                for c in plan.campaigns
            },
            "entities": len(plan.entity_rows),
            "thin_entities": profile.thin_entity_count,
            "operational_rows": op_ver.verified_rows,
            "telemetry_rows": tel_ver.verified_rows,
            "entity_checksum": eu_ver.checksum,
            "operational_checksum": op_ver.checksum,
            "telemetry_checksum": tel_ver.checksum,
            "shocks": schedule.to_manifest(),
        }
        await seal_seeded_snapshot(
            pg_repo=pg_resolved,
            snapshot_id=snapshot_id,
            entity_count=eu_ver.verified_rows,
            telemetry_row_count=tel_ver.verified_rows,
            combined_checksum=combined_checksum,
            manifest_json=manifest,
        )

        return SeedResult(
            snapshot_id=snapshot_id,
            profile=profile.name,
            root_seed=root_seed,
            warmup_start_ts=profile.warmup_start_ts.isoformat(),
            eval_start_ts=profile.eval_start_ts.isoformat(),
            eval_end_ts=profile.eval_end_ts.isoformat(),
            sku_count=len(plan.skus),
            campaign_count=len(plan.campaigns),
            entity_count=eu_ver.verified_rows,
            thin_entity_count=profile.thin_entity_count,
            operational_row_count=op_ver.verified_rows,
            telemetry_row_count=tel_ver.verified_rows,
            shock_count=shock_ver.verified_rows,
            checksum=combined_checksum,
        )
    finally:
        if owns_ch:
            ch_resolved.close()
        if owns_pg:
            await pg_resolved.close()
