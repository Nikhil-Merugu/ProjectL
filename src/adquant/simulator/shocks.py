from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from adquant.db.models import OperationalSnapshotRow
from adquant.simulator.entities import EntityGenerationPlan
from adquant.simulator.profiles import DatasetProfile, make_pcg64_rng


def diurnal_traffic_multiplier(utc_hour: int) -> float:
    """Smooth intraday traffic curve peaking at 16:00 UTC and troughing at 04:00 UTC."""
    phase = 2.0 * math.pi * ((utc_hour - 16) / 24.0)
    return 1.05 + 0.60 * math.cos(phase)


def diurnal_cvr_multiplier(utc_hour: int) -> float:
    """Intraday CVR seasonality curve peaking at 18:00 UTC and troughing at 06:00 UTC."""
    phase = 2.0 * math.pi * ((utc_hour - 18) / 24.0)
    return 1.0 + 0.18 * math.cos(phase)


@dataclass(frozen=True, slots=True)
class RecordedShock:
    shock_type: str
    target_id: str
    shock_hour_ts: datetime
    before_value: float
    after_value: float
    notes: str

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "shock_type": self.shock_type,
            "target_id": self.target_id,
            "shock_hour_ts": self.shock_hour_ts.isoformat(),
            "before_value": self.before_value,
            "after_value": self.after_value,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class ShockSchedule:
    inventory_shocks_by_sku: dict[str, list[tuple[datetime, int, float]]]
    cpc_multipliers: dict[tuple[UUID, datetime], tuple[float, float]]
    recorded_shocks: list[RecordedShock]

    def get_inventory_at(self, sku_id: str, initial_units: int, hour_ts: datetime) -> int:
        events = self.inventory_shocks_by_sku.get(sku_id)
        if not events:
            return initial_units
        units = initial_units
        for event_ts, new_units, _ in events:
            if hour_ts >= event_ts:
                units = new_units
        return units

    def get_cpc_and_traffic_boost(
        self, campaign_id: UUID, hour_ts: datetime
    ) -> tuple[float, float]:
        return self.cpc_multipliers.get((campaign_id, hour_ts), (1.0, 1.0))

    def to_manifest(self) -> list[dict[str, Any]]:
        return [s.to_manifest_dict() for s in self.recorded_shocks]


def build_shock_schedule(
    profile: DatasetProfile,
    plan: EntityGenerationPlan,
    root_seed: int,
) -> ShockSchedule:
    """Construct deterministic inventory and CPC/spend shock schedules within eval span."""
    rng = make_pcg64_rng(root_seed, "shocks", profile.name, str(plan.snapshot_id))

    inventory_shocks_by_sku: dict[str, list[tuple[datetime, int, float]]] = {}
    recorded_shocks: list[RecordedShock] = []

    shocked_sku_indices = rng.choice(
        profile.skus, size=profile.inventory_shock_skus, replace=False
    )
    eval_hours = profile.eval_days * 24

    for offset_idx, sku_idx_np in enumerate(sorted(int(x) for x in shocked_sku_indices)):
        sku = plan.skus[sku_idx_np]
        avg_sales = max(float(sku.avg_daily_sales), 0.1)
        initial_cover = sku.inventory_units / avg_sales

        # Soft throttle drop (< 14 days cover) early in eval window
        soft_offset_hours = min(12 + offset_idx * 8, max(eval_hours // 3, 1))
        soft_ts = profile.eval_start_ts + timedelta(hours=soft_offset_hours)
        soft_target_cover = 8.0
        soft_units = max(1, round(avg_sales * soft_target_cover))
        soft_actual_cover = soft_units / avg_sales

        # Emergency drop (< 3 days cover) later in eval window
        emerg_offset_hours = min(
            max(eval_hours // 2, soft_offset_hours + 12) + offset_idx * 6,
            eval_hours - 6,
        )
        emerg_ts = profile.eval_start_ts + timedelta(hours=emerg_offset_hours)
        emerg_target_cover = 1.5
        emerg_units = max(0, round(avg_sales * emerg_target_cover))
        emerg_actual_cover = emerg_units / avg_sales

        inventory_shocks_by_sku[sku.sku_id] = [
            (soft_ts, soft_units, soft_actual_cover),
            (emerg_ts, emerg_units, emerg_actual_cover),
        ]
        recorded_shocks.append(
            RecordedShock(
                shock_type="inventory_soft_drop",
                target_id=sku.sku_id,
                shock_hour_ts=soft_ts,
                before_value=round(initial_cover, 4),
                after_value=round(soft_actual_cover, 4),
                notes=(
                    f"Inventory dropped from {sku.inventory_units} to {soft_units} "
                    "units (<14d cover)"
                ),
            )
        )
        recorded_shocks.append(
            RecordedShock(
                shock_type="inventory_emergency_drop",
                target_id=sku.sku_id,
                shock_hour_ts=emerg_ts,
                before_value=round(soft_actual_cover, 4),
                after_value=round(emerg_actual_cover, 4),
                notes=f"Inventory dropped from {soft_units} to {emerg_units} units (<3d emergency)",
            )
        )

    # CPC / spend shocks placed in peak afternoon UTC hours (14..18) so 14-day baseline has signal
    cpc_multipliers: dict[tuple[UUID, datetime], tuple[float, float]] = {}
    used_pairs: set[tuple[UUID, datetime]] = set()
    for idx in range(profile.cpc_shock_events):
        camp = plan.campaigns[idx % profile.campaigns]
        day_offset = int(rng.integers(0, profile.eval_days))
        utc_hr = int(rng.integers(14, 19))
        shock_ts = profile.eval_start_ts + timedelta(days=day_offset, hours=utc_hr)
        while (camp.campaign_id, shock_ts) in used_pairs:
            shock_ts = shock_ts + timedelta(hours=1)
        used_pairs.add((camp.campaign_id, shock_ts))

        cpc_mult = 5.0
        traffic_mult = 2.5
        cpc_multipliers[(camp.campaign_id, shock_ts)] = (cpc_mult, traffic_mult)
        recorded_shocks.append(
            RecordedShock(
                shock_type="cpc_spike",
                target_id=str(camp.campaign_id),
                shock_hour_ts=shock_ts,
                before_value=1.0,
                after_value=cpc_mult,
                notes=f"CPC multiplied by {cpc_mult}x and traffic by {traffic_mult}x",
            )
        )

    return ShockSchedule(
        inventory_shocks_by_sku=inventory_shocks_by_sku,
        cpc_multipliers=cpc_multipliers,
        recorded_shocks=recorded_shocks,
    )


def iter_operational_snapshot_batches(
    profile: DatasetProfile,
    plan: EntityGenerationPlan,
    schedule: ShockSchedule,
    batch_size: int = 50_000,
) -> Iterator[list[OperationalSnapshotRow]]:
    """Yield bounded batches of hourly operational snapshots across warm-up and eval hours."""
    sku_by_id = {sku.sku_id: sku for sku in plan.skus}
    batch: list[OperationalSnapshotRow] = []

    for hour_idx in range(profile.total_hours):
        hour_ts = profile.warmup_start_ts + timedelta(hours=hour_idx)
        for camp in plan.campaigns:
            sku = sku_by_id[camp.sku_id]
            inv_units = schedule.get_inventory_at(sku.sku_id, sku.inventory_units, hour_ts)
            margin_fraction = (
                sku.price_cents - sku.cogs_cents - sku.fulfillment_fee_cents
            ) / float(sku.price_cents)
            batch.append(
                OperationalSnapshotRow(
                    snapshot_id=plan.snapshot_id,
                    sku_id=sku.sku_id,
                    campaign_id=camp.campaign_id,
                    effective_hour_ts=hour_ts,
                    price_cents=sku.price_cents,
                    cogs_cents=sku.cogs_cents,
                    fulfillment_fee_cents=sku.fulfillment_fee_cents,
                    margin_fraction=margin_fraction,
                    inventory_units=inv_units,
                    avg_daily_sales=float(sku.avg_daily_sales),
                    daily_budget_cents=camp.daily_budget_cents,
                    campaign_status=camp.status,
                )
            )
            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch
