from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta

import numpy as np

from adquant.db.models import HourlyTelemetryRow
from adquant.simulator.entities import EntityGenerationPlan
from adquant.simulator.profiles import DatasetProfile, make_pcg64_rng
from adquant.simulator.shocks import (
    ShockSchedule,
    diurnal_cvr_multiplier,
    diurnal_traffic_multiplier,
)


def iter_sparse_telemetry_batches(
    profile: DatasetProfile,
    plan: EntityGenerationPlan,
    schedule: ShockSchedule,
    root_seed: int,
    batch_size: int = 50_000,
) -> Iterator[list[HourlyTelemetryRow]]:
    """Stream sparse hourly telemetry in bounded chunks.

    Guarantees:
    - Bernoulli-consistent orders (0 <= orders <= clicks).
    - Strict thin-data lifetime click cap (< 10 across every 30-day window).
    - Sparse emission (only hours with non-zero activity are emitted).
    """
    rng = make_pcg64_rng(root_seed, "telemetry", profile.name, str(plan.snapshot_id))

    n_entities = len(plan.entity_rows)
    total_hours = profile.total_hours
    sku_prices = np.array([s.price_cents for s in plan.skus], dtype=np.int64)
    entity_prices = sku_prices[plan.entity_sku_indices]

    thin_mask = plan.thin_lifetime_click_caps >= 0
    non_thin_mask = ~thin_mask

    # Pre-schedule exact click allocations for thin-data entities across simulation hours
    thin_click_schedule: dict[int, list[tuple[int, int]]] = {}
    thin_indices = np.flatnonzero(thin_mask)
    for ent_idx_np in thin_indices:
        ent_idx = int(ent_idx_np)
        cap = int(plan.thin_lifetime_click_caps[ent_idx])
        if cap <= 0:
            continue
        chosen_hours = rng.integers(0, total_hours, size=cap)
        counts_by_hr: dict[int, int] = {}
        for hr in chosen_hours:
            h_int = int(hr)
            counts_by_hr[h_int] = counts_by_hr.get(h_int, 0) + 1
        for h_int, clk_cnt in counts_by_hr.items():
            thin_click_schedule.setdefault(h_int, []).append((ent_idx, clk_cnt))

    batch: list[HourlyTelemetryRow] = []
    campaigns = plan.campaigns
    entities = plan.entity_rows

    for hour_idx in range(total_hours):
        hour_ts = profile.warmup_start_ts + timedelta(hours=hour_idx)
        utc_hr = hour_ts.hour
        traffic_mult = diurnal_traffic_multiplier(utc_hr)
        cvr_mult = diurnal_cvr_multiplier(utc_hr)

        # Campaign-level CPC and traffic shock multipliers for this hour
        camp_cpc_boost = np.ones(len(campaigns), dtype=np.float64)
        camp_traffic_boost = np.ones(len(campaigns), dtype=np.float64)
        for c_idx, camp in enumerate(campaigns):
            c_mult, t_mult = schedule.get_cpc_and_traffic_boost(camp.campaign_id, hour_ts)
            camp_cpc_boost[c_idx] = c_mult
            camp_traffic_boost[c_idx] = t_mult

        ent_cpc_boost = camp_cpc_boost[plan.entity_campaign_indices]
        ent_traffic_boost = camp_traffic_boost[plan.entity_campaign_indices]

        impressions = np.zeros(n_entities, dtype=np.int64)
        clicks = np.zeros(n_entities, dtype=np.int64)

        # Non-thin entities draw diurnal impressions and binomial clicks
        if np.any(non_thin_mask):
            lam_non_thin = (
                plan.entity_base_impressions[non_thin_mask]
                * traffic_mult
                * ent_traffic_boost[non_thin_mask]
            )
            imp_nt = rng.poisson(lam_non_thin)
            impressions[non_thin_mask] = imp_nt
            clicks[non_thin_mask] = rng.binomial(imp_nt, plan.entity_base_ctr[non_thin_mask])

        # Thin-data entities get sparse impressions plus pre-scheduled bounded clicks
        if np.any(thin_mask):
            lam_thin = 0.08 * traffic_mult * ent_traffic_boost[thin_mask]
            impressions[thin_mask] = rng.poisson(lam_thin)

        for ent_idx, clk_cnt in thin_click_schedule.get(hour_idx, ()):
            clicks[ent_idx] = clk_cnt
            if impressions[ent_idx] < clk_cnt:
                impressions[ent_idx] = clk_cnt + int(rng.integers(1, 6))

        active_indices = np.flatnonzero((impressions > 0) | (clicks > 0))
        if active_indices.size == 0:
            continue

        active_clicks = clicks[active_indices]
        active_cvr = np.clip(plan.entity_base_cvr[active_indices] * cvr_mult, 0.001, 0.99)
        active_orders = rng.binomial(active_clicks, active_cvr)

        cpc_jitter = rng.uniform(0.92, 1.08, size=active_indices.size)
        raw_spend = np.rint(
            active_clicks * plan.entity_base_cpc_cents[active_indices]
            * ent_cpc_boost[active_indices]
            * cpc_jitter
        ).astype(np.int64)
        active_spend = np.where(active_clicks > 0, np.maximum(active_clicks, raw_spend), 0)
        active_revenue = active_orders * entity_prices[active_indices]

        for pos, ent_idx_np in enumerate(active_indices):
            ent = entities[int(ent_idx_np)]
            batch.append(
                HourlyTelemetryRow(
                    snapshot_id=plan.snapshot_id,
                    hour_ts=hour_ts,
                    campaign_id=ent.campaign_id,
                    search_term=ent.search_term,
                    sku_id=ent.sku_id,
                    cluster_id=ent.cluster_id,
                    impressions=int(impressions[int(ent_idx_np)]),
                    clicks=int(active_clicks[pos]),
                    orders=int(active_orders[pos]),
                    spend_cents=int(active_spend[pos]),
                    revenue_cents=int(active_revenue[pos]),
                )
            )
            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch
