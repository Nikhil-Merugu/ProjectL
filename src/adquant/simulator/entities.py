from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

import numpy as np

from adquant.db.models import CampaignRecord, EntityUniverseRow, SkuRecord
from adquant.simulator.profiles import DatasetProfile, derive_uuid, make_pcg64_rng

_CLUSTERS: tuple[str, ...] = ("brand", "core", "long_tail")

_LITERAL_EDGE_CASE_TERMS: tuple[str, ...] = (
    ' "Pro" Wireless Earbuds — 100% ',
    "Wireless Earbuds Pro",
    "wireless earbuds pro",
    ' café grinder "stainless" 300g ',
    "USB-C Hub — 4K@60Hz",
    "  ergonomic mouse pad XL  ",
)

_BASE_NOUNS: tuple[str, ...] = (
    "wireless earbuds",
    "running shoes",
    "coffee grinder",
    "standing desk",
    "mechanical keyboard",
    "yoga mat",
    "air purifier",
    "water bottle",
    "backpack",
    "desk lamp",
    "bluetooth speaker",
    "blender",
    "phone mount",
    "webcam",
    "monitor arm",
)

_MODIFIERS: tuple[str, ...] = (
    "pro",
    "compact",
    "heavy duty",
    "portable",
    "stainless",
    "ergonomic",
    "waterproof",
    "lightweight",
    "premium",
    "travel",
    "silent",
    "rechargeable",
    "adjustable",
    "foldable",
    "insulated",
    "magnetic",
    "fast charging",
    "organic",
    "matte black",
    "ultra",
)


@dataclass(frozen=True, slots=True)
class EntityGenerationPlan:
    snapshot_id: UUID
    skus: list[SkuRecord]
    campaigns: list[CampaignRecord]
    entity_rows: list[EntityUniverseRow]
    entity_sku_indices: np.ndarray
    entity_campaign_indices: np.ndarray
    entity_base_impressions: np.ndarray
    entity_base_ctr: np.ndarray
    entity_base_cvr: np.ndarray
    entity_base_cpc_cents: np.ndarray
    thin_lifetime_click_caps: np.ndarray


def build_entity_universe(
    profile: DatasetProfile,
    snapshot_id: UUID,
    root_seed: int,
) -> EntityGenerationPlan:
    """Build deterministic SKUs, campaigns, sorted literal entities, and thin-data caps."""
    rng = make_pcg64_rng(root_seed, "entities", profile.name, str(snapshot_id))

    skus: list[SkuRecord] = []
    for idx in range(profile.skus):
        sku_id = f"SKU-{idx + 1:03d}"
        price_cents = int(rng.integers(1999, 7999))
        cogs_cents = round(price_cents * float(rng.uniform(0.30, 0.45)))
        fulfillment_fee_cents = round(price_cents * float(rng.uniform(0.12, 0.18)))
        avg_daily_sales = Decimal(f"{float(rng.uniform(8.0, 24.0)):.2f}")
        initial_cover_days = float(rng.uniform(22.0, 35.0))
        inventory_units = round(float(avg_daily_sales) * initial_cover_days)
        skus.append(
            SkuRecord(
                sku_id=sku_id,
                price_cents=price_cents,
                cogs_cents=cogs_cents,
                fulfillment_fee_cents=fulfillment_fee_cents,
                inventory_units=inventory_units,
                avg_daily_sales=avg_daily_sales,
            )
        )

    campaigns: list[CampaignRecord] = []
    campaign_to_sku_idx: list[int] = []
    for idx in range(profile.campaigns):
        sku_idx = idx % profile.skus
        cid = derive_uuid(f"adquant.campaign.{snapshot_id}.{idx:04d}")
        daily_budget_cents = int(rng.integers(4_000, 25_000))
        campaigns.append(
            CampaignRecord(
                campaign_id=cid,
                sku_id=skus[sku_idx].sku_id,
                channel="amazon_sp",
                daily_budget_cents=daily_budget_cents,
                status="active",
            )
        )
        campaign_to_sku_idx.append(sku_idx)

    # Distribute entities deterministically across campaigns while preserving unique pairs
    raw_entities: list[tuple[UUID, str, int, int, str, float]] = []
    seen_pairs: set[tuple[UUID, str]] = set()

    for ent_idx in range(profile.entities):
        camp_idx = ent_idx % profile.campaigns
        campaign = campaigns[camp_idx]
        sku_idx = campaign_to_sku_idx[camp_idx]
        cluster_id = _CLUSTERS[ent_idx % len(_CLUSTERS)]

        if ent_idx < len(_LITERAL_EDGE_CASE_TERMS):
            term = _LITERAL_EDGE_CASE_TERMS[ent_idx]
        else:
            noun = _BASE_NOUNS[ent_idx % len(_BASE_NOUNS)]
            mod1 = _MODIFIERS[(ent_idx // len(_BASE_NOUNS)) % len(_MODIFIERS)]
            mod2 = _MODIFIERS[(ent_idx // (len(_BASE_NOUNS) * len(_MODIFIERS))) % len(_MODIFIERS)]
            suffix = ent_idx // (len(_BASE_NOUNS) * len(_MODIFIERS) * len(_MODIFIERS))
            term = f"{mod1} {noun} {mod2}" if suffix == 0 else f"{mod1} {noun} {mod2} #{suffix}"

        while (campaign.campaign_id, term) in seen_pairs:
            term = f"{term} v{ent_idx}"
        seen_pairs.add((campaign.campaign_id, term))

        initial_bid_cents = round(float(rng.uniform(30.0, 150.0)), 2)
        raw_entities.append(
            (campaign.campaign_id, term, camp_idx, sku_idx, cluster_id, initial_bid_cents)
        )

    # Enforce canonical (campaign_id, search_term) ordering
    raw_entities.sort(key=lambda item: (item[0], item[1]))

    # Designate exactly 70% as thin-data entities, guaranteeing >=1 non-thin entity per campaign
    # when total non-thin entities >= number of campaigns.
    thin_flags = np.ones(profile.entities, dtype=bool)
    non_thin_target = profile.entities - profile.thin_entity_count
    by_campaign: dict[int, list[int]] = {}
    for idx, item in enumerate(raw_entities):
        by_campaign.setdefault(item[2], []).append(idx)

    chosen_non_thin: list[int] = []
    if non_thin_target >= profile.campaigns:
        for camp_idx in range(profile.campaigns):
            candidates = by_campaign[camp_idx]
            pick = int(rng.choice(candidates))
            chosen_non_thin.append(pick)
    chosen_set = set(chosen_non_thin)
    remaining_needed = non_thin_target - len(chosen_non_thin)
    if remaining_needed > 0:
        pool = [idx for idx in range(profile.entities) if idx not in chosen_set]
        extra = rng.choice(pool, size=remaining_needed, replace=False)
        chosen_non_thin.extend(int(x) for x in extra)
    thin_flags[chosen_non_thin] = False

    entity_rows: list[EntityUniverseRow] = []
    entity_sku_indices = np.empty(profile.entities, dtype=np.int64)
    entity_campaign_indices = np.empty(profile.entities, dtype=np.int64)
    entity_base_impressions = np.empty(profile.entities, dtype=np.float64)
    entity_base_ctr = np.empty(profile.entities, dtype=np.float64)
    entity_base_cvr = np.empty(profile.entities, dtype=np.float64)
    entity_base_cpc_cents = np.empty(profile.entities, dtype=np.float64)
    thin_lifetime_click_caps = np.full(profile.entities, -1, dtype=np.int64)

    for idx, (cid, term, camp_idx, sku_idx, cluster_id, init_bid) in enumerate(raw_entities):
        is_thin = bool(thin_flags[idx])
        sku = skus[sku_idx]
        entity_rows.append(
            EntityUniverseRow(
                snapshot_id=snapshot_id,
                campaign_id=cid,
                search_term=term,
                sku_id=sku.sku_id,
                cluster_id=cluster_id,
                is_thin_data=is_thin,
                initial_bid_cents=init_bid,
            )
        )
        entity_sku_indices[idx] = sku_idx
        entity_campaign_indices[idx] = camp_idx

        cluster_cvr_base = {"brand": 0.14, "core": 0.08, "long_tail": 0.04}[cluster_id]
        entity_base_cvr[idx] = float(
            np.clip(cluster_cvr_base * rng.uniform(0.75, 1.25), 0.01, 0.35)
        )
        entity_base_cpc_cents[idx] = float(rng.uniform(45.0, 130.0))

        if is_thin:
            # Strict bounded lifetime click allocation (< 10 across entire simulation)
            thin_lifetime_click_caps[idx] = int(rng.integers(0, 10))
            entity_base_impressions[idx] = float(rng.uniform(0.5, 2.5))
            entity_base_ctr[idx] = float(rng.uniform(0.01, 0.04))
        else:
            entity_base_impressions[idx] = float(rng.uniform(15.0, 60.0))
            entity_base_ctr[idx] = float(rng.uniform(0.03, 0.09))

    return EntityGenerationPlan(
        snapshot_id=snapshot_id,
        skus=skus,
        campaigns=campaigns,
        entity_rows=entity_rows,
        entity_sku_indices=entity_sku_indices,
        entity_campaign_indices=entity_campaign_indices,
        entity_base_impressions=entity_base_impressions,
        entity_base_ctr=entity_base_ctr,
        entity_base_cvr=entity_base_cvr,
        entity_base_cpc_cents=entity_base_cpc_cents,
        thin_lifetime_click_caps=thin_lifetime_click_caps,
    )
