from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid5

import numpy as np

ProfileName = Literal["tiny", "demo", "full"]

EVAL_START_TS = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
WARMUP_DAYS = 30
WARMUP_START_TS = EVAL_START_TS - timedelta(days=WARMUP_DAYS)
_ADQUANT_UUID_NAMESPACE = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    name: ProfileName
    skus: int
    campaigns: int
    entities: int
    eval_days: int
    warmup_days: int
    inventory_shock_skus: int
    cpc_shock_events: int
    thin_data_fraction: float = 0.70

    @property
    def warmup_start_ts(self) -> datetime:
        return WARMUP_START_TS

    @property
    def eval_start_ts(self) -> datetime:
        return EVAL_START_TS

    @property
    def eval_end_ts(self) -> datetime:
        return EVAL_START_TS + timedelta(days=self.eval_days)

    @property
    def total_hours(self) -> int:
        return (self.warmup_days + self.eval_days) * 24

    @property
    def warmup_hours(self) -> int:
        return self.warmup_days * 24

    @property
    def thin_entity_count(self) -> int:
        return round(self.entities * self.thin_data_fraction)


PROFILES: dict[ProfileName, DatasetProfile] = {
    "tiny": DatasetProfile(
        name="tiny",
        skus=3,
        campaigns=6,
        entities=60,
        eval_days=7,
        warmup_days=WARMUP_DAYS,
        inventory_shock_skus=2,
        cpc_shock_events=2,
    ),
    "demo": DatasetProfile(
        name="demo",
        skus=10,
        campaigns=40,
        entities=2_000,
        eval_days=30,
        warmup_days=WARMUP_DAYS,
        inventory_shock_skus=3,
        cpc_shock_events=6,
    ),
    "full": DatasetProfile(
        name="full",
        skus=50,
        campaigns=200,
        entities=50_000,
        eval_days=90,
        warmup_days=WARMUP_DAYS,
        inventory_shock_skus=5,
        cpc_shock_events=12,
    ),
}


def get_profile(name: ProfileName) -> DatasetProfile:
    if name not in PROFILES:
        raise ValueError(f"Unknown dataset profile: {name}")
    return PROFILES[name]


def derive_snapshot_id(profile: ProfileName, root_seed: int) -> UUID:
    return uuid5(_ADQUANT_UUID_NAMESPACE, f"adquant.snapshot.{profile}.{root_seed}")


def derive_uuid(scope: str) -> UUID:
    return uuid5(_ADQUANT_UUID_NAMESPACE, scope)


def make_pcg64_rng(root_seed: int, *context_parts: str) -> np.random.Generator:
    """Create an isolated NumPy PCG64 generator from a cryptographic digest."""
    material = "|".join([str(root_seed), *context_parts]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    seed_int = int.from_bytes(digest, byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))
