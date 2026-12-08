from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware UTC")
    return dt.astimezone(UTC)


def ensure_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Numeric value must be finite (no NaN or Infinity)")
    return value


def canonical_json_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pricing_mode: Literal["posterior_mean", "thompson_sampling"] = "posterior_mean"
    prior_strength: int = Field(default=20, gt=0)
    target_profit_factor: float = Field(default=0.8, gt=0.0)
    min_bid_cents: int = Field(default=10, gt=0)
    max_bid_cents: int = Field(default=500, gt=0)
    inventory_soft_days: int = Field(default=14, gt=0)
    inventory_emergency_days: int = Field(default=3, gt=0)
    budget_pacing_multiplier: float = Field(default=1.25, gt=0.0)
    budget_dampener: float = Field(default=0.85, gt=0.0, le=1.0)
    max_increase_fraction: float = Field(default=0.2, ge=0.0)
    max_decrease_fraction: float = Field(default=0.2, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> PolicyConfig:
        for val in (
            self.target_profit_factor,
            self.budget_pacing_multiplier,
            self.budget_dampener,
            self.max_increase_fraction,
            self.max_decrease_fraction,
        ):
            ensure_finite(val)
        if self.min_bid_cents > self.max_bid_cents:
            raise ValueError("min_bid_cents cannot exceed max_bid_cents")
        if self.inventory_emergency_days >= self.inventory_soft_days:
            raise ValueError("inventory_emergency_days must be less than inventory_soft_days")
        return self

    def digest(self) -> str:
        return canonical_json_digest(self.model_dump(mode="json"))


class SkuRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sku_id: str = Field(min_length=1)
    price_cents: int = Field(gt=0)
    cogs_cents: int = Field(ge=0)
    fulfillment_fee_cents: int = Field(ge=0)
    inventory_units: int = Field(ge=0)
    avg_daily_sales: Decimal = Field(ge=Decimal("0"))
    unit_contribution_cents: int | None = None
    margin_fraction: Decimal | None = None
    updated_at: datetime | None = None


class CampaignRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    campaign_id: UUID
    sku_id: str = Field(min_length=1)
    channel: Literal["amazon_sp"] = "amazon_sp"
    daily_budget_cents: int = Field(ge=0)
    status: Literal["active", "paused"] = "active"
    created_at: datetime | None = None


class PolicyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: UUID
    version: str = Field(min_length=1)
    name: str = Field(min_length=1)
    config: PolicyConfig
    config_digest: str = Field(min_length=64, max_length=64)
    is_active: bool = True
    created_at: datetime | None = None


class SnapshotRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    profile: Literal["tiny", "demo", "full"]
    root_seed: int = Field(ge=0)
    warmup_start_ts: datetime
    eval_start_ts: datetime
    eval_end_ts: datetime
    attribution_cutoff_ts: datetime
    entity_count: int = Field(default=0, ge=0)
    telemetry_row_count: int = Field(default=0, ge=0)
    checksum: str | None = None
    manifest_json: dict[str, Any] = Field(default_factory=dict)
    status: Literal["loading", "sealed", "failed"] = "loading"
    created_at: datetime | None = None
    sealed_at: datetime | None = None

    @field_validator("warmup_start_ts", "eval_start_ts", "eval_end_ts", "attribution_cutoff_ts")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: UUID
    parent_run_id: UUID | None = None
    run_type: Literal["bidding", "dry_run_policy", "dry_run_comparison"]
    status: Literal["running", "completed", "failed"]
    policy_version: str | None = None
    snapshot_id: UUID
    start_ts: datetime
    end_ts: datetime
    random_seed: int = Field(ge=0)
    idempotency_key: str | None = None
    request_payload_hash: str
    reproducibility_manifest: dict[str, Any] = Field(default_factory=dict)
    expected_row_count: int = Field(default=0, ge=0)
    actual_row_count: int = Field(default=0, ge=0)
    output_checksum: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("start_ts", "end_ts")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class EntityUniverseRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    campaign_id: UUID
    search_term: str = Field(min_length=1)
    sku_id: str = Field(min_length=1)
    cluster_id: str = Field(min_length=1)
    is_thin_data: bool
    initial_bid_cents: float = Field(ge=30.0, le=150.0)

    @field_validator("initial_bid_cents")
    @classmethod
    def check_finite(cls, value: float) -> float:
        return ensure_finite(value)


class HourlyTelemetryRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    hour_ts: datetime
    campaign_id: UUID
    search_term: str = Field(min_length=1)
    sku_id: str = Field(min_length=1)
    cluster_id: str = Field(min_length=1)
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    orders: int = Field(ge=0)
    spend_cents: int = Field(ge=0)
    revenue_cents: int = Field(ge=0)

    @field_validator("hour_ts")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @model_validator(mode="after")
    def validate_bernoulli_orders(self) -> HourlyTelemetryRow:
        if self.orders > self.clicks:
            raise ValueError(
                f"orders ({self.orders}) cannot exceed clicks ({self.clicks})"
            )
        return self


class OperationalSnapshotRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    sku_id: str = Field(min_length=1)
    campaign_id: UUID
    effective_hour_ts: datetime
    price_cents: int = Field(gt=0)
    cogs_cents: int = Field(ge=0)
    fulfillment_fee_cents: int = Field(ge=0)
    margin_fraction: float
    inventory_units: int = Field(ge=0)
    avg_daily_sales: float = Field(ge=0.0)
    daily_budget_cents: int = Field(ge=0)
    campaign_status: Literal["active", "paused"]

    @field_validator("effective_hour_ts")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("margin_fraction", "avg_daily_sales")
    @classmethod
    def check_finite(cls, value: float) -> float:
        return ensure_finite(value)


class BidDecisionRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: UUID
    snapshot_id: UUID
    policy_version: str = Field(min_length=1)
    decision_hour: datetime
    campaign_id: UUID
    sku_id: str = Field(min_length=1)
    search_term: str = Field(min_length=1)
    cluster_id: str = Field(min_length=1)
    is_dry_run: bool
    is_actionable: bool
    failure_code: str = ""
    trailing_clicks: int = Field(ge=0)
    trailing_orders: int = Field(ge=0)
    cluster_cvr: float
    prior_source: str = Field(min_length=1)
    prior_alpha0: float
    prior_beta0: float
    posterior_alpha: float
    posterior_beta: float
    selected_cvr: float
    pricing_mode: Literal["posterior_mean", "thompson_sampling"]
    aov_cents: float
    aov_source: Literal["trailing_observations", "sku_price_fallback"]
    margin_fraction: float
    target_profit_factor: float
    expected_contribution_per_click_cents: float
    previous_bid_cents: float
    raw_bid_cents: float
    inventory_before_cents: float
    inventory_after_cents: float
    budget_before_cents: float
    budget_after_cents: float
    delta_before_cents: float
    delta_after_cents: float
    bounds_before_cents: float
    bounds_after_cents: float
    pre_round_bid_cents: float
    final_bid_cents: int
    triggered_reasons: list[str]
    primary_reason: str = Field(min_length=1)
    bypassed_constraints: list[str] = Field(default_factory=list)

    @field_validator("decision_hour")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator(
        "cluster_cvr",
        "prior_alpha0",
        "prior_beta0",
        "posterior_alpha",
        "posterior_beta",
        "selected_cvr",
        "aov_cents",
        "margin_fraction",
        "target_profit_factor",
        "expected_contribution_per_click_cents",
        "previous_bid_cents",
        "raw_bid_cents",
        "inventory_before_cents",
        "inventory_after_cents",
        "budget_before_cents",
        "budget_after_cents",
        "delta_before_cents",
        "delta_after_cents",
        "bounds_before_cents",
        "bounds_after_cents",
        "pre_round_bid_cents",
    )
    @classmethod
    def check_finite(cls, value: float) -> float:
        return ensure_finite(value)


class ReplayReportRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_run_id: UUID
    baseline_run_id: UUID
    candidate_run_id: UUID
    snapshot_id: UUID
    report_version: str = Field(min_length=1)
    report_json: str = Field(min_length=2)
    report_checksum: str = Field(min_length=64, max_length=64)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class SnapshotShockRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    shock_type: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    shock_hour_ts: datetime
    before_value: float
    after_value: float
    notes: str = ""

    @field_validator("shock_hour_ts")
    @classmethod
    def check_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("before_value", "after_value")
    @classmethod
    def check_finite(cls, value: float) -> float:
        return ensure_finite(value)


@dataclass(frozen=True, slots=True)
class BatchVerificationResult:
    expected_rows: int
    verified_rows: int
    checksum: str


@dataclass(frozen=True, slots=True)
class EntityUniverseArrays:
    campaign_ids: list[UUID]
    search_terms: list[str]
    sku_ids: list[str]
    cluster_ids: list[str]
    is_thin_data: NDArray[np.uint8]
    initial_bid_cents: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class HourlyTelemetryArrays:
    hour_ts: list[datetime]
    campaign_ids: list[UUID]
    search_terms: list[str]
    sku_ids: list[str]
    cluster_ids: list[str]
    impressions: NDArray[np.uint32]
    clicks: NDArray[np.uint32]
    orders: NDArray[np.uint32]
    spend_cents: NDArray[np.uint64]
    revenue_cents: NDArray[np.uint64]


@dataclass(frozen=True, slots=True)
class OperationalSnapshotArrays:
    sku_ids: list[str]
    campaign_ids: list[UUID]
    effective_hour_ts: list[datetime]
    price_cents: NDArray[np.int64]
    cogs_cents: NDArray[np.int64]
    fulfillment_fee_cents: NDArray[np.int64]
    margin_fraction: NDArray[np.float64]
    inventory_units: NDArray[np.uint64]
    avg_daily_sales: NDArray[np.float64]
    daily_budget_cents: NDArray[np.uint64]
    campaign_statuses: list[str]


@dataclass(frozen=True, slots=True)
class CampaignHourlyFinancialRow:
    hour_ts: datetime
    sku_id: str
    impressions: int
    clicks: int
    orders: int
    spend_cents: int
    revenue_cents: int
    historical_margin_fraction: float


@dataclass(frozen=True, slots=True)
class CampaignHourlySpendRow:
    hour_ts: datetime
    spend_cents: int
    clicks: int


def compute_decision_checksum(rows: list[BidDecisionRow]) -> str:
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            ensure_utc(r.decision_hour).isoformat(),
            str(r.campaign_id),
            r.search_term,
        ),
    )
    hasher = hashlib.sha256()
    for row in sorted_rows:
        canonical = (
            f"{ensure_utc(row.decision_hour).isoformat()}|{row.campaign_id}|{row.search_term}|"
            f"{row.policy_version}|{int(row.is_actionable)}|{row.failure_code}|"
            f"{row.previous_bid_cents:.10g}|{row.raw_bid_cents:.10g}|"
            f"{row.pre_round_bid_cents:.10g}|{row.final_bid_cents}|{row.primary_reason}|"
            f"{','.join(row.triggered_reasons)}|{','.join(row.bypassed_constraints)}\n"
        )
        hasher.update(canonical.encode("utf-8"))
    return hasher.hexdigest()


def compute_telemetry_checksum(rows: list[HourlyTelemetryRow]) -> str:
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            str(r.campaign_id),
            r.search_term,
            ensure_utc(r.hour_ts).isoformat(),
        ),
    )
    hasher = hashlib.sha256()
    for row in sorted_rows:
        canonical = (
            f"{row.snapshot_id}|{row.campaign_id}|{row.search_term}|"
            f"{ensure_utc(row.hour_ts).isoformat()}|{row.impressions}|{row.clicks}|"
            f"{row.orders}|{row.spend_cents}|{row.revenue_cents}\n"
        )
        hasher.update(canonical.encode("utf-8"))
    return hasher.hexdigest()
