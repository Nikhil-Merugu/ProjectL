from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from adquant.db.models import BidDecisionRow, PolicyRecord, canonical_json_digest, ensure_utc


class ReasonCode(StrEnum):
    OPTIMAL_REPRICE = "OPTIMAL_REPRICE"
    INVENTORY_THROTTLE = "INVENTORY_THROTTLE"
    BUDGET_CIRCUIT_BREAKER = "BUDGET_CIRCUIT_BREAKER"
    DELTA_CAP_UP = "DELTA_CAP_UP"
    DELTA_CAP_DOWN = "DELTA_CAP_DOWN"
    FLOOR_CLAMP = "FLOOR_CLAMP"
    CEILING_CLAMP = "CEILING_CLAMP"


class FailureReason(StrEnum):
    INVALID_FINANCIAL_INPUT = "INVALID_FINANCIAL_INPUT"
    ZERO_BUDGET = "ZERO_BUDGET"
    CAMPAIGN_INACTIVE = "CAMPAIGN_INACTIVE"
    NONFINITE_NUMERIC = "NONFINITE_NUMERIC"


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = Field(default="v1", min_length=1)
    pricing_mode: Literal["posterior_mean", "thompson_sampling"] = "posterior_mean"
    prior_strength: float = Field(default=20.0, gt=0.0)
    target_profit_factor: float = Field(default=0.80, gt=0.0)
    min_bid_cents: int = Field(default=10, gt=0)
    max_bid_cents: int = Field(default=500, gt=0)
    inventory_soft_days: float = Field(default=14.0, gt=0.0)
    inventory_emergency_days: float = Field(default=3.0, gt=0.0)
    budget_pacing_multiplier: float = Field(default=1.25, gt=0.0)
    budget_dampener: float = Field(default=0.85, gt=0.0, le=1.0)
    max_increase_fraction: float = Field(default=0.20, ge=0.0)
    max_decrease_fraction: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> PolicyConfig:
        float_fields = (
            self.prior_strength,
            self.target_profit_factor,
            self.inventory_soft_days,
            self.inventory_emergency_days,
            self.budget_pacing_multiplier,
            self.budget_dampener,
            self.max_increase_fraction,
            self.max_decrease_fraction,
        )
        if not all(math.isfinite(val) for val in float_fields):
            raise ValueError("Policy configuration floats must be finite")
        if self.min_bid_cents > self.max_bid_cents:
            raise ValueError("min_bid_cents cannot exceed max_bid_cents")
        if self.inventory_emergency_days >= self.inventory_soft_days:
            raise ValueError("inventory_emergency_days must be less than inventory_soft_days")
        return self

    @classmethod
    def from_db_record(cls, record: PolicyRecord) -> PolicyConfig:
        cfg = record.config
        return cls(
            policy_version=record.version,
            pricing_mode=cfg.pricing_mode,
            prior_strength=float(cfg.prior_strength),
            target_profit_factor=cfg.target_profit_factor,
            min_bid_cents=cfg.min_bid_cents,
            max_bid_cents=cfg.max_bid_cents,
            inventory_soft_days=float(cfg.inventory_soft_days),
            inventory_emergency_days=float(cfg.inventory_emergency_days),
            budget_pacing_multiplier=cfg.budget_pacing_multiplier,
            budget_dampener=cfg.budget_dampener,
            max_increase_fraction=cfg.max_increase_fraction,
            max_decrease_fraction=cfg.max_decrease_fraction,
        )


@dataclass(frozen=True, slots=True)
class GuardrailStageTrace:
    stage_name: str
    before_cents: NDArray[np.float64]
    after_cents: NDArray[np.float64]
    affected_mask: NDArray[np.bool_]
    bypassed_mask: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class BidDecisionRecord:
    snapshot_id: UUID
    policy_version: str
    decision_hour: datetime
    campaign_id: UUID
    sku_id: str
    search_term: str
    cluster_id: str
    is_actionable: bool
    failure_code: str
    trailing_clicks: int
    trailing_orders: int
    prior_cvr: float
    prior_fallback_source: str
    alpha0: float
    beta0: float
    alpha: float
    beta: float
    posterior_mean: float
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
    primary_reason: str
    triggered_reasons: tuple[str, ...]
    bypassed_constraints: tuple[str, ...]

    def to_db_row(self, *, run_id: UUID, is_dry_run: bool) -> BidDecisionRow:
        return BidDecisionRow(
            run_id=run_id,
            snapshot_id=self.snapshot_id,
            policy_version=self.policy_version,
            decision_hour=self.decision_hour,
            campaign_id=self.campaign_id,
            sku_id=self.sku_id,
            search_term=self.search_term,
            cluster_id=self.cluster_id,
            is_dry_run=is_dry_run,
            is_actionable=self.is_actionable,
            failure_code=self.failure_code,
            trailing_clicks=self.trailing_clicks,
            trailing_orders=self.trailing_orders,
            cluster_cvr=self.prior_cvr,
            prior_source=self.prior_fallback_source,
            prior_alpha0=self.alpha0,
            prior_beta0=self.beta0,
            posterior_alpha=self.alpha,
            posterior_beta=self.beta,
            selected_cvr=self.selected_cvr,
            pricing_mode=self.pricing_mode,
            aov_cents=self.aov_cents,
            aov_source=self.aov_source,
            margin_fraction=self.margin_fraction,
            target_profit_factor=self.target_profit_factor,
            expected_contribution_per_click_cents=self.expected_contribution_per_click_cents,
            previous_bid_cents=self.previous_bid_cents,
            raw_bid_cents=self.raw_bid_cents,
            inventory_before_cents=self.inventory_before_cents,
            inventory_after_cents=self.inventory_after_cents,
            budget_before_cents=self.budget_before_cents,
            budget_after_cents=self.budget_after_cents,
            delta_before_cents=self.delta_before_cents,
            delta_after_cents=self.delta_after_cents,
            bounds_before_cents=self.bounds_before_cents,
            bounds_after_cents=self.bounds_after_cents,
            pre_round_bid_cents=self.pre_round_bid_cents,
            final_bid_cents=self.final_bid_cents,
            triggered_reasons=list(self.triggered_reasons),
            primary_reason=self.primary_reason,
            bypassed_constraints=list(self.bypassed_constraints),
        )


@dataclass(frozen=True, slots=True)
class PolicyEvaluationResult:
    snapshot_id: UUID
    policy_version: str
    decision_hour: datetime
    records: tuple[BidDecisionRecord, ...]
    final_bids_cents: NDArray[np.int64]
    pre_round_bids_cents: NDArray[np.float64]
    raw_bids_cents: NDArray[np.float64]
    is_actionable: NDArray[np.bool_]
    stage_traces: tuple[GuardrailStageTrace, ...]


class DryRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_policy_version: str = Field(default="v1", min_length=1)
    candidate_policy_version: str = Field(default="v2", min_length=1)
    start_ts: datetime | None = None
    end_ts: datetime | None = None
    snapshot_id: UUID | None = None
    random_seed: int = Field(default=42, ge=0)
    idempotency_key: str | None = Field(default=None, min_length=1)

    @field_validator("start_ts", "end_ts")
    @classmethod
    def check_utc_hour_aligned(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        utc_dt = ensure_utc(value)
        if utc_dt.minute != 0 or utc_dt.second != 0 or utc_dt.microsecond != 0:
            raise ValueError("Replay timestamps must be aligned to an exact UTC hour")
        return utc_dt

    @model_validator(mode="after")
    def validate_interval(self) -> DryRunRequest:
        if (self.start_ts is None) != (self.end_ts is None):
            raise ValueError("Both start_ts and end_ts must be provided together or both omitted")
        if self.start_ts is not None and self.end_ts is not None:
            if self.start_ts >= self.end_ts:
                raise ValueError("start_ts must be strictly before end_ts")
            if (self.end_ts - self.start_ts) > timedelta(days=90):
                raise ValueError("Replay interval cannot exceed 90 days")
        return self


class BidDivergenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_hour: datetime
    campaign_id: UUID
    sku_id: str
    search_term: str
    baseline_prev_bid_cents: float
    candidate_prev_bid_cents: float
    baseline_final_bid_cents: int
    candidate_final_bid_cents: int
    bid_delta_cents: int
    abs_bid_delta_cents: int
    cvr_posterior: float
    baseline_reason_code: str
    candidate_reason_code: str


class BidDeltaSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mean_delta_cents: float
    median_delta_cents: float
    p95_delta_cents: float
    max_abs_delta_cents: float
    mean_delta_fraction: float
    median_delta_fraction: float
    p95_delta_fraction: float
    max_abs_delta_fraction: float


class ReplayTimings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_load_ms: float
    compute_ms: float
    diff_ms: float
    audit_write_ms: float
    total_ms: float


class ObservationalGuardrailImpact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    zero_order_high_click_bid_cuts: int = 0
    zero_conv_high_click_lowered_entity_hours: int = 0
    zero_conv_high_click_observed_spend_cents: int = 0
    emergency_inventory_entity_hours: int = 0
    soft_inventory_entity_hours: int = 0
    low_inventory_protected_hours: int = 0
    emergency_inventory_observed_spend_cents: int = 0
    mean_bid_change_pct: float = 0.0
    median_bid_change_pct: float = 0.0
    high_click_threshold: int = 10
    emergency_days_threshold: float = 3.0
    soft_days_threshold: float = 14.0
    attribution_note: str = (
        "Factual exposure on historical logs only; not predicted future spend "
        "or counterfactual revenue."
    )


class DryRunDiffReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_run_id: UUID
    baseline_run_id: UUID
    candidate_run_id: UUID
    status: Literal["completed"] = "completed"
    replay_mode: Literal["observational_hourly"] = "observational_hourly"
    snapshot_id: UUID
    baseline_policy_version: str
    candidate_policy_version: str
    start_ts: datetime
    end_ts: datetime
    entity_count: int
    decision_count: int
    changed_decision_count: int
    baseline_reason_histogram: dict[str, int]
    candidate_reason_histogram: dict[str, int]
    baseline_triggered_histogram: dict[str, int]
    candidate_triggered_histogram: dict[str, int]
    bid_delta_summary: BidDeltaSummary
    top_divergences: list[BidDivergenceItem]
    observational_guardrail_impact: ObservationalGuardrailImpact | None = None
    projected_spend_delta_cents: None = None
    projected_profit_delta_cents: None = None
    projection_status: Literal["unavailable"] = "unavailable"
    projection_reason: str = "Observational replay has no counterfactual outcome model"
    canonical_digest: str
    timings: ReplayTimings

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "replay_mode": self.replay_mode,
            "snapshot_id": str(self.snapshot_id),
            "baseline_policy_version": self.baseline_policy_version,
            "candidate_policy_version": self.candidate_policy_version,
            "start_ts": ensure_utc(self.start_ts).isoformat(),
            "end_ts": ensure_utc(self.end_ts).isoformat(),
            "entity_count": self.entity_count,
            "decision_count": self.decision_count,
            "changed_decision_count": self.changed_decision_count,
            "baseline_reason_histogram": self.baseline_reason_histogram,
            "candidate_reason_histogram": self.candidate_reason_histogram,
            "baseline_triggered_histogram": self.baseline_triggered_histogram,
            "candidate_triggered_histogram": self.candidate_triggered_histogram,
            "bid_delta_summary": self.bid_delta_summary.model_dump(mode="json"),
            "top_divergences": [item.model_dump(mode="json") for item in self.top_divergences],
            "projected_spend_delta_cents": None,
            "projected_profit_delta_cents": None,
            "projection_status": self.projection_status,
            "projection_reason": self.projection_reason,
        }

    @classmethod
    def compute_canonical_digest(cls, payload: dict[str, Any]) -> str:
        raw = canonical_json_digest(payload)
        return hashlib.sha256(raw.encode()).hexdigest()


class CalibrationBin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_index: int = Field(ge=0)
    lower_bound: float = Field(ge=0.0, le=1.0)
    upper_bound: float = Field(ge=0.0, le=1.0)
    entity_count: int = Field(ge=0)
    total_holdout_clicks: int = Field(ge=0)
    mean_predicted_cvr: float = Field(ge=0.0, le=1.0)
    mean_realized_cvr: float = Field(ge=0.0, le=1.0)
    abs_calibration_gap: float = Field(ge=0.0, le=1.0)


class StratumCalibrationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stratum: Literal["all", "thin_data", "high_volume"]
    entity_count: int = Field(ge=0)
    total_holdout_clicks: int = Field(ge=0)
    total_holdout_orders: int = Field(ge=0)
    brier_score: float = Field(ge=0.0)
    log_loss: float = Field(ge=0.0)
    mae: float = Field(ge=0.0)
    rmse: float = Field(ge=0.0)
    ece: float = Field(ge=0.0)
    mean_predicted_cvr: float = Field(ge=0.0, le=1.0)
    mean_realized_cvr: float = Field(ge=0.0, le=1.0)
    reliability_bins: list[CalibrationBin] = Field(default_factory=list)


class ModelCalibrationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: Literal[
        "naive_empirical",
        "global_pooled",
        "hierarchical_bayes_v1",
        "hierarchical_bayes_v2",
    ]
    display_label: str
    prior_strength: float | None = None
    all_entities: StratumCalibrationMetrics
    thin_data: StratumCalibrationMetrics
    high_volume: StratumCalibrationMetrics


class RelativeImprovementSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    baseline_name: str = "naive_empirical"
    all_brier_reduction_pct: float
    all_log_loss_reduction_pct: float
    thin_brier_reduction_pct: float
    thin_log_loss_reduction_pct: float
    thin_entity_win_rate_pct: float


class PriorSensitivityPoint(BaseModel):
    """Out-of-sample calibration metrics for a single prior-strength setting M."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prior_strength: float = Field(gt=0.0)
    all_entities: StratumCalibrationMetrics
    thin_data: StratumCalibrationMetrics
    high_volume: StratumCalibrationMetrics
    thin_brier_reduction_pct: float
    thin_log_loss_reduction_pct: float
    high_volume_brier_reduction_pct: float
    high_volume_log_loss_reduction_pct: float


class CalibrationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    profile: str
    split_ratio: float = Field(ge=0.1, le=0.9)
    thin_click_threshold: int = Field(default=10, ge=1)
    train_start_ts: datetime
    split_ts: datetime
    holdout_end_ts: datetime
    evaluated_entity_count: int = Field(ge=0)
    thin_entity_count: int = Field(ge=0)
    high_volume_entity_count: int = Field(ge=0)
    total_holdout_clicks: int = Field(ge=0)
    total_holdout_orders: int = Field(ge=0)
    models: list[ModelCalibrationSummary]
    improvements_vs_naive: list[RelativeImprovementSummary]

