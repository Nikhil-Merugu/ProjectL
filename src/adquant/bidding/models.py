from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from adquant.db.models import BidDecisionRow, PolicyRecord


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
