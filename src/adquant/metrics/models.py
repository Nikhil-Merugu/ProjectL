from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

METRIC_VERSION = "1.0.0"


class ProfitabilityResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    campaign_id: UUID
    snapshot_id: UUID
    start_ts: datetime
    end_ts: datetime
    metric_version: str = METRIC_VERSION
    spend_cents: int = Field(ge=0)
    revenue_cents: int = Field(ge=0)
    contribution_profit_cents: int
    clicks: int = Field(ge=0)
    orders: int = Field(default=0, ge=0)
    impressions: int = Field(default=0, ge=0)
    acos: Decimal | None = None
    roas: Decimal | None = None
    effective_cpc_cents: Decimal | None = None
    tacos: None = None
    tacos_status: Literal["unavailable"] = "unavailable"
    tacos_reason: str = "Total store revenue source is unavailable in this release"
    insufficient_data: bool = False
    undefined_metrics: list[str] = Field(default_factory=list)


class BidExplanationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: UUID
    snapshot_id: UUID
    policy_version: str
    decision_hour: datetime
    campaign_id: UUID
    sku_id: str
    search_term: str
    cluster_id: str
    is_dry_run: bool
    is_actionable: bool
    failure_code: str
    trailing_clicks: int = Field(ge=0)
    trailing_orders: int = Field(ge=0)
    cluster_cvr: float
    prior_fallback_source: str
    alpha0: float
    beta0: float
    alpha: float
    beta: float
    selected_cvr: float
    pricing_mode: str
    aov_cents: float
    aov_source: str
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
    bid_delta_cents: Decimal
    primary_reason: str
    triggered_reasons: list[str]
    bypassed_constraints: list[str]


class AnomalyMetricEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: Literal["spend_cents", "effective_cpc_cents"]
    observed_value: Decimal | None = None
    reference_mean: Decimal | None = None
    reference_pop_stddev: Decimal | None = None
    valid_sample_count: int = Field(ge=0)
    z_score: Decimal | None = None
    is_anomaly: bool = False
    statistic_status: Literal[
        "defined",
        "insufficient_samples",
        "zero_variance",
        "undefined_observed",
    ]


class AnomalyEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hour_ts: datetime
    metric: Literal["spend_cents", "effective_cpc_cents"]
    observed_value: Decimal
    reference_mean: Decimal
    reference_pop_stddev: Decimal
    valid_sample_count: int = Field(ge=7)
    z_score: Decimal
    audit_context_reasons: list[str] = Field(default_factory=list)
    context_note: str = (
        "Contextual audit decision reasons from bid_decision_log; not proof of causation"
    )


class HourAnomalyDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hour_ts: datetime
    spend: AnomalyMetricEvaluation
    effective_cpc: AnomalyMetricEvaluation
    audit_context_reasons: list[str] = Field(default_factory=list)


class SpendAnomalyResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    campaign_id: UUID
    snapshot_id: UUID
    start_ts: datetime
    end_ts: datetime
    threshold_sigma: float
    evaluated_hours: int = Field(ge=0)
    anomalies: list[AnomalyEvent] = Field(default_factory=list)
    hour_diagnostics: list[HourAnomalyDiagnostics] = Field(default_factory=list)
    undefined_statistic_count: int = Field(ge=0)
    context_disclaimer: str = (
        "Matched decision reason codes are provided strictly as audit context, "
        "not proof of causation."
    )
