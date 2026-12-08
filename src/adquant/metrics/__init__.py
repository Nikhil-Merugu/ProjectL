"""Deterministic semantic financial metrics, attribution, and anomaly detection."""

from adquant.metrics.anomalies import (
    DEFAULT_ANOMALY_THRESHOLD_SIGMA,
    detect_anomalies_from_hourly_data,
    detect_spend_anomalies,
    evaluate_metric_against_reference,
)
from adquant.metrics.attribution import build_bid_explanation, explain_bid
from adquant.metrics.models import (
    METRIC_VERSION,
    AnomalyEvent,
    AnomalyMetricEvaluation,
    BidExplanationResult,
    HourAnomalyDiagnostics,
    ProfitabilityResult,
    SpendAnomalyResult,
)
from adquant.metrics.semantic_layer import (
    compute_profitability_from_rows,
    get_campaign_profitability,
)
from adquant.metrics.validators import (
    MAX_ANALYTICS_WINDOW_DAYS,
    AccessContext,
    normalize_time_interval,
    validate_anomaly_threshold,
    validate_decision_hour,
    validate_search_term,
    validate_sku_id,
    validate_uuid,
)

__all__ = [
    "DEFAULT_ANOMALY_THRESHOLD_SIGMA",
    "MAX_ANALYTICS_WINDOW_DAYS",
    "METRIC_VERSION",
    "AccessContext",
    "AnomalyEvent",
    "AnomalyMetricEvaluation",
    "BidExplanationResult",
    "HourAnomalyDiagnostics",
    "ProfitabilityResult",
    "SpendAnomalyResult",
    "build_bid_explanation",
    "compute_profitability_from_rows",
    "detect_anomalies_from_hourly_data",
    "detect_spend_anomalies",
    "evaluate_metric_against_reference",
    "explain_bid",
    "get_campaign_profitability",
    "normalize_time_interval",
    "validate_anomaly_threshold",
    "validate_decision_hour",
    "validate_search_term",
    "validate_sku_id",
    "validate_uuid",
]
