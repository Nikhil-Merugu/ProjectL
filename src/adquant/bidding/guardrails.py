from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adquant.bidding.models import GuardrailStageTrace, PolicyConfig, ReasonCode
from adquant.errors import AdquantError, ErrorCode


@dataclass(frozen=True, slots=True)
class GuardrailResult:
    pre_round_bid_cents: NDArray[np.float64]
    final_bid_cents: NDArray[np.int64]
    days_of_cover: NDArray[np.float64]
    expected_pacing_fraction: float
    stage_traces: tuple[GuardrailStageTrace, ...]
    primary_reasons: tuple[str, ...]
    triggered_reasons_per_entity: tuple[tuple[str, ...], ...]
    bypassed_constraints_per_entity: tuple[tuple[str, ...], ...]


def round_half_up_cents(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Round nonnegative float64 cent bids to nearest integer cent (half-up)."""
    floored = np.floor(values)
    frac = values - floored
    return np.where(frac >= 0.5, floored + 1.0, floored).astype(np.int64)


def _as_validated_f64(
    values: ArrayLike, name: str, expected_len: int | None = None
) -> NDArray[np.float64]:
    arr = np.array(values, dtype=np.float64, copy=True)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise AdquantError(ErrorCode.INVALID_INPUT, f"{name} must be a 1D array")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{name} length {arr.shape[0]} does not match expected {expected_len}",
        )
    if not np.all(np.isfinite(arr)):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{name} contains nonfinite values (NaN or Infinity)",
        )
    return arr


def apply_guardrails(
    *,
    raw_bid_cents: ArrayLike,
    previous_bid_cents: ArrayLike,
    inventory_units: ArrayLike,
    avg_daily_sales: ArrayLike,
    spend_today_cents: ArrayLike,
    daily_budget_cents: ArrayLike,
    utc_hour: int,
    config: PolicyConfig,
) -> GuardrailResult:
    """Pure vectorized guardrail pipeline preserving safety precedence without mutating inputs."""
    if not (0 <= utc_hour <= 23):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"utc_hour must be in [0, 23], got {utc_hour}",
        )

    bid = _as_validated_f64(raw_bid_cents, "raw_bid_cents")
    n = bid.shape[0]
    prev_bid = _as_validated_f64(previous_bid_cents, "previous_bid_cents", n)
    inv = _as_validated_f64(inventory_units, "inventory_units", n)
    sales = _as_validated_f64(avg_daily_sales, "avg_daily_sales", n)
    spend = _as_validated_f64(spend_today_cents, "spend_today_cents", n)
    budget = _as_validated_f64(daily_budget_cents, "daily_budget_cents", n)

    if np.any(prev_bid <= 0.0):
        raise AdquantError(ErrorCode.INVALID_INPUT, "previous_bid_cents must be positive")
    if np.any(inv < 0.0) or np.any(sales < 0.0) or np.any(spend < 0.0):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "inventory_units, avg_daily_sales, and spend_today_cents must be nonnegative",
        )
    if np.any(budget <= 0.0):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "daily_budget_cents must be positive for guardrail evaluation",
        )

    # Stage 1: Inventory rule
    inv_before = bid.copy()
    days_of_cover = inv / np.maximum(sales, 0.1)
    emergency_mask = days_of_cover < config.inventory_emergency_days
    soft_inv_mask = (~emergency_mask) & (days_of_cover < config.inventory_soft_days)
    inv_affected = emergency_mask | soft_inv_mask

    bid = np.where(soft_inv_mask, bid * (days_of_cover / config.inventory_soft_days), bid)
    bid = np.where(emergency_mask, float(config.min_bid_cents), bid)
    inv_after = bid.copy()
    inv_trace = GuardrailStageTrace(
        stage_name="inventory",
        before_cents=inv_before,
        after_cents=inv_after,
        affected_mask=inv_affected,
        bypassed_mask=np.zeros(n, dtype=bool),
    )

    # Stage 2: Budget pacing circuit breaker
    budget_before = bid.copy()
    expected_fraction = float(utc_hour) / 24.0
    spend_ratio = spend / budget
    budget_mask = spend_ratio > (config.budget_pacing_multiplier * expected_fraction)
    bid = np.where(budget_mask, np.minimum(bid, prev_bid) * config.budget_dampener, bid)
    budget_after = bid.copy()
    budget_trace = GuardrailStageTrace(
        stage_name="budget",
        before_cents=budget_before,
        after_cents=budget_after,
        affected_mask=budget_mask,
        bypassed_mask=np.zeros(n, dtype=bool),
    )

    # Stage 3: Delta limits (bypass lower clamp for inventory emergency or triggered budget breaker)
    delta_before = bid.copy()
    upper_cap = prev_bid * (1.0 + config.max_increase_fraction)
    lower_cap = prev_bid * (1.0 - config.max_decrease_fraction)
    bypass_lower_delta = emergency_mask | budget_mask

    delta_up_mask = bid > upper_cap
    delta_down_raw_mask = bid < lower_cap
    delta_down_mask = (~bypass_lower_delta) & delta_down_raw_mask
    delta_bypassed_mask = bypass_lower_delta & delta_down_raw_mask

    bid = np.where(delta_up_mask, upper_cap, bid)
    bid = np.where(delta_down_mask, lower_cap, bid)
    delta_after = bid.copy()
    delta_trace = GuardrailStageTrace(
        stage_name="delta",
        before_cents=delta_before,
        after_cents=delta_after,
        affected_mask=delta_up_mask | delta_down_mask,
        bypassed_mask=delta_bypassed_mask,
    )

    # Stage 4: Absolute bounds [min_bid_cents, max_bid_cents]
    bounds_before = bid.copy()
    floor_mask = bid < float(config.min_bid_cents)
    ceiling_mask = bid > float(config.max_bid_cents)
    bid = np.clip(bid, float(config.min_bid_cents), float(config.max_bid_cents))
    bounds_after = bid.copy()
    bounds_trace = GuardrailStageTrace(
        stage_name="bounds",
        before_cents=bounds_before,
        after_cents=bounds_after,
        affected_mask=floor_mask | ceiling_mask,
        bypassed_mask=np.zeros(n, dtype=bool),
    )

    final_bid_cents = round_half_up_cents(bid)

    primary_reasons: list[str] = []
    triggered_per_entity: list[tuple[str, ...]] = []
    bypassed_per_entity: list[tuple[str, ...]] = []

    for idx in range(n):
        triggered: list[str] = []
        if inv_affected[idx]:
            triggered.append(ReasonCode.INVENTORY_THROTTLE.value)
        if budget_mask[idx]:
            triggered.append(ReasonCode.BUDGET_CIRCUIT_BREAKER.value)
        if delta_up_mask[idx]:
            triggered.append(ReasonCode.DELTA_CAP_UP.value)
        elif delta_down_mask[idx]:
            triggered.append(ReasonCode.DELTA_CAP_DOWN.value)
        if floor_mask[idx]:
            triggered.append(ReasonCode.FLOOR_CLAMP.value)
        elif ceiling_mask[idx]:
            triggered.append(ReasonCode.CEILING_CLAMP.value)

        if not triggered:
            triggered.append(ReasonCode.OPTIMAL_REPRICE.value)

        # Deterministic primary reason priority:
        # Emergency inventory -> Budget breaker -> Absolute clamp -> Delta clamp
        # -> Normal inventory throttle -> Optimal reprice
        if emergency_mask[idx]:
            primary = ReasonCode.INVENTORY_THROTTLE.value
        elif budget_mask[idx]:
            primary = ReasonCode.BUDGET_CIRCUIT_BREAKER.value
        elif floor_mask[idx]:
            primary = ReasonCode.FLOOR_CLAMP.value
        elif ceiling_mask[idx]:
            primary = ReasonCode.CEILING_CLAMP.value
        elif delta_up_mask[idx]:
            primary = ReasonCode.DELTA_CAP_UP.value
        elif delta_down_mask[idx]:
            primary = ReasonCode.DELTA_CAP_DOWN.value
        elif soft_inv_mask[idx]:
            primary = ReasonCode.INVENTORY_THROTTLE.value
        else:
            primary = ReasonCode.OPTIMAL_REPRICE.value

        bypassed = ("LOWER_DELTA_LIMIT",) if delta_bypassed_mask[idx] else ()

        primary_reasons.append(primary)
        triggered_per_entity.append(tuple(triggered))
        bypassed_per_entity.append(bypassed)

    return GuardrailResult(
        pre_round_bid_cents=bid,
        final_bid_cents=final_bid_cents,
        days_of_cover=days_of_cover,
        expected_pacing_fraction=expected_fraction,
        stage_traces=(inv_trace, budget_trace, delta_trace, bounds_trace),
        primary_reasons=tuple(primary_reasons),
        triggered_reasons_per_entity=tuple(triggered_per_entity),
        bypassed_constraints_per_entity=tuple(bypassed_per_entity),
    )
