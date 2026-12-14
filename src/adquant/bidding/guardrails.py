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


_PRIMARY_LUT: tuple[str, ...] = ()
_TRIGGERED_LUT: tuple[tuple[str, ...], ...] = ()


def _init_reason_luts() -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    primaries: list[str] = []
    triggereds: list[tuple[str, ...]] = []
    for code in range(128):
        emergency = bool(code & 64)
        soft_inv = bool(code & 32)
        budget = bool(code & 16)
        delta_up = bool(code & 8)
        delta_down = bool(code & 4)
        floor = bool(code & 2)
        ceiling = bool(code & 1)

        trig: list[str] = []
        if emergency or soft_inv:
            trig.append(ReasonCode.INVENTORY_THROTTLE.value)
        if budget:
            trig.append(ReasonCode.BUDGET_CIRCUIT_BREAKER.value)
        if delta_up:
            trig.append(ReasonCode.DELTA_CAP_UP.value)
        elif delta_down:
            trig.append(ReasonCode.DELTA_CAP_DOWN.value)
        if floor:
            trig.append(ReasonCode.FLOOR_CLAMP.value)
        elif ceiling:
            trig.append(ReasonCode.CEILING_CLAMP.value)
        if not trig:
            trig.append(ReasonCode.OPTIMAL_REPRICE.value)

        if emergency:
            primary = ReasonCode.INVENTORY_THROTTLE.value
        elif budget:
            primary = ReasonCode.BUDGET_CIRCUIT_BREAKER.value
        elif floor:
            primary = ReasonCode.FLOOR_CLAMP.value
        elif ceiling:
            primary = ReasonCode.CEILING_CLAMP.value
        elif delta_up:
            primary = ReasonCode.DELTA_CAP_UP.value
        elif delta_down:
            primary = ReasonCode.DELTA_CAP_DOWN.value
        elif soft_inv:
            primary = ReasonCode.INVENTORY_THROTTLE.value
        else:
            primary = ReasonCode.OPTIMAL_REPRICE.value

        primaries.append(primary)
        triggereds.append(tuple(trig))
    return tuple(primaries), tuple(triggereds)


_PRIMARY_LUT, _TRIGGERED_LUT = _init_reason_luts()
_BYPASSED_EMPTY: tuple[str, ...] = ()
_BYPASSED_LOWER_DELTA: tuple[str, ...] = ("LOWER_DELTA_LIMIT",)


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
    reference_bid_cents: ArrayLike | None = None,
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
    ref_bid = (
        prev_bid
        if reference_bid_cents is None
        else _as_validated_f64(reference_bid_cents, "reference_bid_cents", n)
    )
    inv = _as_validated_f64(inventory_units, "inventory_units", n)
    sales = _as_validated_f64(avg_daily_sales, "avg_daily_sales", n)
    spend = _as_validated_f64(spend_today_cents, "spend_today_cents", n)
    budget = _as_validated_f64(daily_budget_cents, "daily_budget_cents", n)

    if np.any(prev_bid <= 0.0) or np.any(ref_bid <= 0.0):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "previous_bid_cents and reference_bid_cents must be positive",
        )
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
    # Dampen relative to the fixed pre-breaker reference bid (ref_bid) rather than the
    # already-dampened prev_bid so persistent over-pacing holds a steady cut instead of
    # compounding 15% every consecutive hour when spend has stopped.
    # Require expected_fraction > 0.0 (midnight grace at utc_hour == 0, start of day).
    budget_before = bid.copy()
    expected_fraction = float(utc_hour) / 24.0
    spend_ratio = spend / budget
    budget_mask = (expected_fraction > 0.0) & (
        spend_ratio > (config.budget_pacing_multiplier * expected_fraction)
    )
    bid = np.where(budget_mask, np.minimum(bid, ref_bid) * config.budget_dampener, bid)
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

    # Bit-packed vectorized LUT lookup preserving exact priority & execution order:
    # Emergency inventory -> Budget breaker -> Absolute clamp -> Delta clamp
    # -> Normal inventory throttle -> Optimal reprice
    codes = (
        (emergency_mask.astype(np.uint8) << 6)
        | (soft_inv_mask.astype(np.uint8) << 5)
        | (budget_mask.astype(np.uint8) << 4)
        | (delta_up_mask.astype(np.uint8) << 3)
        | (delta_down_mask.astype(np.uint8) << 2)
        | (floor_mask.astype(np.uint8) << 1)
        | ceiling_mask.astype(np.uint8)
    ).tolist()

    primary_lut = _PRIMARY_LUT
    triggered_lut = _TRIGGERED_LUT
    primary_reasons = tuple(primary_lut[c] for c in codes)
    triggered_per_entity = tuple(triggered_lut[c] for c in codes)
    if np.any(delta_bypassed_mask):
        bypassed_per_entity = tuple(
            _BYPASSED_LOWER_DELTA if b else _BYPASSED_EMPTY
            for b in delta_bypassed_mask.tolist()
        )
    else:
        bypassed_per_entity = (_BYPASSED_EMPTY,) * n

    return GuardrailResult(
        pre_round_bid_cents=bid,
        final_bid_cents=final_bid_cents,
        days_of_cover=days_of_cover,
        expected_pacing_fraction=expected_fraction,
        stage_traces=(inv_trace, budget_trace, delta_trace, bounds_trace),
        primary_reasons=primary_reasons,
        triggered_reasons_per_entity=triggered_per_entity,
        bypassed_constraints_per_entity=bypassed_per_entity,
    )
