from __future__ import annotations

from typing import Literal

import numpy as np

from adquant.bidding.estimator import estimate_cvr
from adquant.bidding.features import FrozenFeatureBatch
from adquant.bidding.guardrails import apply_guardrails
from adquant.bidding.models import (
    BidDecisionRecord,
    FailureReason,
    GuardrailStageTrace,
    PolicyConfig,
    PolicyEvaluationResult,
)


def _safe_finite(val: float) -> float:
    return float(val) if np.isfinite(val) else 0.0


def evaluate_policy(
    features: FrozenFeatureBatch,
    config: PolicyConfig,
    rng: np.random.Generator | None = None,
) -> PolicyEvaluationResult:
    """Pure end-to-end policy evaluation: estimator -> raw bid -> guardrails -> audit records."""
    n = len(features.campaign_ids)
    if n == 0:
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_bool = np.empty(0, dtype=bool)
        empty_traces = tuple(
            GuardrailStageTrace(
                stage_name=name,
                before_cents=empty_f64,
                after_cents=empty_f64,
                affected_mask=empty_bool,
                bypassed_mask=empty_bool,
            )
            for name in ("inventory", "budget", "delta", "bounds")
        )
        return PolicyEvaluationResult(
            snapshot_id=features.snapshot_id,
            policy_version=config.policy_version,
            decision_hour=features.decision_hour,
            records=(),
            final_bids_cents=empty_i64,
            pre_round_bids_cents=empty_f64,
            raw_bids_cents=empty_f64,
            is_actionable=empty_bool,
            stage_traces=empty_traces,
        )

    # Eligibility and invalid-input gate BEFORE estimate_cvr so invalid rows never abort
    # the hour or perturb thompson_sampling RNG draws for actionable entities.
    nonfinite_mask = ~(
        np.isfinite(features.price_cents)
        & np.isfinite(features.cogs_cents)
        & np.isfinite(features.fulfillment_fee_cents)
        & np.isfinite(features.margin_fraction)
        & np.isfinite(features.inventory_units)
        & np.isfinite(features.avg_daily_sales)
        & np.isfinite(features.daily_budget_cents)
        & np.isfinite(features.spend_today_cents)
        & np.isfinite(features.previous_bid_cents)
        & np.isfinite(features.reference_bid_cents)
        & np.isfinite(features.attributed_revenue_cents)
    )
    bad_count_mask = (
        (features.clicks < 0)
        | (features.orders < 0)
        | (features.orders > features.clicks)
        | (features.cluster_clicks < 0)
        | (features.cluster_orders < 0)
        | (features.cluster_orders > features.cluster_clicks)
        | (features.sku_clicks < 0)
        | (features.sku_orders < 0)
        | (features.sku_orders > features.sku_clicks)
        | (features.dataset_clicks < 0)
        | (features.dataset_orders < 0)
        | (features.dataset_orders > features.dataset_clicks)
    )
    inactive_mask = np.array([s != "active" for s in features.campaign_statuses], dtype=bool)
    zero_budget_mask = features.daily_budget_cents <= 0.0
    bad_financial_mask = (
        (features.price_cents <= 0.0)
        | (features.margin_fraction <= 0.0)
        | (features.previous_bid_cents <= 0.0)
        | (features.reference_bid_cents <= 0.0)
        | (features.inventory_units < 0.0)
        | (features.avg_daily_sales < 0.0)
        | (features.spend_today_cents < 0.0)
        | (features.attributed_revenue_cents < 0.0)
        | bad_count_mask
    )

    actionable_mask = ~(
        nonfinite_mask | inactive_mask | zero_budget_mask | bad_financial_mask
    )

    failure_codes = [""] * n
    for idx in range(n):
        if nonfinite_mask[idx]:
            failure_codes[idx] = FailureReason.NONFINITE_NUMERIC.value
        elif inactive_mask[idx]:
            failure_codes[idx] = FailureReason.CAMPAIGN_INACTIVE.value
        elif zero_budget_mask[idx]:
            failure_codes[idx] = FailureReason.ZERO_BUDGET.value
        elif bad_financial_mask[idx]:
            failure_codes[idx] = FailureReason.INVALID_FINANCIAL_INPUT.value

    prior_cvr_all = np.zeros(n, dtype=np.float64)
    prior_sources_all = ["fixed_fallback"] * n
    alpha0_all = np.zeros(n, dtype=np.float64)
    beta0_all = np.zeros(n, dtype=np.float64)
    alpha_all = np.zeros(n, dtype=np.float64)
    beta_all = np.zeros(n, dtype=np.float64)
    posterior_mean_all = np.zeros(n, dtype=np.float64)
    selected_cvr_all = np.zeros(n, dtype=np.float64)
    aov_cents_all = np.zeros(n, dtype=np.float64)
    expected_cpc_contrib_all = np.zeros(n, dtype=np.float64)
    raw_bid_cents_all = np.zeros(n, dtype=np.float64)
    has_orders = (features.orders > 0) & actionable_mask

    pre_round_all = np.zeros(n, dtype=np.float64)
    final_all = np.zeros(n, dtype=np.int64)
    inv_before_all = np.zeros(n, dtype=np.float64)
    inv_after_all = np.zeros(n, dtype=np.float64)
    budget_before_all = np.zeros(n, dtype=np.float64)
    budget_after_all = np.zeros(n, dtype=np.float64)
    delta_before_all = np.zeros(n, dtype=np.float64)
    delta_after_all = np.zeros(n, dtype=np.float64)
    bounds_before_all = np.zeros(n, dtype=np.float64)
    bounds_after_all = np.zeros(n, dtype=np.float64)

    inv_affected_all = np.zeros(n, dtype=bool)
    budget_affected_all = np.zeros(n, dtype=bool)
    delta_affected_all = np.zeros(n, dtype=bool)
    delta_bypassed_all = np.zeros(n, dtype=bool)
    bounds_affected_all = np.zeros(n, dtype=bool)

    primary_reasons = list(failure_codes)
    triggered_per_entity: list[tuple[str, ...]] = [
        (code,) if code else () for code in failure_codes
    ]
    bypassed_per_entity: list[tuple[str, ...]] = [() for _ in range(n)]

    actionable_idx = np.flatnonzero(actionable_mask)
    if actionable_idx.size > 0:
        est = estimate_cvr(
            clicks=features.clicks[actionable_idx],
            orders=features.orders[actionable_idx],
            cluster_clicks=features.cluster_clicks[actionable_idx],
            cluster_orders=features.cluster_orders[actionable_idx],
            sku_clicks=features.sku_clicks[actionable_idx],
            sku_orders=features.sku_orders[actionable_idx],
            dataset_clicks=features.dataset_clicks[actionable_idx],
            dataset_orders=features.dataset_orders[actionable_idx],
            prior_strength=config.prior_strength,
            pricing_mode=config.pricing_mode,
            rng=rng,
        )

        act_has_orders = features.orders[actionable_idx] > 0
        act_safe_orders = np.where(
            act_has_orders, features.orders[actionable_idx].astype(np.float64), 1.0
        )
        act_aov_cents = np.where(
            act_has_orders,
            features.attributed_revenue_cents[actionable_idx] / act_safe_orders,
            features.price_cents[actionable_idx],
        )
        act_expected_cpc = (
            est.selected_cvr * act_aov_cents * features.margin_fraction[actionable_idx]
        )
        act_raw_bid = act_expected_cpc * config.target_profit_factor

        prior_cvr_all[actionable_idx] = est.prior_cvr
        for pos, orig_idx_np in enumerate(actionable_idx):
            prior_sources_all[int(orig_idx_np)] = est.prior_fallback_sources[pos]
        alpha0_all[actionable_idx] = est.alpha0
        beta0_all[actionable_idx] = est.beta0
        alpha_all[actionable_idx] = est.alpha
        beta_all[actionable_idx] = est.beta
        posterior_mean_all[actionable_idx] = est.posterior_mean
        selected_cvr_all[actionable_idx] = est.selected_cvr
        aov_cents_all[actionable_idx] = act_aov_cents
        expected_cpc_contrib_all[actionable_idx] = act_expected_cpc
        raw_bid_cents_all[actionable_idx] = act_raw_bid

        overflow_mask = ~(np.isfinite(act_raw_bid) & np.isfinite(act_expected_cpc))
        if np.any(overflow_mask):
            for over_pos in np.flatnonzero(overflow_mask):
                orig_idx = int(actionable_idx[int(over_pos)])
                actionable_mask[orig_idx] = False
                has_orders[orig_idx] = False
                code = FailureReason.NONFINITE_NUMERIC.value
                failure_codes[orig_idx] = code
                primary_reasons[orig_idx] = code
                triggered_per_entity[orig_idx] = (code,)
            actionable_idx = np.flatnonzero(actionable_mask)

    if actionable_idx.size > 0:
        gr = apply_guardrails(
            raw_bid_cents=raw_bid_cents_all[actionable_idx],
            previous_bid_cents=features.previous_bid_cents[actionable_idx],
            reference_bid_cents=features.reference_bid_cents[actionable_idx],
            inventory_units=features.inventory_units[actionable_idx],
            avg_daily_sales=features.avg_daily_sales[actionable_idx],
            spend_today_cents=features.spend_today_cents[actionable_idx],
            daily_budget_cents=features.daily_budget_cents[actionable_idx],
            utc_hour=features.decision_hour.hour,
            config=config,
        )

        pre_round_all[actionable_idx] = gr.pre_round_bid_cents
        final_all[actionable_idx] = gr.final_bid_cents

        inv_trace, bud_trace, del_trace, bnd_trace = gr.stage_traces
        inv_before_all[actionable_idx] = inv_trace.before_cents
        inv_after_all[actionable_idx] = inv_trace.after_cents
        inv_affected_all[actionable_idx] = inv_trace.affected_mask

        budget_before_all[actionable_idx] = bud_trace.before_cents
        budget_after_all[actionable_idx] = bud_trace.after_cents
        budget_affected_all[actionable_idx] = bud_trace.affected_mask

        delta_before_all[actionable_idx] = del_trace.before_cents
        delta_after_all[actionable_idx] = del_trace.after_cents
        delta_affected_all[actionable_idx] = del_trace.affected_mask
        delta_bypassed_all[actionable_idx] = del_trace.bypassed_mask

        bounds_before_all[actionable_idx] = bnd_trace.before_cents
        bounds_after_all[actionable_idx] = bnd_trace.after_cents
        bounds_affected_all[actionable_idx] = bnd_trace.affected_mask

        for pos, orig_idx_np in enumerate(actionable_idx):
            orig_idx = int(orig_idx_np)
            primary_reasons[orig_idx] = gr.primary_reasons[pos]
            triggered_per_entity[orig_idx] = gr.triggered_reasons_per_entity[pos]
            bypassed_per_entity[orig_idx] = gr.bypassed_constraints_per_entity[pos]

    records: list[BidDecisionRecord] = []
    for idx in range(n):
        aov_src: Literal["trailing_observations", "sku_price_fallback"] = (
            "trailing_observations" if has_orders[idx] else "sku_price_fallback"
        )
        records.append(
            BidDecisionRecord(
                snapshot_id=features.snapshot_id,
                policy_version=config.policy_version,
                decision_hour=features.decision_hour,
                campaign_id=features.campaign_ids[idx],
                sku_id=features.sku_ids[idx],
                search_term=features.search_terms[idx],
                cluster_id=features.cluster_ids[idx],
                is_actionable=bool(actionable_mask[idx]),
                failure_code=failure_codes[idx],
                trailing_clicks=max(0, int(features.clicks[idx])),
                trailing_orders=max(0, int(features.orders[idx])),
                prior_cvr=float(prior_cvr_all[idx]),
                prior_fallback_source=prior_sources_all[idx],
                alpha0=float(alpha0_all[idx]),
                beta0=float(beta0_all[idx]),
                alpha=float(alpha_all[idx]),
                beta=float(beta_all[idx]),
                posterior_mean=float(posterior_mean_all[idx]),
                selected_cvr=float(selected_cvr_all[idx]),
                pricing_mode=config.pricing_mode,
                aov_cents=_safe_finite(float(aov_cents_all[idx])),
                aov_source=aov_src,
                margin_fraction=_safe_finite(float(features.margin_fraction[idx])),
                target_profit_factor=config.target_profit_factor,
                expected_contribution_per_click_cents=_safe_finite(
                    float(expected_cpc_contrib_all[idx])
                ),
                previous_bid_cents=_safe_finite(float(features.previous_bid_cents[idx])),
                raw_bid_cents=_safe_finite(float(raw_bid_cents_all[idx])),
                inventory_before_cents=float(inv_before_all[idx]),
                inventory_after_cents=float(inv_after_all[idx]),
                budget_before_cents=float(budget_before_all[idx]),
                budget_after_cents=float(budget_after_all[idx]),
                delta_before_cents=float(delta_before_all[idx]),
                delta_after_cents=float(delta_after_all[idx]),
                bounds_before_cents=float(bounds_before_all[idx]),
                bounds_after_cents=float(bounds_after_all[idx]),
                pre_round_bid_cents=float(pre_round_all[idx]),
                final_bid_cents=int(final_all[idx]),
                primary_reason=primary_reasons[idx],
                triggered_reasons=triggered_per_entity[idx],
                bypassed_constraints=bypassed_per_entity[idx],
            )
        )

    stage_traces: tuple[GuardrailStageTrace, ...] = (
        GuardrailStageTrace(
            stage_name="inventory",
            before_cents=inv_before_all,
            after_cents=inv_after_all,
            affected_mask=inv_affected_all,
            bypassed_mask=np.zeros(n, dtype=bool),
        ),
        GuardrailStageTrace(
            stage_name="budget",
            before_cents=budget_before_all,
            after_cents=budget_after_all,
            affected_mask=budget_affected_all,
            bypassed_mask=np.zeros(n, dtype=bool),
        ),
        GuardrailStageTrace(
            stage_name="delta",
            before_cents=delta_before_all,
            after_cents=delta_after_all,
            affected_mask=delta_affected_all,
            bypassed_mask=delta_bypassed_all,
        ),
        GuardrailStageTrace(
            stage_name="bounds",
            before_cents=bounds_before_all,
            after_cents=bounds_after_all,
            affected_mask=bounds_affected_all,
            bypassed_mask=np.zeros(n, dtype=bool),
        ),
    )

    return PolicyEvaluationResult(
        snapshot_id=features.snapshot_id,
        policy_version=config.policy_version,
        decision_hour=features.decision_hour,
        records=tuple(records),
        final_bids_cents=final_all,
        pre_round_bids_cents=pre_round_all,
        raw_bids_cents=np.where(np.isfinite(raw_bid_cents_all), raw_bid_cents_all, 0.0),
        is_actionable=actionable_mask,
        stage_traces=stage_traces,
    )
