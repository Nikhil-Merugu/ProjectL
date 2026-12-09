from __future__ import annotations

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID

from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import BidDecisionRow, ensure_utc
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.models import BidExplanationResult
from adquant.metrics.validators import (
    AccessContext,
    validate_decision_hour,
    validate_search_term,
    validate_sku_id,
    validate_uuid,
)

_Q_DELTA = Decimal("0.0001")


def build_bid_explanation(row: BidDecisionRow) -> BidExplanationResult:
    """Reconstruct complete stored bid explanation from a single audit log row."""
    bid_delta = (
        Decimal(row.final_bid_cents) - Decimal(str(row.previous_bid_cents))
    ).quantize(_Q_DELTA, rounding=ROUND_HALF_UP)

    return BidExplanationResult(
        run_id=row.run_id,
        snapshot_id=row.snapshot_id,
        policy_version=row.policy_version,
        decision_hour=ensure_utc(row.decision_hour),
        campaign_id=row.campaign_id,
        sku_id=row.sku_id,
        search_term=row.search_term,
        cluster_id=row.cluster_id,
        is_dry_run=row.is_dry_run,
        is_actionable=row.is_actionable,
        failure_code=row.failure_code,
        trailing_clicks=row.trailing_clicks,
        trailing_orders=row.trailing_orders,
        cluster_cvr=row.cluster_cvr,
        prior_fallback_source=row.prior_source,
        alpha0=row.prior_alpha0,
        beta0=row.prior_beta0,
        alpha=row.posterior_alpha,
        beta=row.posterior_beta,
        selected_cvr=row.selected_cvr,
        pricing_mode=row.pricing_mode,
        aov_cents=row.aov_cents,
        aov_source=row.aov_source,
        margin_fraction=row.margin_fraction,
        target_profit_factor=row.target_profit_factor,
        expected_contribution_per_click_cents=row.expected_contribution_per_click_cents,
        previous_bid_cents=row.previous_bid_cents,
        raw_bid_cents=row.raw_bid_cents,
        inventory_before_cents=row.inventory_before_cents,
        inventory_after_cents=row.inventory_after_cents,
        budget_before_cents=row.budget_before_cents,
        budget_after_cents=row.budget_after_cents,
        delta_before_cents=row.delta_before_cents,
        delta_after_cents=row.delta_after_cents,
        bounds_before_cents=row.bounds_before_cents,
        bounds_after_cents=row.bounds_after_cents,
        pre_round_bid_cents=row.pre_round_bid_cents,
        final_bid_cents=row.final_bid_cents,
        bid_delta_cents=bid_delta,
        primary_reason=row.primary_reason,
        triggered_reasons=list(row.triggered_reasons),
        bypassed_constraints=list(row.bypassed_constraints),
    )


async def explain_bid(
    *,
    sku_id: str,
    search_term: str,
    decision_hour: datetime | str,
    campaign_id: UUID | str | None = None,
    run_id: UUID | str | None = None,
    access_context: AccessContext | None = None,
    settings: Settings | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> BidExplanationResult:
    """Reconstruct an exact stored bid decision, refusing ambiguous multi-match lookups."""
    valid_sku = validate_sku_id(sku_id)
    valid_term = validate_search_term(search_term)
    valid_hour = validate_decision_hour(decision_hour)
    cid = (
        validate_uuid(campaign_id, field_name="campaign_id")
        if campaign_id is not None
        else None
    )
    rid = validate_uuid(run_id, field_name="run_id") if run_id is not None else None

    # Enforce AccessContext BEFORE querying storage so unauthorized IDs are never leaked
    ctx = access_context or AccessContext.local_unrestricted()
    ctx.authorize_sku(valid_sku)
    if cid is not None:
        ctx.authorize_campaign(cid)
    if rid is not None:
        ctx.authorize_run(rid)

    cfg = settings or get_settings()
    _pg, ch, _owns_pg, owns_ch = resolve_pg_ch(cfg, ch_repo=ch_repo)
    if owns_ch:
        ch.open()

    try:
        matches = await ch.query_bid_decisions_for_attribution(
            sku_id=valid_sku,
            search_term=valid_term,
            decision_hour=valid_hour,
            campaign_id=cid,
            run_id=rid,
        )

        # Restrict visible rows to authorized scope without leaking unauthorized IDs
        authorized_matches = [
            row
            for row in matches
            if (
                ctx.allowed_campaign_ids is None
                or row.campaign_id in ctx.allowed_campaign_ids
            )
            and (ctx.allowed_run_ids is None or row.run_id in ctx.allowed_run_ids)
        ]

        if not authorized_matches:
            if matches:
                raise AdquantError(
                    ErrorCode.UNAUTHORIZED,
                    "Caller is not authorized to access matching bid decisions",
                )
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                "No bid decision found for the requested identity",
                details={
                    "sku_id": valid_sku,
                    "search_term": valid_term,
                    "decision_hour": valid_hour.isoformat(),
                },
            )

        if len(authorized_matches) > 1:
            distinct_campaigns = {r.campaign_id for r in authorized_matches}
            distinct_runs = {r.run_id for r in authorized_matches}
            required_selectors: list[str] = []
            if len(distinct_campaigns) > 1:
                required_selectors.append("campaign_id")
            if len(distinct_runs) > 1:
                required_selectors.append("run_id")
            if not required_selectors:
                required_selectors.extend(["campaign_id", "run_id"])

            raise AdquantError(
                ErrorCode.AMBIGUOUS_ATTRIBUTION,
                (
                    f"Ambiguous bid attribution: {len(authorized_matches)} stored decisions "
                    f"matched; specify {', '.join(required_selectors)}"
                ),
                details={
                    "match_count": len(authorized_matches),
                    "distinct_campaigns": len(distinct_campaigns),
                    "distinct_runs": len(distinct_runs),
                    "required_selectors": required_selectors,
                },
            )

        return build_bid_explanation(authorized_matches[0])
    finally:
        if owns_ch:
            ch.close()
