from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID

from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.models import CampaignHourlyFinancialRow, SnapshotRecord, ensure_utc
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.models import METRIC_VERSION, ProfitabilityResult
from adquant.metrics.validators import (
    AccessContext,
    normalize_time_interval,
    validate_uuid,
)

_Q_RATIO = Decimal("0.000001")
_Q_CPC = Decimal("0.0001")
_Q_CENT = Decimal("1")


async def _resolve_sealed_snapshot(
    pg: PostgresRepository, settings: Settings, requested_snapshot_id: UUID | None
) -> SnapshotRecord:
    if requested_snapshot_id is not None:
        return await pg.verify_snapshot_sealed(requested_snapshot_id)

    try:
        parsed = UUID(settings.default_snapshot_id)
    except ValueError:
        parsed = None

    if parsed is not None:
        return await pg.verify_snapshot_sealed(parsed)
    return await pg.get_latest_sealed_snapshot()


def compute_profitability_from_rows(
    *,
    campaign_id: UUID,
    snapshot_id: UUID,
    start_ts: datetime,
    end_ts: datetime,
    rows: Sequence[CampaignHourlyFinancialRow],
) -> ProfitabilityResult:
    """Compute exact Decimal financial metrics by aggregating before dividing."""
    total_spend = 0
    total_revenue = 0
    total_clicks = 0
    total_orders = 0
    total_impressions = 0
    gross_contribution = Decimal("0")

    for row in rows:
        total_spend += row.spend_cents
        total_revenue += row.revenue_cents
        total_clicks += row.clicks
        total_orders += row.orders
        total_impressions += row.impressions
        gross_contribution += Decimal(row.revenue_cents) * Decimal(
            str(row.historical_margin_fraction)
        )

    contribution_profit_dec = gross_contribution - Decimal(total_spend)
    contribution_profit_cents = int(
        contribution_profit_dec.quantize(_Q_CENT, rounding=ROUND_HALF_UP)
    )

    undefined_metrics: list[str] = []

    if total_revenue > 0:
        acos: Decimal | None = (Decimal(total_spend) / Decimal(total_revenue)).quantize(
            _Q_RATIO, rounding=ROUND_HALF_UP
        )
    else:
        acos = None
        undefined_metrics.append("acos: total attributed revenue_cents is 0")

    if total_spend > 0:
        roas: Decimal | None = (Decimal(total_revenue) / Decimal(total_spend)).quantize(
            _Q_RATIO, rounding=ROUND_HALF_UP
        )
    else:
        roas = None
        undefined_metrics.append("roas: total spend_cents is 0")

    if total_clicks > 0:
        effective_cpc_cents: Decimal | None = (
            Decimal(total_spend) / Decimal(total_clicks)
        ).quantize(_Q_CPC, rounding=ROUND_HALF_UP)
    else:
        effective_cpc_cents = None
        undefined_metrics.append("effective_cpc_cents: total clicks is 0")

    insufficient_data = len(rows) == 0

    return ProfitabilityResult(
        campaign_id=campaign_id,
        snapshot_id=snapshot_id,
        start_ts=ensure_utc(start_ts),
        end_ts=ensure_utc(end_ts),
        metric_version=METRIC_VERSION,
        spend_cents=total_spend,
        revenue_cents=total_revenue,
        contribution_profit_cents=contribution_profit_cents,
        clicks=total_clicks,
        orders=total_orders,
        impressions=total_impressions,
        acos=acos,
        roas=roas,
        effective_cpc_cents=effective_cpc_cents,
        insufficient_data=insufficient_data,
        undefined_metrics=undefined_metrics,
    )


async def get_campaign_profitability(
    *,
    campaign_id: UUID | str,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    snapshot_id: UUID | str | None = None,
    access_context: AccessContext | None = None,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> ProfitabilityResult:
    """Compute campaign profitability using frozen historical margins and Decimal math."""
    cid = validate_uuid(campaign_id, field_name="campaign_id")
    snap_uuid = (
        validate_uuid(snapshot_id, field_name="snapshot_id")
        if snapshot_id is not None
        else None
    )

    # Enforce access permissions BEFORE touching any database or disclosing existence
    ctx = access_context or AccessContext.local_unrestricted()
    ctx.authorize_campaign(cid)

    # Validate interval syntax early (cutoff checked again after snapshot lookup)
    s_utc, e_utc = normalize_time_interval(
        start_ts=start_ts,
        end_ts=end_ts,
        start_date=start_date,
        end_date=end_date,
    )

    cfg = settings or get_settings()
    owns_pg = pg_repo is None
    owns_ch = ch_repo is None
    pg = pg_repo or PostgresRepository(cfg)
    ch = ch_repo or ClickHouseRepository(cfg)

    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        snapshot = await _resolve_sealed_snapshot(pg, cfg, snap_uuid)
        s_utc, e_utc = normalize_time_interval(
            start_ts=s_utc,
            end_ts=e_utc,
            observed_cutoff_ts=snapshot.attribution_cutoff_ts,
        )

        exists = await ch.campaign_exists_in_snapshot(snapshot.snapshot_id, cid)
        if not exists:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Campaign '{cid}' was not found in snapshot '{snapshot.snapshot_id}'",
                details={"campaign_id": str(cid), "snapshot_id": str(snapshot.snapshot_id)},
            )

        rows = await ch.read_campaign_hourly_financials(
            snapshot.snapshot_id, cid, s_utc, e_utc
        )
        return compute_profitability_from_rows(
            campaign_id=cid,
            snapshot_id=snapshot.snapshot_id,
            start_ts=s_utc,
            end_ts=e_utc,
            rows=rows,
        )
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()
