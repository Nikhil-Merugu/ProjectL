from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal
from uuid import UUID

from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.models import CampaignHourlySpendRow, SnapshotRecord, ensure_utc
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.models import (
    AnomalyEvent,
    AnomalyMetricEvaluation,
    HourAnomalyDiagnostics,
    SpendAnomalyResult,
)
from adquant.metrics.validators import (
    AccessContext,
    normalize_time_interval,
    validate_anomaly_threshold,
    validate_uuid,
)

DEFAULT_ANOMALY_THRESHOLD_SIGMA = 2.5
MIN_REFERENCE_OBSERVATIONS = 7
REFERENCE_LOOKBACK_DAYS = 14

_Q_STAT = Decimal("0.0001")
_Q_Z = Decimal("0.000001")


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


def evaluate_metric_against_reference(
    *,
    metric: Literal["spend_cents", "effective_cpc_cents"],
    observed_value: Decimal | None,
    reference_values: Sequence[Decimal],
    threshold_sigma: float = DEFAULT_ANOMALY_THRESHOLD_SIGMA,
) -> AnomalyMetricEvaluation:
    """Evaluate a single metric against its 14-day same-hour baseline using population stddev."""
    sample_count = len(reference_values)
    if observed_value is None:
        return AnomalyMetricEvaluation(
            metric=metric,
            observed_value=None,
            reference_mean=None,
            reference_pop_stddev=None,
            valid_sample_count=sample_count,
            z_score=None,
            is_anomaly=False,
            statistic_status="undefined_observed",
        )

    if sample_count < MIN_REFERENCE_OBSERVATIONS:
        return AnomalyMetricEvaluation(
            metric=metric,
            observed_value=observed_value.quantize(_Q_STAT, rounding=ROUND_HALF_UP),
            reference_mean=None,
            reference_pop_stddev=None,
            valid_sample_count=sample_count,
            z_score=None,
            is_anomaly=False,
            statistic_status="insufficient_samples",
        )

    n_dec = Decimal(sample_count)
    mean_val = sum(reference_values, Decimal("0")) / n_dec
    variance = (
        sum(((v - mean_val) ** 2 for v in reference_values), Decimal("0")) / n_dec
    )

    if variance == Decimal("0"):
        return AnomalyMetricEvaluation(
            metric=metric,
            observed_value=observed_value.quantize(_Q_STAT, rounding=ROUND_HALF_UP),
            reference_mean=mean_val.quantize(_Q_STAT, rounding=ROUND_HALF_UP),
            reference_pop_stddev=Decimal("0.0000"),
            valid_sample_count=sample_count,
            z_score=None,
            is_anomaly=False,
            statistic_status="zero_variance",
        )

    pop_stddev = variance.sqrt()
    z_score = (observed_value - mean_val) / pop_stddev
    threshold_dec = Decimal(str(threshold_sigma))
    is_anomaly = z_score > threshold_dec

    return AnomalyMetricEvaluation(
        metric=metric,
        observed_value=observed_value.quantize(_Q_STAT, rounding=ROUND_HALF_UP),
        reference_mean=mean_val.quantize(_Q_STAT, rounding=ROUND_HALF_UP),
        reference_pop_stddev=pop_stddev.quantize(_Q_STAT, rounding=ROUND_HALF_UP),
        valid_sample_count=sample_count,
        z_score=z_score.quantize(_Q_Z, rounding=ROUND_HALF_UP),
        is_anomaly=is_anomaly,
        statistic_status="defined",
    )


def detect_anomalies_from_hourly_data(
    *,
    campaign_id: UUID,
    snapshot_id: UUID,
    start_ts: datetime,
    end_ts: datetime,
    coverage_start_ts: datetime,
    hourly_rows: Sequence[CampaignHourlySpendRow],
    reasons_by_hour: Mapping[datetime, Sequence[str]],
    threshold_sigma: float = DEFAULT_ANOMALY_THRESHOLD_SIGMA,
) -> SpendAnomalyResult:
    """Detect positive spend & effective CPC anomalies against 14-day same-UTC-hour baselines."""
    s_utc = ensure_utc(start_ts)
    e_utc = ensure_utc(end_ts)
    cov_start = ensure_utc(coverage_start_ts)

    # Index observed telemetry by UTC hour; missing hours inside sealed coverage mean 0 activity
    by_hour: dict[datetime, tuple[int, int]] = {}
    for row in hourly_rows:
        hr = ensure_utc(row.hour_ts)
        prev_spend, prev_clicks = by_hour.get(hr, (0, 0))
        by_hour[hr] = (prev_spend + row.spend_cents, prev_clicks + row.clicks)

    anomalies: list[AnomalyEvent] = []
    diagnostics: list[HourAnomalyDiagnostics] = []
    undefined_count = 0

    total_hours = int((e_utc - s_utc).total_seconds() // 3600)
    for step in range(total_hours):
        target_hour = s_utc + timedelta(hours=step)
        obs_spend, obs_clicks = by_hour.get(target_hour, (0, 0))
        obs_spend_dec = Decimal(obs_spend)
        obs_cpc_dec: Decimal | None = (
            Decimal(obs_spend) / Decimal(obs_clicks) if obs_clicks > 0 else None
        )

        # Gather same UTC hour over previous 14 days (strictly excluding target_hour)
        spend_refs: list[Decimal] = []
        cpc_refs: list[Decimal] = []
        for day_offset in range(1, REFERENCE_LOOKBACK_DAYS + 1):
            ref_hour = target_hour - timedelta(days=day_offset)
            if ref_hour < cov_start:
                continue
            ref_spend, ref_clicks = by_hour.get(ref_hour, (0, 0))
            spend_refs.append(Decimal(ref_spend))
            if ref_clicks > 0:
                cpc_refs.append(Decimal(ref_spend) / Decimal(ref_clicks))

        spend_eval = evaluate_metric_against_reference(
            metric="spend_cents",
            observed_value=obs_spend_dec,
            reference_values=spend_refs,
            threshold_sigma=threshold_sigma,
        )
        cpc_eval = evaluate_metric_against_reference(
            metric="effective_cpc_cents",
            observed_value=obs_cpc_dec,
            reference_values=cpc_refs,
            threshold_sigma=threshold_sigma,
        )

        if spend_eval.statistic_status != "defined":
            undefined_count += 1
        if cpc_eval.statistic_status != "defined":
            undefined_count += 1

        context_reasons = sorted({str(r) for r in reasons_by_hour.get(target_hour, ())})
        diagnostics.append(
            HourAnomalyDiagnostics(
                hour_ts=target_hour,
                spend=spend_eval,
                effective_cpc=cpc_eval,
                audit_context_reasons=context_reasons,
            )
        )

        for ev in (spend_eval, cpc_eval):
            if (
                ev.is_anomaly
                and ev.observed_value is not None
                and ev.reference_mean is not None
                and ev.reference_pop_stddev is not None
                and ev.z_score is not None
            ):
                anomalies.append(
                    AnomalyEvent(
                        hour_ts=target_hour,
                        metric=ev.metric,
                        observed_value=ev.observed_value,
                        reference_mean=ev.reference_mean,
                        reference_pop_stddev=ev.reference_pop_stddev,
                        valid_sample_count=ev.valid_sample_count,
                        z_score=ev.z_score,
                        audit_context_reasons=context_reasons,
                    )
                )

    return SpendAnomalyResult(
        campaign_id=campaign_id,
        snapshot_id=snapshot_id,
        start_ts=s_utc,
        end_ts=e_utc,
        threshold_sigma=threshold_sigma,
        evaluated_hours=total_hours,
        anomalies=anomalies,
        hour_diagnostics=diagnostics,
        undefined_statistic_count=undefined_count,
    )


async def detect_spend_anomalies(
    *,
    campaign_id: UUID | str,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    threshold_sigma: float = DEFAULT_ANOMALY_THRESHOLD_SIGMA,
    snapshot_id: UUID | str | None = None,
    access_context: AccessContext | None = None,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> SpendAnomalyResult:
    """Detect spend and effective CPC positive anomalies with contextual audit reason codes."""
    cid = validate_uuid(campaign_id, field_name="campaign_id")
    sigma_threshold = validate_anomaly_threshold(threshold_sigma)
    snap_uuid = (
        validate_uuid(snapshot_id, field_name="snapshot_id")
        if snapshot_id is not None
        else None
    )

    # Enforce AccessContext BEFORE touching storage
    ctx = access_context or AccessContext.local_unrestricted()
    ctx.authorize_campaign(cid)

    s_utc, e_utc = normalize_time_interval(
        start_ts=start_ts,
        end_ts=end_ts,
        start_date=start_date,
        end_date=end_date,
        require_hour_alignment=True,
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
            require_hour_alignment=True,
        )

        exists = await ch.campaign_exists_in_snapshot(snapshot.snapshot_id, cid)
        if not exists:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Campaign '{cid}' was not found in snapshot '{snapshot.snapshot_id}'",
                details={"campaign_id": str(cid), "snapshot_id": str(snapshot.snapshot_id)},
            )

        lookback_start = max(
            ensure_utc(snapshot.warmup_start_ts),
            s_utc - timedelta(days=REFERENCE_LOOKBACK_DAYS),
        )
        hourly_rows = await ch.read_campaign_hourly_spend_and_clicks(
            snapshot.snapshot_id, cid, lookback_start, e_utc
        )
        reasons_by_hour = await ch.read_campaign_hourly_decision_reasons(
            snapshot.snapshot_id, cid, s_utc, e_utc
        )

        return detect_anomalies_from_hourly_data(
            campaign_id=cid,
            snapshot_id=snapshot.snapshot_id,
            start_ts=s_utc,
            end_ts=e_utc,
            coverage_start_ts=snapshot.warmup_start_ts,
            hourly_rows=hourly_rows,
            reasons_by_hour=reasons_by_hour,
            threshold_sigma=sigma_threshold,
        )
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()
