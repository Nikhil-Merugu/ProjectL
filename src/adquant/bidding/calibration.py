from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from adquant.bidding.estimator import FIXED_FALLBACK_CVR, estimate_cvr
from adquant.bidding.models import (
    CalibrationBin,
    CalibrationReport,
    ModelCalibrationSummary,
    PriorSensitivityPoint,
    RelativeImprovementSummary,
    StratumCalibrationMetrics,
)
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import (
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    SnapshotRecord,
    ensure_utc,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.validators import AccessContext

_LOG_LOSS_EPS = 1e-6
DEFAULT_PRIOR_STRENGTH_SWEEP: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0)


def compute_split_timestamp(
    start_ts: datetime,
    end_ts: datetime,
    split_ratio: float = 0.7,
) -> datetime:
    """Compute a deterministic UTC-hour cutoff timestamp T_split in (start_ts, end_ts)."""
    if not math.isfinite(split_ratio) or not (0.1 <= split_ratio <= 0.9):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"split_ratio must be in [0.1, 0.9], got {split_ratio}",
            details={"split_ratio": split_ratio},
        )
    s_utc = ensure_utc(start_ts)
    e_utc = ensure_utc(end_ts)
    total_hours = int((e_utc - s_utc).total_seconds() // 3600)
    if total_hours < 2:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Snapshot telemetry window must span at least 2 hours for a temporal holdout split",
            details={"start_ts": s_utc.isoformat(), "end_ts": e_utc.isoformat()},
        )
    train_hours = max(1, min(total_hours - 1, math.floor(total_hours * split_ratio)))
    return s_utc + timedelta(hours=train_hours)


def _compute_stratum_metrics(
    *,
    stratum: Literal["all", "thin_data", "high_volume"],
    preds: NDArray[np.float64],
    holdout_clicks: NDArray[np.int64],
    holdout_orders: NDArray[np.int64],
    mask: NDArray[np.bool_],
) -> StratumCalibrationMetrics:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return StratumCalibrationMetrics(
            stratum=stratum,
            entity_count=0,
            total_holdout_clicks=0,
            total_holdout_orders=0,
            brier_score=0.0,
            log_loss=0.0,
            mae=0.0,
            rmse=0.0,
            ece=0.0,
            mean_predicted_cvr=0.0,
            mean_realized_cvr=0.0,
            reliability_bins=[],
        )

    p_hat = preds[idx].astype(np.float64)
    n_i = holdout_clicks[idx].astype(np.float64)
    k_i = holdout_orders[idx].astype(np.float64)
    p_real = k_i / n_i
    total_clicks = float(np.sum(n_i))
    total_orders = int(np.sum(holdout_orders[idx]))

    diff = p_hat - p_real
    brier = float(np.sum(n_i * (diff * diff)) / total_clicks)
    mae = float(np.sum(n_i * np.abs(diff)) / total_clicks)
    rmse = math.sqrt(brier)

    p_clip = np.clip(p_hat, _LOG_LOSS_EPS, 1.0 - _LOG_LOSS_EPS)
    ll_terms = -(k_i * np.log(p_clip) + (n_i - k_i) * np.log(1.0 - p_clip))
    log_loss = float(np.sum(ll_terms) / total_clicks)

    mean_pred = float(np.sum(n_i * p_hat) / total_clicks)
    mean_real = float(np.sum(k_i) / total_clicks)

    # Reliability bins (quantile-based deciles for >=50 entities, quintiles for smaller strata)
    n_bins_target = 10 if idx.size >= 50 else min(5, int(idx.size))
    order = np.argsort(p_hat, kind="mergesort")
    chunks = np.array_split(order, n_bins_target)

    bins: list[CalibrationBin] = []
    ece_acc = 0.0
    for b_idx, chunk in enumerate(chunks):
        if chunk.size == 0:
            continue
        b_preds = p_hat[chunk]
        b_n = n_i[chunk]
        b_k = k_i[chunk]
        b_clicks = float(np.sum(b_n))
        b_mean_pred = float(np.sum(b_n * b_preds) / b_clicks)
        b_mean_real = float(np.sum(b_k) / b_clicks)
        gap = abs(b_mean_pred - b_mean_real)
        ece_acc += (b_clicks / total_clicks) * gap
        bins.append(
            CalibrationBin(
                bin_index=b_idx,
                lower_bound=round(float(np.min(b_preds)), 6),
                upper_bound=round(float(np.max(b_preds)), 6),
                entity_count=int(chunk.size),
                total_holdout_clicks=round(b_clicks),
                mean_predicted_cvr=round(b_mean_pred, 6),
                mean_realized_cvr=round(b_mean_real, 6),
                abs_calibration_gap=round(gap, 6),
            )
        )

    return StratumCalibrationMetrics(
        stratum=stratum,
        entity_count=int(idx.size),
        total_holdout_clicks=round(total_clicks),
        total_holdout_orders=total_orders,
        brier_score=round(brier, 8),
        log_loss=round(log_loss, 8),
        mae=round(mae, 8),
        rmse=round(rmse, 8),
        ece=round(ece_acc, 8),
        mean_predicted_cvr=round(mean_pred, 6),
        mean_realized_cvr=round(mean_real, 6),
        reliability_bins=bins,
    )


def _pct_reduction(baseline_val: float, model_val: float) -> float:
    if baseline_val <= 0.0:
        return 0.0
    return round(((baseline_val - model_val) / baseline_val) * 100.0, 4)


def evaluate_cvr_calibration_from_arrays(
    *,
    snapshot: SnapshotRecord,
    universe: EntityUniverseArrays,
    telemetry: HourlyTelemetryArrays,
    split_ratio: float = 0.7,
    thin_click_threshold: int = 10,
    access_context: AccessContext | None = None,
) -> CalibrationReport:
    """Pure, deterministic out-of-sample CVR holdout evaluation with zero future leakage.

    Partitions ``telemetry`` strictly at ``T_split``:
    - Estimation window: ``[train_start_ts, T_split)``
    - Holdout evaluation window: ``[T_split, holdout_end_ts)`` (entities with ``n_holdout >= 1``)
    """
    train_start_ts = ensure_utc(snapshot.warmup_start_ts)
    holdout_end_ts = ensure_utc(snapshot.eval_end_ts)
    split_ts = compute_split_timestamp(train_start_ts, holdout_end_ts, split_ratio=split_ratio)
    (
        tr_c,
        tr_o,
        loo_clu_c,
        loo_clu_o,
        loo_sku_c,
        loo_sku_o,
        loo_ds_c,
        loo_ds_o,
        ho_c,
        ho_o,
    ) = _prepare_calibration_split_arrays(
        snapshot=snapshot,
        universe=universe,
        telemetry=telemetry,
        split_ratio=split_ratio,
        thin_click_threshold=thin_click_threshold,
        access_context=access_context,
    )
    m = tr_c.size

    # 1. Naive empirical baseline: k_train / n_train (0.0 when n_train == 0)
    naive_preds = np.where(tr_c > 0, tr_o.astype(np.float64) / np.maximum(tr_c, 1), 0.0)

    # 2. Global pooled prior (no SKU/cluster hierarchy; leave-one-out dataset mean)
    global_preds = np.where(
        loo_ds_c > 0,
        loo_ds_o.astype(np.float64) / np.maximum(loo_ds_c, 1),
        FIXED_FALLBACK_CVR,
    )

    # 3. Hierarchical Empirical-Bayes posterior v1 (M = 20)
    hb_v1_preds = estimate_cvr(
        clicks=tr_c,
        orders=tr_o,
        cluster_clicks=loo_clu_c,
        cluster_orders=loo_clu_o,
        sku_clicks=loo_sku_c,
        sku_orders=loo_sku_o,
        dataset_clicks=loo_ds_c,
        dataset_orders=loo_ds_o,
        prior_strength=20.0,
        pricing_mode="posterior_mean",
    ).posterior_mean

    # 4. Hierarchical Empirical-Bayes posterior v2 (M = 40)
    hb_v2_preds = estimate_cvr(
        clicks=tr_c,
        orders=tr_o,
        cluster_clicks=loo_clu_c,
        cluster_orders=loo_clu_o,
        sku_clicks=loo_sku_c,
        sku_orders=loo_sku_o,
        dataset_clicks=loo_ds_c,
        dataset_orders=loo_ds_o,
        prior_strength=40.0,
        pricing_mode="posterior_mean",
    ).posterior_mean

    all_mask = np.ones(m, dtype=bool)
    thin_mask = tr_c < thin_click_threshold
    high_mask = ~thin_mask

    model_specs: list[
        tuple[
            Literal[
                "naive_empirical",
                "global_pooled",
                "hierarchical_bayes_v1",
                "hierarchical_bayes_v2",
            ],
            str,
            float | None,
            NDArray[np.float64],
        ]
    ] = [
        ("naive_empirical", "Naive Empirical (orders / clicks)", None, naive_preds),
        ("global_pooled", "Global Pooled Prior (dataset mean)", None, global_preds),
        ("hierarchical_bayes_v1", "Hierarchical Bayes v1 (M=20)", 20.0, hb_v1_preds),
        ("hierarchical_bayes_v2", "Hierarchical Bayes v2 (M=40)", 40.0, hb_v2_preds),
    ]

    model_summaries: list[ModelCalibrationSummary] = []
    for name, label, strength, preds in model_specs:
        model_summaries.append(
            ModelCalibrationSummary(
                model_name=name,
                display_label=label,
                prior_strength=strength,
                all_entities=_compute_stratum_metrics(
                    stratum="all",
                    preds=preds,
                    holdout_clicks=ho_c,
                    holdout_orders=ho_o,
                    mask=all_mask,
                ),
                thin_data=_compute_stratum_metrics(
                    stratum="thin_data",
                    preds=preds,
                    holdout_clicks=ho_c,
                    holdout_orders=ho_o,
                    mask=thin_mask,
                ),
                high_volume=_compute_stratum_metrics(
                    stratum="high_volume",
                    preds=preds,
                    holdout_clicks=ho_c,
                    holdout_orders=ho_o,
                    mask=high_mask,
                ),
            )
        )

    naive_summary = model_summaries[0]
    p_real_all = ho_o.astype(np.float64) / ho_c.astype(np.float64)
    naive_sq_err = (naive_preds - p_real_all) ** 2
    thin_idx = np.flatnonzero(thin_mask)

    improvements: list[RelativeImprovementSummary] = []
    for summary, (_, _, _, preds) in zip(model_summaries[1:], model_specs[1:], strict=True):
        if thin_idx.size > 0:
            model_sq_err = (preds[thin_idx] - p_real_all[thin_idx]) ** 2
            wins = int(np.count_nonzero(model_sq_err < naive_sq_err[thin_idx]))
            win_rate = round((wins / float(thin_idx.size)) * 100.0, 2)
        else:
            win_rate = 0.0

        improvements.append(
            RelativeImprovementSummary(
                model_name=summary.model_name,
                all_brier_reduction_pct=_pct_reduction(
                    naive_summary.all_entities.brier_score, summary.all_entities.brier_score
                ),
                all_log_loss_reduction_pct=_pct_reduction(
                    naive_summary.all_entities.log_loss, summary.all_entities.log_loss
                ),
                thin_brier_reduction_pct=_pct_reduction(
                    naive_summary.thin_data.brier_score, summary.thin_data.brier_score
                ),
                thin_log_loss_reduction_pct=_pct_reduction(
                    naive_summary.thin_data.log_loss, summary.thin_data.log_loss
                ),
                thin_entity_win_rate_pct=win_rate,
            )
        )

    return CalibrationReport(
        snapshot_id=snapshot.snapshot_id,
        profile=snapshot.profile,
        split_ratio=split_ratio,
        thin_click_threshold=thin_click_threshold,
        train_start_ts=train_start_ts,
        split_ts=split_ts,
        holdout_end_ts=holdout_end_ts,
        evaluated_entity_count=m,
        thin_entity_count=int(np.count_nonzero(thin_mask)),
        high_volume_entity_count=int(np.count_nonzero(high_mask)),
        total_holdout_clicks=int(np.sum(ho_c)),
        total_holdout_orders=int(np.sum(ho_o)),
        models=model_summaries,
        improvements_vs_naive=improvements,
    )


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


async def evaluate_cvr_calibration(
    *,
    snapshot_id: UUID | None = None,
    split_ratio: float = 0.7,
    thin_click_threshold: int = 10,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context: AccessContext | None = None,
) -> CalibrationReport:
    """Run out-of-sample chronological CVR holdout evaluation on any sealed snapshot."""
    ctx = access_context or AccessContext.local_unrestricted()
    if snapshot_id is not None:
        ctx.authorize_snapshot(snapshot_id)

    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)

    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        snapshot = await _resolve_sealed_snapshot(pg, cfg, snapshot_id)
        ctx.authorize_snapshot(snapshot.snapshot_id)
        universe = await ch.read_entity_universe_arrays(snapshot.snapshot_id)
        telemetry = await ch.read_hourly_telemetry_arrays(
            snapshot.snapshot_id,
            ensure_utc(snapshot.warmup_start_ts),
            ensure_utc(snapshot.eval_end_ts),
        )
        return evaluate_cvr_calibration_from_arrays(
            snapshot=snapshot,
            universe=universe,
            telemetry=telemetry,
            split_ratio=split_ratio,
            thin_click_threshold=thin_click_threshold,
            access_context=ctx,
        )
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()


def _prepare_calibration_split_arrays(
    *,
    snapshot: SnapshotRecord,
    universe: EntityUniverseArrays,
    telemetry: HourlyTelemetryArrays,
    split_ratio: float,
    thin_click_threshold: int,
    access_context: AccessContext | None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    if thin_click_threshold < 1:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"thin_click_threshold must be >= 1, got {thin_click_threshold}",
        )
    ctx = access_context or AccessContext.local_unrestricted()
    ctx.authorize_snapshot(snapshot.snapshot_id)
    has_entity_scope = (
        ctx.allowed_campaign_ids is not None or ctx.allowed_sku_ids is not None
    )
    authorized_entities: set[tuple[UUID, str]] | None = None
    if has_entity_scope:
        authorized_entities = {
            (universe.campaign_ids[u_idx], universe.search_terms[u_idx])
            for u_idx in range(len(universe.campaign_ids))
            if ctx.is_entity_authorized(
                universe.campaign_ids[u_idx], universe.sku_ids[u_idx]
            )
        }
        if not authorized_entities:
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Caller is not authorized to access entities in the requested snapshot",
            )

    train_start_ts = ensure_utc(snapshot.warmup_start_ts)
    holdout_end_ts = ensure_utc(snapshot.eval_end_ts)
    split_ts = compute_split_timestamp(train_start_ts, holdout_end_ts, split_ratio=split_ratio)

    train_ent_clicks: dict[tuple[UUID, str], int] = {}
    train_ent_orders: dict[tuple[UUID, str], int] = {}
    train_clu_clicks: dict[tuple[str, str], int] = {}
    train_clu_orders: dict[tuple[str, str], int] = {}
    train_sku_clicks: dict[str, int] = {}
    train_sku_orders: dict[str, int] = {}
    train_ds_clicks = 0
    train_ds_orders = 0
    holdout_ent_clicks: dict[tuple[UUID, str], int] = {}
    holdout_ent_orders: dict[tuple[UUID, str], int] = {}

    for idx, raw_hr in enumerate(telemetry.hour_ts):
        hr = ensure_utc(raw_hr)
        if hr < train_start_ts or hr >= holdout_end_ts:
            continue
        cid = telemetry.campaign_ids[idx]
        term = telemetry.search_terms[idx]
        clk = int(telemetry.clicks[idx])
        ord_cnt = int(telemetry.orders[idx])
        ent_key = (cid, term)
        if authorized_entities is not None and ent_key not in authorized_entities:
            continue

        if hr < split_ts:
            sku_id = telemetry.sku_ids[idx]
            clu_key = (sku_id, telemetry.cluster_ids[idx])
            train_ent_clicks[ent_key] = train_ent_clicks.get(ent_key, 0) + clk
            train_ent_orders[ent_key] = train_ent_orders.get(ent_key, 0) + ord_cnt
            train_clu_clicks[clu_key] = train_clu_clicks.get(clu_key, 0) + clk
            train_clu_orders[clu_key] = train_clu_orders.get(clu_key, 0) + ord_cnt
            train_sku_clicks[sku_id] = train_sku_clicks.get(sku_id, 0) + clk
            train_sku_orders[sku_id] = train_sku_orders.get(sku_id, 0) + ord_cnt
            train_ds_clicks += clk
            train_ds_orders += ord_cnt
        else:
            holdout_ent_clicks[ent_key] = holdout_ent_clicks.get(ent_key, 0) + clk
            holdout_ent_orders[ent_key] = holdout_ent_orders.get(ent_key, 0) + ord_cnt

    n_universe = len(universe.campaign_ids)
    eval_indices = [
        u_idx
        for u_idx in range(n_universe)
        if (
            authorized_entities is None
            or (universe.campaign_ids[u_idx], universe.search_terms[u_idx])
            in authorized_entities
        )
        and holdout_ent_clicks.get((universe.campaign_ids[u_idx], universe.search_terms[u_idx]), 0)
        >= 1
    ]
    eval_indices.sort(
        key=lambda u_idx: (universe.campaign_ids[u_idx], universe.search_terms[u_idx])
    )
    m = len(eval_indices)
    if m == 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "No entities with holdout clicks >= 1 found after split timestamp",
            details={"snapshot_id": str(snapshot.snapshot_id), "split_ts": split_ts.isoformat()},
        )

    tr_c = np.empty(m, dtype=np.int64)
    tr_o = np.empty(m, dtype=np.int64)
    loo_clu_c = np.empty(m, dtype=np.int64)
    loo_clu_o = np.empty(m, dtype=np.int64)
    loo_sku_c = np.empty(m, dtype=np.int64)
    loo_sku_o = np.empty(m, dtype=np.int64)
    loo_ds_c = np.empty(m, dtype=np.int64)
    loo_ds_o = np.empty(m, dtype=np.int64)
    ho_c = np.empty(m, dtype=np.int64)
    ho_o = np.empty(m, dtype=np.int64)

    for pos, u_idx in enumerate(eval_indices):
        cid = universe.campaign_ids[u_idx]
        term = universe.search_terms[u_idx]
        sku_id = universe.sku_ids[u_idx]
        clu_key = (sku_id, universe.cluster_ids[u_idx])
        ent_key = (cid, term)

        ec = train_ent_clicks.get(ent_key, 0)
        eo = train_ent_orders.get(ent_key, 0)
        tr_c[pos] = ec
        tr_o[pos] = eo
        cc = max(0, train_clu_clicks.get(clu_key, 0) - ec)
        co = min(cc, max(0, train_clu_orders.get(clu_key, 0) - eo))
        sc = max(0, train_sku_clicks.get(sku_id, 0) - ec)
        so = min(sc, max(0, train_sku_orders.get(sku_id, 0) - eo))
        dc = max(0, train_ds_clicks - ec)
        do = min(dc, max(0, train_ds_orders - eo))
        loo_clu_c[pos], loo_clu_o[pos] = cc, co
        loo_sku_c[pos], loo_sku_o[pos] = sc, so
        loo_ds_c[pos], loo_ds_o[pos] = dc, do
        ho_c[pos] = holdout_ent_clicks[ent_key]
        ho_o[pos] = holdout_ent_orders.get(ent_key, 0)

    return (
        tr_c,
        tr_o,
        loo_clu_c,
        loo_clu_o,
        loo_sku_c,
        loo_sku_o,
        loo_ds_c,
        loo_ds_o,
        ho_c,
        ho_o,
    )


def evaluate_prior_strength_sensitivity_from_arrays(
    *,
    snapshot: SnapshotRecord,
    universe: EntityUniverseArrays,
    telemetry: HourlyTelemetryArrays,
    prior_strengths: Sequence[float] = DEFAULT_PRIOR_STRENGTH_SWEEP,
    split_ratio: float = 0.7,
    thin_click_threshold: int = 10,
    access_context: AccessContext | None = None,
) -> list[PriorSensitivityPoint]:
    """Sweep empirical-Bayes prior strength M to quantify bias-variance across click strata."""
    if not prior_strengths:
        raise AdquantError(ErrorCode.INVALID_INPUT, "prior_strengths must be non-empty")
    for strength in prior_strengths:
        if not math.isfinite(strength) or strength <= 0.0:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Each prior_strength must be finite and > 0, got {strength}",
            )

    (
        tr_c,
        tr_o,
        loo_clu_c,
        loo_clu_o,
        loo_sku_c,
        loo_sku_o,
        loo_ds_c,
        loo_ds_o,
        ho_c,
        ho_o,
    ) = _prepare_calibration_split_arrays(
        snapshot=snapshot,
        universe=universe,
        telemetry=telemetry,
        split_ratio=split_ratio,
        thin_click_threshold=thin_click_threshold,
        access_context=access_context,
    )
    m = tr_c.size
    all_mask = np.ones(m, dtype=bool)
    thin_mask = tr_c < thin_click_threshold
    high_mask = ~thin_mask

    naive_preds = np.where(tr_c > 0, tr_o.astype(np.float64) / np.maximum(tr_c, 1), 0.0)
    naive_thin = _compute_stratum_metrics(
        stratum="thin_data",
        preds=naive_preds,
        holdout_clicks=ho_c,
        holdout_orders=ho_o,
        mask=thin_mask,
    )
    naive_high = _compute_stratum_metrics(
        stratum="high_volume",
        preds=naive_preds,
        holdout_clicks=ho_c,
        holdout_orders=ho_o,
        mask=high_mask,
    )

    points: list[PriorSensitivityPoint] = []
    for strength in prior_strengths:
        preds = estimate_cvr(
            clicks=tr_c,
            orders=tr_o,
            cluster_clicks=loo_clu_c,
            cluster_orders=loo_clu_o,
            sku_clicks=loo_sku_c,
            sku_orders=loo_sku_o,
            dataset_clicks=loo_ds_c,
            dataset_orders=loo_ds_o,
            prior_strength=float(strength),
            pricing_mode="posterior_mean",
        ).posterior_mean
        all_m = _compute_stratum_metrics(
            stratum="all",
            preds=preds,
            holdout_clicks=ho_c,
            holdout_orders=ho_o,
            mask=all_mask,
        )
        thin_m = _compute_stratum_metrics(
            stratum="thin_data",
            preds=preds,
            holdout_clicks=ho_c,
            holdout_orders=ho_o,
            mask=thin_mask,
        )
        high_m = _compute_stratum_metrics(
            stratum="high_volume",
            preds=preds,
            holdout_clicks=ho_c,
            holdout_orders=ho_o,
            mask=high_mask,
        )
        points.append(
            PriorSensitivityPoint(
                prior_strength=float(strength),
                all_entities=all_m,
                thin_data=thin_m,
                high_volume=high_m,
                thin_brier_reduction_pct=_pct_reduction(naive_thin.brier_score, thin_m.brier_score),
                thin_log_loss_reduction_pct=_pct_reduction(naive_thin.log_loss, thin_m.log_loss),
                high_volume_brier_reduction_pct=_pct_reduction(
                    naive_high.brier_score, high_m.brier_score
                ),
                high_volume_log_loss_reduction_pct=_pct_reduction(
                    naive_high.log_loss, high_m.log_loss
                ),
            )
        )
    return points


async def evaluate_prior_strength_sensitivity(
    *,
    snapshot_id: UUID | None = None,
    prior_strengths: Sequence[float] = DEFAULT_PRIOR_STRENGTH_SWEEP,
    split_ratio: float = 0.7,
    thin_click_threshold: int = 10,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context: AccessContext | None = None,
) -> list[PriorSensitivityPoint]:
    """Run out-of-sample prior-strength M sensitivity sweep on any sealed snapshot."""
    ctx = access_context or AccessContext.local_unrestricted()
    if snapshot_id is not None:
        ctx.authorize_snapshot(snapshot_id)

    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)
    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()
    try:
        snapshot = await _resolve_sealed_snapshot(pg, cfg, snapshot_id)
        ctx.authorize_snapshot(snapshot.snapshot_id)
        universe = await ch.read_entity_universe_arrays(snapshot.snapshot_id)
        telemetry = await ch.read_hourly_telemetry_arrays(
            snapshot.snapshot_id,
            ensure_utc(snapshot.warmup_start_ts),
            ensure_utc(snapshot.eval_end_ts),
        )
        return evaluate_prior_strength_sensitivity_from_arrays(
            snapshot=snapshot,
            universe=universe,
            telemetry=telemetry,
            prior_strengths=prior_strengths,
            split_ratio=split_ratio,
            thin_click_threshold=thin_click_threshold,
            access_context=ctx,
        )
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()
