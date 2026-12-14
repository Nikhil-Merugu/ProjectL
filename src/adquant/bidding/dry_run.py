from __future__ import annotations

import asyncio
import contextlib
import platform
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray

from adquant.bidding.estimator import derive_policy_hourly_rng
from adquant.bidding.features import load_replay_stepper, validate_snapshot_coverage_for_interval
from adquant.bidding.models import (
    BidDeltaSummary,
    BidDivergenceItem,
    DryRunDiffReport,
    DryRunRequest,
    ObservationalGuardrailImpact,
    PolicyConfig,
    ReplayTimings,
)
from adquant.bidding.policy import evaluate_policy
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import (
    BidDecisionRow,
    ReplayReportRow,
    SnapshotRecord,
    canonical_json_digest,
    ensure_utc,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode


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


def build_diff_report(
    *,
    comparison_run_id: UUID,
    baseline_run_id: UUID,
    candidate_run_id: UUID,
    snapshot_id: UUID,
    baseline_policy_version: str,
    candidate_policy_version: str,
    start_ts: datetime,
    end_ts: datetime,
    entity_count: int,
    baseline_rows: list[BidDecisionRow],
    candidate_rows: list[BidDecisionRow],
    timings: ReplayTimings,
    observational_guardrail_impact: ObservationalGuardrailImpact | None = None,
) -> DryRunDiffReport:
    """Compute deterministic baseline-vs-candidate diff report and top 20 divergences."""
    if len(baseline_rows) != len(candidate_rows):
        raise AdquantError(
            ErrorCode.INCOMPATIBLE_RUNS,
            "Baseline and candidate decision counts do not match",
            details={
                "baseline_rows": len(baseline_rows),
                "candidate_rows": len(candidate_rows),
            },
        )

    b_sorted = sorted(
        baseline_rows,
        key=lambda r: (r.decision_hour, r.campaign_id, r.search_term),
    )
    c_sorted = sorted(
        candidate_rows,
        key=lambda r: (r.decision_hour, r.campaign_id, r.search_term),
    )

    b_primary: Counter[str] = Counter()
    c_primary: Counter[str] = Counter()
    b_triggered: Counter[str] = Counter()
    c_triggered: Counter[str] = Counter()

    deltas: list[float] = []
    delta_fracs: list[float] = []
    divergences: list[BidDivergenceItem] = []
    changed_count = 0

    for b_row, c_row in zip(b_sorted, c_sorted, strict=True):
        if (
            b_row.decision_hour != c_row.decision_hour
            or b_row.campaign_id != c_row.campaign_id
            or b_row.search_term != c_row.search_term
        ):
            raise AdquantError(
                ErrorCode.INCOMPATIBLE_RUNS,
                "Baseline and candidate decision universes do not align",
                details={
                    "baseline_key": [
                        b_row.decision_hour.isoformat(),
                        str(b_row.campaign_id),
                        b_row.search_term,
                    ],
                    "candidate_key": [
                        c_row.decision_hour.isoformat(),
                        str(c_row.campaign_id),
                        c_row.search_term,
                    ],
                },
            )

        b_primary[b_row.primary_reason] += 1
        c_primary[c_row.primary_reason] += 1
        for r in b_row.triggered_reasons:
            b_triggered[r] += 1
        for r in c_row.triggered_reasons:
            c_triggered[r] += 1

        delta = c_row.final_bid_cents - b_row.final_bid_cents
        abs_delta = abs(delta)
        deltas.append(float(delta))
        frac = (
            float(delta) / float(b_row.final_bid_cents)
            if b_row.final_bid_cents > 0
            else 0.0
        )
        delta_fracs.append(frac)

        if delta != 0:
            changed_count += 1
            divergences.append(
                BidDivergenceItem(
                    decision_hour=b_row.decision_hour,
                    campaign_id=b_row.campaign_id,
                    sku_id=b_row.sku_id,
                    search_term=b_row.search_term,
                    baseline_prev_bid_cents=b_row.previous_bid_cents,
                    candidate_prev_bid_cents=c_row.previous_bid_cents,
                    baseline_final_bid_cents=b_row.final_bid_cents,
                    candidate_final_bid_cents=c_row.final_bid_cents,
                    bid_delta_cents=delta,
                    abs_bid_delta_cents=abs_delta,
                    cvr_posterior=c_row.selected_cvr,
                    baseline_reason_code=b_row.primary_reason,
                    candidate_reason_code=c_row.primary_reason,
                )
            )

    if deltas:
        d_arr = np.asarray(deltas, dtype=np.float64)
        f_arr = np.asarray(delta_fracs, dtype=np.float64)
        summary = BidDeltaSummary(
            mean_delta_cents=round(float(np.mean(d_arr)), 6),
            median_delta_cents=round(float(np.median(d_arr)), 6),
            p95_delta_cents=round(float(np.percentile(d_arr, 95)), 6),
            max_abs_delta_cents=round(float(np.max(np.abs(d_arr))), 6),
            mean_delta_fraction=round(float(np.mean(f_arr)), 6),
            median_delta_fraction=round(float(np.median(f_arr)), 6),
            p95_delta_fraction=round(float(np.percentile(f_arr, 95)), 6),
            max_abs_delta_fraction=round(float(np.max(np.abs(f_arr))), 6),
        )
    else:
        summary = BidDeltaSummary(
            mean_delta_cents=0.0,
            median_delta_cents=0.0,
            p95_delta_cents=0.0,
            max_abs_delta_cents=0.0,
            mean_delta_fraction=0.0,
            median_delta_fraction=0.0,
            p95_delta_fraction=0.0,
            max_abs_delta_fraction=0.0,
        )

    divergences.sort(
        key=lambda item: (
            -item.abs_bid_delta_cents,
            item.campaign_id,
            item.search_term,
            item.decision_hour,
        )
    )
    top_20 = divergences[:20]

    report = DryRunDiffReport(
        comparison_run_id=comparison_run_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        snapshot_id=snapshot_id,
        baseline_policy_version=baseline_policy_version,
        candidate_policy_version=candidate_policy_version,
        start_ts=start_ts,
        end_ts=end_ts,
        entity_count=entity_count,
        decision_count=len(b_sorted),
        changed_decision_count=changed_count,
        baseline_reason_histogram=dict(sorted(b_primary.items())),
        candidate_reason_histogram=dict(sorted(c_primary.items())),
        baseline_triggered_histogram=dict(sorted(b_triggered.items())),
        candidate_triggered_histogram=dict(sorted(c_triggered.items())),
        bid_delta_summary=summary,
        top_divergences=top_20,
        observational_guardrail_impact=observational_guardrail_impact,
        canonical_digest="0" * 64,
        timings=timings,
    )
    digest = DryRunDiffReport.compute_canonical_digest(report.canonical_payload())
    return report.model_copy(update={"canonical_digest": digest})


async def run_dry_run(
    request: DryRunRequest,
    *,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> DryRunDiffReport:
    """Execute observational baseline-vs-candidate policy replay on frozen inputs."""
    t_start = time.perf_counter()
    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)

    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        snapshot = await _resolve_sealed_snapshot(pg, cfg, request.snapshot_id)
        raw_start = request.start_ts or snapshot.eval_start_ts
        raw_end = request.end_ts or snapshot.eval_end_ts
        start_ts, end_ts = validate_snapshot_coverage_for_interval(
            snapshot, raw_start, raw_end
        )

        baseline_rec = await pg.get_policy(request.baseline_policy_version)
        candidate_rec = await pg.get_policy(request.candidate_policy_version)
        baseline_cfg = PolicyConfig.from_db_record(baseline_rec)
        candidate_cfg = PolicyConfig.from_db_record(candidate_rec)

        payload_hash = canonical_json_digest(
            {
                "baseline_policy_version": baseline_rec.version,
                "candidate_policy_version": candidate_rec.version,
                "start_ts": start_ts.isoformat(),
                "end_ts": end_ts.isoformat(),
                "snapshot_id": str(snapshot.snapshot_id),
                "random_seed": request.random_seed,
            }
        )
        manifest: dict[str, Any] = {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "rng": "PCG64",
            "root_seed": request.random_seed,
            "baseline_policy_version": baseline_rec.version,
            "baseline_config_digest": baseline_rec.config_digest,
            "candidate_policy_version": candidate_rec.version,
            "candidate_config_digest": candidate_rec.config_digest,
            "snapshot_id": str(snapshot.snapshot_id),
            "start_ts": start_ts.isoformat(),
            "end_ts": end_ts.isoformat(),
            "dtype": "float64",
            "replay_mode": "observational_hourly",
        }

        comparison_run_id = uuid4()
        comp_rec, is_hit = await pg.acquire_run_lock(
            run_id=comparison_run_id,
            run_type="dry_run_comparison",
            snapshot_id=snapshot.snapshot_id,
            start_ts=start_ts,
            end_ts=end_ts,
            random_seed=request.random_seed,
            request_payload_hash=payload_hash,
            idempotency_key=request.idempotency_key,
            reproducibility_manifest=manifest,
        )

        if is_hit:
            stored = await ch.read_replay_report(comp_rec.run_id)
            if stored is None:
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    f"Completed comparison run '{comp_rec.run_id}' has no replay report",
                )
            return DryRunDiffReport.model_validate_json(stored.report_json)

        baseline_run_id = uuid4()
        candidate_run_id = uuid4()
        baseline_registered = False
        candidate_registered = False
        baseline_completed = False
        candidate_completed = False
        b_persisted = 0
        c_persisted = 0

        try:
            await pg.acquire_run_lock(
                run_id=baseline_run_id,
                parent_run_id=comp_rec.run_id,
                run_type="dry_run_policy",
                snapshot_id=snapshot.snapshot_id,
                start_ts=start_ts,
                end_ts=end_ts,
                random_seed=request.random_seed,
                request_payload_hash=f"{payload_hash}:baseline",
                policy_version=baseline_rec.version,
                reproducibility_manifest=manifest,
            )
            baseline_registered = True

            await pg.acquire_run_lock(
                run_id=candidate_run_id,
                parent_run_id=comp_rec.run_id,
                run_type="dry_run_policy",
                snapshot_id=snapshot.snapshot_id,
                start_ts=start_ts,
                end_ts=end_ts,
                random_seed=request.random_seed,
                request_payload_hash=f"{payload_hash}:candidate",
                policy_version=candidate_rec.version,
                reproducibility_manifest=manifest,
            )
            candidate_registered = True

            # Single-pass bounded feature retrieval before entering hour loop
            t_load_start = time.perf_counter()
            stepper = await load_replay_stepper(
                ch_repo=ch,
                snapshot=snapshot,
                start_ts=start_ts,
                end_ts=end_ts,
            )
            feature_load_ms = (time.perf_counter() - t_load_start) * 1000.0

            # Initialize independent recursive previous-bid trajectories from initial_bid_cents
            # and fixed pre-breaker reference bids so sustained budget pacing does not compound.
            t_compute_start = time.perf_counter()
            baseline_prev_bids = stepper.initial_bid_cents.copy()
            candidate_prev_bids = stepper.initial_bid_cents.copy()
            baseline_ref_bids = stepper.initial_bid_cents.copy()
            candidate_ref_bids = stepper.initial_bid_cents.copy()

            baseline_rows: list[BidDecisionRow] = []
            candidate_rows: list[BidDecisionRow] = []
            emerg_ent_hours = 0
            soft_ent_hours = 0
            emerg_spend_cents = 0
            zero_conv_ent_hours = 0
            zero_conv_cuts_vs_base = 0
            zero_conv_spend_cents = 0
            pct_shifts: list[NDArray[np.float64]] = []

            for step_idx in range(stepper.total_eval_hours):
                hour_state = stepper.step_hour(step_idx)
                b_batch = stepper.make_batch(
                    hour_state, baseline_prev_bids, reference_bid_cents=baseline_ref_bids
                )
                c_batch = stepper.make_batch(
                    hour_state, candidate_prev_bids, reference_bid_cents=candidate_ref_bids
                )

                b_rng = derive_policy_hourly_rng(
                    request.random_seed,
                    snapshot.snapshot_id,
                    baseline_cfg.policy_version,
                    hour_state.decision_hour,
                )
                c_rng = derive_policy_hourly_rng(
                    request.random_seed,
                    snapshot.snapshot_id,
                    candidate_cfg.policy_version,
                    hour_state.decision_hour,
                )

                b_eval = evaluate_policy(b_batch, baseline_cfg, b_rng)
                c_eval = evaluate_policy(c_batch, candidate_cfg, c_rng)

                hour_spend = stepper.step_spend_cents(step_idx)
                days_cover = hour_state.inventory_units / np.maximum(
                    hour_state.avg_daily_sales, 0.1
                )
                emerg_mask = c_eval.is_actionable & (
                    days_cover < candidate_cfg.inventory_emergency_days
                )
                soft_mask = (
                    c_eval.is_actionable
                    & (days_cover >= candidate_cfg.inventory_emergency_days)
                    & (days_cover < candidate_cfg.inventory_soft_days)
                )
                zero_conv_mask = (
                    c_eval.is_actionable
                    & (hour_state.clicks >= 10)
                    & (hour_state.orders == 0)
                    & (
                        (c_eval.final_bids_cents.astype(np.float64) < candidate_prev_bids)
                        | (c_eval.final_bids_cents.astype(np.float64) < stepper.initial_bid_cents)
                    )
                )
                zero_conv_vs_base_mask = (
                    c_eval.is_actionable
                    & b_eval.is_actionable
                    & (hour_state.clicks >= 10)
                    & (hour_state.orders == 0)
                    & (c_eval.final_bids_cents < b_eval.final_bids_cents)
                )
                both_eligible = (
                    c_eval.is_actionable & b_eval.is_actionable & (b_eval.final_bids_cents > 0)
                )
                if np.any(both_eligible):
                    b_f = b_eval.final_bids_cents[both_eligible].astype(np.float64)
                    c_f = c_eval.final_bids_cents[both_eligible].astype(np.float64)
                    pct_shifts.append(((c_f - b_f) / b_f) * 100.0)

                emerg_ent_hours += int(np.count_nonzero(emerg_mask))
                soft_ent_hours += int(np.count_nonzero(soft_mask))
                emerg_spend_cents += int(np.sum(hour_spend[emerg_mask]))
                zero_conv_ent_hours += int(np.count_nonzero(zero_conv_mask))
                zero_conv_cuts_vs_base += int(np.count_nonzero(zero_conv_vs_base_mask))
                zero_conv_spend_cents += int(np.sum(hour_spend[zero_conv_mask]))

                baseline_prev_bids = np.where(
                    b_eval.is_actionable,
                    b_eval.final_bids_cents.astype(np.float64),
                    baseline_prev_bids,
                )
                candidate_prev_bids = np.where(
                    c_eval.is_actionable,
                    c_eval.final_bids_cents.astype(np.float64),
                    candidate_prev_bids,
                )
                b_budget_active = b_eval.stage_traces[1].affected_mask
                c_budget_active = c_eval.stage_traces[1].affected_mask
                baseline_ref_bids = np.where(
                    b_eval.is_actionable & (~b_budget_active),
                    b_eval.final_bids_cents.astype(np.float64),
                    baseline_ref_bids,
                )
                candidate_ref_bids = np.where(
                    c_eval.is_actionable & (~c_budget_active),
                    c_eval.final_bids_cents.astype(np.float64),
                    candidate_ref_bids,
                )

                baseline_rows.extend(
                    rec.to_db_row(run_id=baseline_run_id, is_dry_run=True)
                    for rec in b_eval.records
                )
                candidate_rows.extend(
                    rec.to_db_row(run_id=candidate_run_id, is_dry_run=True)
                    for rec in c_eval.records
                )

            all_pct = np.concatenate(pct_shifts) if pct_shifts else np.empty(0, dtype=np.float64)
            guardrail_impact = ObservationalGuardrailImpact(
                zero_order_high_click_bid_cuts=zero_conv_cuts_vs_base,
                zero_conv_high_click_lowered_entity_hours=zero_conv_ent_hours,
                zero_conv_high_click_observed_spend_cents=zero_conv_spend_cents,
                emergency_inventory_entity_hours=emerg_ent_hours,
                soft_inventory_entity_hours=soft_ent_hours,
                low_inventory_protected_hours=emerg_ent_hours + soft_ent_hours,
                emergency_inventory_observed_spend_cents=emerg_spend_cents,
                mean_bid_change_pct=round(float(np.mean(all_pct)), 4) if all_pct.size else 0.0,
                median_bid_change_pct=round(float(np.median(all_pct)), 4) if all_pct.size else 0.0,
                high_click_threshold=10,
                emergency_days_threshold=candidate_cfg.inventory_emergency_days,
                soft_days_threshold=candidate_cfg.inventory_soft_days,
            )
            compute_ms = (time.perf_counter() - t_compute_start) * 1000.0

            t_write_start = time.perf_counter()
            b_ver = await ch.insert_bid_decisions(baseline_run_id, baseline_rows)
            b_persisted = b_ver.verified_rows
            await pg.complete_run(
                run_id=baseline_run_id,
                expected_row_count=len(baseline_rows),
                actual_row_count=b_ver.verified_rows,
                output_checksum=b_ver.checksum,
            )
            baseline_completed = True

            c_ver = await ch.insert_bid_decisions(candidate_run_id, candidate_rows)
            c_persisted = c_ver.verified_rows
            await pg.complete_run(
                run_id=candidate_run_id,
                expected_row_count=len(candidate_rows),
                actual_row_count=c_ver.verified_rows,
                output_checksum=c_ver.checksum,
            )
            candidate_completed = True
            audit_write_ms = (time.perf_counter() - t_write_start) * 1000.0

            t_diff_start = time.perf_counter()
            diff_ms_placeholder = 0.0
            total_ms_placeholder = 0.0
            report = build_diff_report(
                comparison_run_id=comp_rec.run_id,
                baseline_run_id=baseline_run_id,
                candidate_run_id=candidate_run_id,
                snapshot_id=snapshot.snapshot_id,
                baseline_policy_version=baseline_cfg.policy_version,
                candidate_policy_version=candidate_cfg.policy_version,
                start_ts=start_ts,
                end_ts=end_ts,
                entity_count=stepper.entity_count,
                baseline_rows=baseline_rows,
                candidate_rows=candidate_rows,
                observational_guardrail_impact=guardrail_impact,
                timings=ReplayTimings(
                    feature_load_ms=round(feature_load_ms, 3),
                    compute_ms=round(compute_ms, 3),
                    diff_ms=diff_ms_placeholder,
                    audit_write_ms=round(audit_write_ms, 3),
                    total_ms=total_ms_placeholder,
                ),
            )
            diff_ms = (time.perf_counter() - t_diff_start) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            final_report = report.model_copy(
                update={
                    "timings": ReplayTimings(
                        feature_load_ms=round(feature_load_ms, 3),
                        compute_ms=round(compute_ms, 3),
                        diff_ms=round(diff_ms, 3),
                        audit_write_ms=round(audit_write_ms, 3),
                        total_ms=round(total_ms, 3),
                    )
                }
            )

            await ch.insert_replay_report(
                ReplayReportRow(
                    comparison_run_id=comp_rec.run_id,
                    baseline_run_id=baseline_run_id,
                    candidate_run_id=candidate_run_id,
                    snapshot_id=snapshot.snapshot_id,
                    report_version="1.0",
                    report_json=final_report.model_dump_json(),
                    report_checksum=final_report.canonical_digest,
                    created_at=datetime.now(UTC),
                )
            )
            await pg.complete_run(
                run_id=comp_rec.run_id,
                expected_row_count=len(baseline_rows) + len(candidate_rows),
                actual_row_count=b_persisted + c_persisted,
                output_checksum=final_report.canonical_digest,
            )
            return final_report
        except BaseException as exc:
            err_code = (
                exc.code.value
                if isinstance(exc, AdquantError)
                else ErrorCode.DEPENDENCY_UNAVAILABLE.value
            )
            err_msg = str(exc) or exc.__class__.__name__
            if candidate_registered and not candidate_completed:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(
                        pg.fail_run(
                            run_id=candidate_run_id,
                            error_code=err_code,
                            error_message=err_msg,
                            actual_row_count=c_persisted,
                        )
                    )
            if baseline_registered and not baseline_completed:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(
                        pg.fail_run(
                            run_id=baseline_run_id,
                            error_code=err_code,
                            error_message=err_msg,
                            actual_row_count=b_persisted,
                        )
                    )
            with contextlib.suppress(BaseException):
                await asyncio.shield(
                    pg.fail_run(
                        run_id=comp_rec.run_id,
                        error_code=err_code,
                        error_message=err_msg,
                        actual_row_count=b_persisted + c_persisted,
                    )
                )
            raise
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()


async def compare_existing_dry_runs(
    baseline_run_id: UUID,
    candidate_run_id: UUID,
    *,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> DryRunDiffReport:
    """Compare two completed dry-run policy runs after verifying full compatibility."""
    t_start = time.perf_counter()
    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)

    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        base_run = await pg.get_run(baseline_run_id)
        cand_run = await pg.get_run(candidate_run_id)

        if base_run.status != "completed" or cand_run.status != "completed":
            raise AdquantError(
                ErrorCode.INCOMPATIBLE_RUNS,
                "Both runs must have status='completed' before comparison",
                details={
                    "baseline_status": base_run.status,
                    "candidate_status": cand_run.status,
                },
            )
        if base_run.run_type != "dry_run_policy" or cand_run.run_type != "dry_run_policy":
            raise AdquantError(
                ErrorCode.INCOMPATIBLE_RUNS,
                "Both runs must be dry-run policy executions (run_type='dry_run_policy')",
                details={
                    "baseline_run_type": base_run.run_type,
                    "candidate_run_type": cand_run.run_type,
                },
            )
        if base_run.snapshot_id != cand_run.snapshot_id:
            raise AdquantError(
                ErrorCode.INCOMPATIBLE_RUNS,
                "Runs belong to different snapshots and cannot be compared",
                details={
                    "baseline_snapshot_id": str(base_run.snapshot_id),
                    "candidate_snapshot_id": str(cand_run.snapshot_id),
                },
            )
        if base_run.start_ts != cand_run.start_ts or base_run.end_ts != cand_run.end_ts:
            raise AdquantError(
                ErrorCode.INCOMPATIBLE_RUNS,
                "Runs cover different evaluation intervals and cannot be compared",
                details={
                    "baseline_interval": [
                        base_run.start_ts.isoformat(),
                        base_run.end_ts.isoformat(),
                    ],
                    "candidate_interval": [
                        cand_run.start_ts.isoformat(),
                        cand_run.end_ts.isoformat(),
                    ],
                },
            )

        if cand_run.policy_version is None:
            raise AdquantError(
                ErrorCode.INCOMPATIBLE_RUNS,
                "Candidate run is missing policy_version",
                details={"candidate_run_id": str(candidate_run_id)},
            )
        cand_policy = PolicyConfig.from_db_record(await pg.get_policy(cand_run.policy_version))

        t_load = time.perf_counter()
        baseline_rows = await ch.read_bid_decisions(baseline_run_id)
        candidate_rows = await ch.read_bid_decisions(candidate_run_id)
        tel = await ch.read_hourly_telemetry_arrays(
            base_run.snapshot_id, base_run.start_ts, base_run.end_ts
        )
        op = await ch.read_operational_snapshots_arrays(
            base_run.snapshot_id, base_run.start_ts, base_run.end_ts
        )
        eu = await ch.read_entity_universe_arrays(base_run.snapshot_id)
        load_ms = (time.perf_counter() - t_load) * 1000.0

        init_bid_map: dict[tuple[UUID, str], float] = {
            (eu.campaign_ids[i], eu.search_terms[i]): float(eu.initial_bid_cents[i])
            for i in range(len(eu.campaign_ids))
        }
        spend_map: dict[tuple[datetime, UUID, str], int] = {}
        for i in range(len(tel.hour_ts)):
            k = (ensure_utc(tel.hour_ts[i]), tel.campaign_ids[i], tel.search_terms[i])
            spend_map[k] = spend_map.get(k, 0) + int(tel.spend_cents[i])

        cover_map: dict[tuple[datetime, str, UUID], float] = {}
        for i in range(len(op.effective_hour_ts)):
            inv = float(op.inventory_units[i])
            sales = max(float(op.avg_daily_sales[i]), 0.1)
            cover_map[(ensure_utc(op.effective_hour_ts[i]), op.sku_ids[i], op.campaign_ids[i])] = (
                inv / sales
            )

        base_by_key: dict[tuple[datetime, UUID, str], BidDecisionRow] = {
            (ensure_utc(b.decision_hour), b.campaign_id, b.search_term): b for b in baseline_rows
        }
        emerg_hrs = 0
        soft_hrs = 0
        emerg_spend = 0
        zc_hrs = 0
        zc_cuts_vs_base = 0
        zc_spend = 0
        stored_pct_shifts: list[float] = []
        for row in candidate_rows:
            if not row.is_actionable:
                continue
            hr = ensure_utc(row.decision_hour)
            b_match = base_by_key.get((hr, row.campaign_id, row.search_term))
            obs_spend = spend_map.get((hr, row.campaign_id, row.search_term), 0)
            days_cover = cover_map.get((hr, row.sku_id, row.campaign_id))
            if days_cover is not None:
                if days_cover < cand_policy.inventory_emergency_days:
                    emerg_hrs += 1
                    emerg_spend += obs_spend
                elif days_cover < cand_policy.inventory_soft_days:
                    soft_hrs += 1
            init_bid = init_bid_map.get((row.campaign_id, row.search_term), row.previous_bid_cents)
            if (
                row.trailing_clicks >= 10
                and row.trailing_orders == 0
                and (
                    float(row.final_bid_cents) < row.previous_bid_cents
                    or float(row.final_bid_cents) < init_bid
                )
            ):
                zc_hrs += 1
                zc_spend += obs_spend
            if b_match is not None and b_match.is_actionable and b_match.final_bid_cents > 0:
                delta_num = float(row.final_bid_cents) - float(b_match.final_bid_cents)
                stored_pct_shifts.append((delta_num / float(b_match.final_bid_cents)) * 100.0)
                if (
                    row.trailing_clicks >= 10
                    and row.trailing_orders == 0
                    and row.final_bid_cents < b_match.final_bid_cents
                ):
                    zc_cuts_vs_base += 1

        pct_arr = np.asarray(stored_pct_shifts, dtype=np.float64)
        stored_impact = ObservationalGuardrailImpact(
            zero_order_high_click_bid_cuts=zc_cuts_vs_base,
            zero_conv_high_click_lowered_entity_hours=zc_hrs,
            zero_conv_high_click_observed_spend_cents=zc_spend,
            emergency_inventory_entity_hours=emerg_hrs,
            soft_inventory_entity_hours=soft_hrs,
            low_inventory_protected_hours=emerg_hrs + soft_hrs,
            emergency_inventory_observed_spend_cents=emerg_spend,
            mean_bid_change_pct=round(float(np.mean(pct_arr)), 4) if pct_arr.size else 0.0,
            median_bid_change_pct=round(float(np.median(pct_arr)), 4) if pct_arr.size else 0.0,
            high_click_threshold=10,
            emergency_days_threshold=cand_policy.inventory_emergency_days,
            soft_days_threshold=cand_policy.inventory_soft_days,
        )

        entity_count = len({(r.campaign_id, r.search_term) for r in baseline_rows})
        t_diff = time.perf_counter()
        report = build_diff_report(
            comparison_run_id=uuid4(),
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            snapshot_id=base_run.snapshot_id,
            baseline_policy_version=base_run.policy_version or "unknown",
            candidate_policy_version=cand_run.policy_version or "unknown",
            start_ts=base_run.start_ts,
            end_ts=base_run.end_ts,
            entity_count=entity_count,
            baseline_rows=baseline_rows,
            candidate_rows=candidate_rows,
            observational_guardrail_impact=stored_impact,
            timings=ReplayTimings(
                feature_load_ms=round(load_ms, 3),
                compute_ms=0.0,
                diff_ms=0.0,
                audit_write_ms=0.0,
                total_ms=0.0,
            ),
        )
        diff_ms = (time.perf_counter() - t_diff) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return report.model_copy(
            update={
                "timings": ReplayTimings(
                    feature_load_ms=round(load_ms, 3),
                    compute_ms=0.0,
                    diff_ms=round(diff_ms, 3),
                    audit_write_ms=0.0,
                    total_ms=round(total_ms, 3),
                )
            }
        )
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()
