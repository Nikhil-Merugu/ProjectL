from __future__ import annotations

import asyncio
import contextlib
import hashlib
import platform
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Literal
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from adquant.bidding.estimator import derive_hourly_rng
from adquant.bidding.features import (
    load_frozen_features_for_hour,
    validate_snapshot_coverage_for_hour,
)
from adquant.bidding.models import PolicyConfig
from adquant.bidding.policy import evaluate_policy
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import (
    BidDecisionRow,
    SnapshotRecord,
    canonical_json_digest,
    ensure_utc,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode


class BiddingRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_hour: datetime
    policy_version: str = Field(default="v1", min_length=1)
    snapshot_id: UUID | None = None
    campaign_ids: list[UUID] | None = None
    random_seed: int = Field(default=42, ge=0)
    idempotency_key: str | None = Field(default=None, min_length=1)
    prior_run_id: UUID | None = None

    @field_validator("decision_hour")
    @classmethod
    def check_utc_hour_aligned(cls, value: datetime) -> datetime:
        utc_dt = ensure_utc(value)
        if utc_dt.minute != 0 or utc_dt.second != 0 or utc_dt.microsecond != 0:
            raise ValueError("decision_hour must be aligned to an exact UTC hour")
        return utc_dt


class BiddingRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: UUID
    status: Literal["completed"] = "completed"
    execution_mode: Literal["recommendation_only"] = "recommendation_only"
    policy_version: str
    snapshot_id: UUID
    decision_hour: datetime
    entities_evaluated: int
    decisions_persisted: int
    non_actionable_count: int
    decision_checksum: str
    primary_reason_histogram: dict[str, int]
    triggered_reason_histogram: dict[str, int]
    idempotent_replay: bool = False


def _build_result_from_db_rows(
    *,
    run_id: UUID,
    policy_version: str,
    snapshot_id: UUID,
    decision_hour: datetime,
    rows: list[BidDecisionRow],
    checksum: str,
    idempotent_replay: bool,
) -> BiddingRunResult:
    primary_counts = Counter(r.primary_reason for r in rows)
    triggered_counts: Counter[str] = Counter()
    non_actionable = 0
    for r in rows:
        if not r.is_actionable:
            non_actionable += 1
        for reason in r.triggered_reasons:
            triggered_counts[reason] += 1

    return BiddingRunResult(
        run_id=run_id,
        policy_version=policy_version,
        snapshot_id=snapshot_id,
        decision_hour=decision_hour,
        entities_evaluated=len(rows),
        decisions_persisted=len(rows),
        non_actionable_count=non_actionable,
        decision_checksum=checksum,
        primary_reason_histogram=dict(sorted(primary_counts.items())),
        triggered_reason_histogram=dict(sorted(triggered_counts.items())),
        idempotent_replay=idempotent_replay,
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


async def run_bidding(
    request: BiddingRunRequest,
    *,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> BiddingRunResult:
    """Execute audited single-hour bid recommendations (recommendation-only)."""
    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)

    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        snapshot = await _resolve_sealed_snapshot(pg, cfg, request.snapshot_id)
        hour_utc = validate_snapshot_coverage_for_hour(snapshot, request.decision_hour)
        policy_rec = await pg.get_policy(request.policy_version)
        policy_cfg = PolicyConfig.from_db_record(policy_rec)

        campaign_filter = set(request.campaign_ids) if request.campaign_ids is not None else None
        payload_hash = canonical_json_digest(
            {
                "decision_hour": hour_utc.isoformat(),
                "policy_version": policy_rec.version,
                "snapshot_id": str(snapshot.snapshot_id),
                "campaign_ids": sorted(str(c) for c in campaign_filter)
                if campaign_filter is not None
                else None,
                "random_seed": request.random_seed,
                "prior_run_id": str(request.prior_run_id)
                if request.prior_run_id is not None
                else None,
            }
        )
        hourly_seed_digest = hashlib.sha256(
            f"{request.random_seed}|{snapshot.snapshot_id}|{hour_utc.isoformat()}".encode()
        ).hexdigest()

        manifest: dict[str, Any] = {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "rng": "PCG64",
            "root_seed": request.random_seed,
            "hourly_seed_digest": hourly_seed_digest,
            "policy_version": policy_rec.version,
            "config_digest": policy_rec.config_digest,
            "snapshot_id": str(snapshot.snapshot_id),
            "decision_hour": hour_utc.isoformat(),
            "dtype": "float64",
            "execution_mode": "recommendation_only",
        }

        run_id = uuid4()
        run_rec, is_hit = await pg.acquire_run_lock(
            run_id=run_id,
            run_type="bidding",
            snapshot_id=snapshot.snapshot_id,
            start_ts=hour_utc,
            end_ts=hour_utc + timedelta(hours=1),
            random_seed=request.random_seed,
            request_payload_hash=payload_hash,
            policy_version=policy_rec.version,
            idempotency_key=request.idempotency_key,
            reproducibility_manifest=manifest,
        )

        if is_hit:
            existing_rows = await ch.read_bid_decisions(run_rec.run_id)
            return _build_result_from_db_rows(
                run_id=run_rec.run_id,
                policy_version=policy_rec.version,
                snapshot_id=snapshot.snapshot_id,
                decision_hour=hour_utc,
                rows=existing_rows,
                checksum=run_rec.output_checksum or "",
                idempotent_replay=True,
            )

        persisted_count = 0
        try:
            previous_bids_override: dict[tuple[UUID, str], float] | None = None
            if request.prior_run_id is not None:
                prior_run = await pg.get_run(request.prior_run_id)
                if prior_run.status != "completed" or prior_run.snapshot_id != snapshot.snapshot_id:
                    raise AdquantError(
                        ErrorCode.INCOMPATIBLE_RUNS,
                        "prior_run_id must be a completed run on the same snapshot",
                        details={"prior_run_id": str(request.prior_run_id)},
                    )
                previous_bids_override = await ch.read_prior_run_bids(
                    request.prior_run_id, hour_utc - timedelta(hours=1)
                )

            features = await load_frozen_features_for_hour(
                ch_repo=ch,
                snapshot=snapshot,
                decision_hour=hour_utc,
                previous_bids_override=previous_bids_override,
                campaign_ids_filter=campaign_filter,
            )

            rng = derive_hourly_rng(request.random_seed, snapshot.snapshot_id, hour_utc)
            eval_res = evaluate_policy(features, policy_cfg, rng)
            db_rows = [
                rec.to_db_row(run_id=run_rec.run_id, is_dry_run=False)
                for rec in eval_res.records
            ]

            ver = await ch.insert_bid_decisions(run_rec.run_id, db_rows)
            persisted_count = ver.verified_rows

            await pg.complete_run(
                run_id=run_rec.run_id,
                expected_row_count=len(db_rows),
                actual_row_count=ver.verified_rows,
                output_checksum=ver.checksum,
            )

            return _build_result_from_db_rows(
                run_id=run_rec.run_id,
                policy_version=policy_rec.version,
                snapshot_id=snapshot.snapshot_id,
                decision_hour=hour_utc,
                rows=db_rows,
                checksum=ver.checksum,
                idempotent_replay=False,
            )
        except BaseException as exc:
            err_code = (
                exc.code.value
                if isinstance(exc, AdquantError)
                else ErrorCode.DEPENDENCY_UNAVAILABLE.value
            )
            with contextlib.suppress(BaseException):
                await asyncio.shield(
                    pg.fail_run(
                        run_id=run_rec.run_id,
                        error_code=err_code,
                        error_message=str(exc) or exc.__class__.__name__,
                        actual_row_count=persisted_count,
                    )
                )
            raise
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()
