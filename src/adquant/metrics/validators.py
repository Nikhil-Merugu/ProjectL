from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from uuid import UUID

from adquant.db.models import SnapshotRecord, ensure_utc
from adquant.errors import AdquantError, ErrorCode

MAX_ANALYTICS_WINDOW_DAYS = 90


@dataclass(frozen=True, slots=True)
class AccessContext:
    """Entity-level access scope checked before querying storage or returning IDs."""

    allowed_campaign_ids: frozenset[UUID] | None = None
    allowed_sku_ids: frozenset[str] | None = None
    allowed_run_ids: frozenset[UUID] | None = None
    allowed_snapshot_ids: frozenset[UUID] | None = None

    @classmethod
    def local_unrestricted(cls) -> AccessContext:
        return cls()

    def authorize_campaign(self, campaign_id: UUID) -> None:
        if (
            self.allowed_campaign_ids is not None
            and campaign_id not in self.allowed_campaign_ids
        ):
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Caller is not authorized to access the requested campaign",
            )

    def authorize_sku(self, sku_id: str) -> None:
        if self.allowed_sku_ids is not None and sku_id not in self.allowed_sku_ids:
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Caller is not authorized to access the requested SKU",
            )

    def authorize_run(self, run_id: UUID) -> None:
        if self.allowed_run_ids is not None and run_id not in self.allowed_run_ids:
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Caller is not authorized to access the requested run",
            )

    def authorize_snapshot(self, snapshot_id: UUID) -> None:
        if (
            self.allowed_snapshot_ids is not None
            and snapshot_id not in self.allowed_snapshot_ids
        ):
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Caller is not authorized to access the requested snapshot",
            )

    def is_entity_authorized(self, campaign_id: UUID, sku_id: str) -> bool:
        if (
            self.allowed_campaign_ids is not None
            and campaign_id not in self.allowed_campaign_ids
        ):
            return False
        return not (self.allowed_sku_ids is not None and sku_id not in self.allowed_sku_ids)

    def snapshot_in_scope(self, snapshot: SnapshotRecord) -> bool:
        """Return True if snapshot is visible under snapshot/campaign access scope."""
        if (
            self.allowed_snapshot_ids is not None
            and snapshot.snapshot_id not in self.allowed_snapshot_ids
        ):
            return False
        if self.allowed_campaign_ids is not None:
            cnames = snapshot.manifest_json.get("campaign_names")
            if isinstance(cnames, dict) and cnames:
                allowed_str = {str(cid) for cid in self.allowed_campaign_ids}
                if not any(cid in allowed_str for cid in cnames):
                    return False
            elif self.allowed_snapshot_ids is None:
                return False
        return True


def validate_uuid(value: UUID | str, *, field_name: str) -> UUID:
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str) or not value:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{field_name} must be a valid UUID",
            details={"field": field_name},
        )
    try:
        return UUID(value)
    except ValueError as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid UUID for {field_name}",
            details={"field": field_name, "value": value},
        ) from exc


def validate_search_term(value: str) -> str:
    """Validate literal case-sensitive search_term without lowercasing or trimming."""
    if not isinstance(value, str) or len(value) == 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "search_term must be a non-empty literal string",
            details={"field": "search_term"},
        )
    return value


def validate_sku_id(value: str) -> str:
    if not isinstance(value, str) or len(value) == 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "sku_id must be a non-empty string",
            details={"field": "sku_id"},
        )
    return value


def validate_anomaly_threshold(threshold_sigma: float) -> float:
    if (
        isinstance(threshold_sigma, bool)
        or not isinstance(threshold_sigma, (int, float))
        or not math.isfinite(float(threshold_sigma))
        or float(threshold_sigma) <= 0.0
    ):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "threshold_sigma must be a finite positive number",
            details={"threshold_sigma": threshold_sigma},
        )
    return float(threshold_sigma)


def validate_decision_hour(value: datetime | str) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Invalid ISO-8601 decision_hour: {value!r}",
            ) from exc
    else:
        parsed = value

    try:
        utc_dt = ensure_utc(parsed)
    except ValueError as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "decision_hour must be timezone-aware UTC",
        ) from exc

    if utc_dt.minute != 0 or utc_dt.second != 0 or utc_dt.microsecond != 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "decision_hour must be aligned to an exact UTC hour",
            details={"decision_hour": utc_dt.isoformat()},
        )
    return utc_dt


def normalize_time_interval(
    *,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    max_days: int = MAX_ANALYTICS_WINDOW_DAYS,
    observed_cutoff_ts: datetime | None = None,
    require_hour_alignment: bool = False,
) -> tuple[datetime, datetime]:
    """Normalize UTC [start_ts, end_ts) or inclusive calendar [start_date, end_date]."""
    has_ts = start_ts is not None or end_ts is not None
    has_date = start_date is not None or end_date is not None

    if has_ts and has_date:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Provide either (start_ts, end_ts) or (start_date, end_date), not both",
        )
    if not has_ts and not has_date:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Time window is required: provide (start_ts, end_ts) or (start_date, end_date)",
        )

    if has_ts:
        if start_ts is None or end_ts is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Both start_ts and end_ts must be provided together",
            )
        try:
            s_utc = ensure_utc(start_ts)
            e_utc = ensure_utc(end_ts)
        except ValueError as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "start_ts and end_ts must be timezone-aware UTC timestamps",
            ) from exc
        if require_hour_alignment and (
            s_utc.minute != 0
            or s_utc.second != 0
            or s_utc.microsecond != 0
            or e_utc.minute != 0
            or e_utc.second != 0
            or e_utc.microsecond != 0
        ):
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "start_ts and end_ts must be aligned to exact UTC hours",
            )
    else:
        if start_date is None or end_date is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Both start_date and end_date must be provided together",
            )
        if isinstance(start_date, datetime) or isinstance(end_date, datetime):
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "start_date and end_date must be calendar date objects, not datetimes",
            )
        if start_date > end_date:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "start_date cannot be after end_date",
                details={
                    "start_date": start_date.isoformat(),
                    "end_date": end_date.isoformat(),
                },
            )
        s_utc = datetime(start_date.year, start_date.month, start_date.day, tzinfo=UTC)
        next_day = end_date + timedelta(days=1)
        e_utc = datetime(next_day.year, next_day.month, next_day.day, tzinfo=UTC)

    if s_utc >= e_utc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "start_ts must be strictly before end_ts",
            details={"start_ts": s_utc.isoformat(), "end_ts": e_utc.isoformat()},
        )

    if (e_utc - s_utc) > timedelta(days=max_days):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Requested window cannot exceed {max_days} days",
            details={
                "start_ts": s_utc.isoformat(),
                "end_ts": e_utc.isoformat(),
                "max_days": max_days,
            },
        )

    if observed_cutoff_ts is not None:
        cutoff_utc = ensure_utc(observed_cutoff_ts)
        if e_utc > cutoff_utc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Requested observed-data window extends beyond available observed cutoff",
                details={
                    "end_ts": e_utc.isoformat(),
                    "observed_cutoff_ts": cutoff_utc.isoformat(),
                },
            )

    return s_utc, e_utc
