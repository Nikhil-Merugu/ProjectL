from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import socket
import tempfile
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import UUID

import numpy as np

from adquant.config import Settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    CampaignRecord,
    EntityUniverseArrays,
    EntityUniverseRow,
    HourlyTelemetryArrays,
    HourlyTelemetryRow,
    OperationalSnapshotArrays,
    OperationalSnapshotRow,
    PolicyConfig,
    PolicyRecord,
    ReplayReportRow,
    RunRecord,
    SkuRecord,
    SnapshotRecord,
    SnapshotShockRow,
    compute_decision_checksum,
    compute_telemetry_checksum,
    ensure_utc,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode

_ORIG_PG_OPEN = PostgresRepository.open
_ORIG_CH_OPEN = ClickHouseRepository.open

_DEFAULT_V1 = PolicyConfig(prior_strength=20, target_profit_factor=0.8)
_DEFAULT_V2 = PolicyConfig(prior_strength=40, target_profit_factor=0.7)
_VALID_RUN_TYPES: tuple[Literal["bidding", "dry_run_policy", "dry_run_comparison"], ...] = (
    "bidding",
    "dry_run_policy",
    "dry_run_comparison",
)


def _default_policies() -> dict[str, PolicyRecord]:
    now = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    return {
        "v1": PolicyRecord(
            policy_id=UUID("00000000-0000-0000-0000-000000000001"),
            version="v1",
            name="Default Bayesian v1",
            config=_DEFAULT_V1,
            config_digest=_DEFAULT_V1.digest(),
            is_active=True,
            created_at=now,
        ),
        "v2": PolicyRecord(
            policy_id=UUID("00000000-0000-0000-0000-000000000002"),
            version="v2",
            name="Conservative High-Shrinkage v2",
            config=_DEFAULT_V2,
            config_digest=_DEFAULT_V2.digest(),
            is_active=True,
            created_at=now,
        ),
    }


def _tcp_port_open(host: str, port: int, *, timeout: float = 0.25) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    except OSError:
        return False
    finally:
        sock.close()


def _parse_pg_host_port(pg_dsn: str) -> tuple[str, int]:
    try:
        parsed = urlparse(pg_dsn)
        host = parsed.hostname or "127.0.0.1"
        port = int(parsed.port or 5432)
        return host, port
    except Exception:
        return "127.0.0.1", 5432


class LocalSessionStore:
    """Thread-safe local session store mimicking Control + Analytics/Audit planes without Docker."""

    def __init__(self, session_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._session_path = session_path
        self._loaded = session_path is None
        self.skus: dict[str, SkuRecord] = {}
        self.campaigns: dict[UUID, CampaignRecord] = {}
        self.policies: dict[str, PolicyRecord] = _default_policies()
        self.snapshots: dict[UUID, SnapshotRecord] = {}
        self.runs: dict[UUID, RunRecord] = {}
        self.entity_universe: dict[UUID, list[EntityUniverseRow]] = {}
        self.operational_snapshots: dict[UUID, list[OperationalSnapshotRow]] = {}
        self.hourly_telemetry: dict[UUID, list[HourlyTelemetryRow]] = {}
        self.snapshot_shocks: dict[UUID, list[SnapshotShockRow]] = {}
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}
        self.replay_reports: dict[UUID, ReplayReportRow] = {}

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if self._session_path is not None and self._session_path.is_file():
                try:
                    self._load_unlocked(self._session_path)
                except Exception as exc:
                    backup_path = self._session_path.with_name(
                        f"{self._session_path.name}.corrupt."
                        f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
                    )
                    with contextlib.suppress(OSError):
                        self._session_path.replace(backup_path)
                    logging.getLogger("adquant.local_session").warning(
                        "Failed to load local session file '%s' (%s); backed up to '%s' "
                        "and starting fresh.",
                        self._session_path,
                        exc.__class__.__name__,
                        backup_path,
                    )

    def _load_unlocked(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.skus = {k: SkuRecord.model_validate(v) for k, v in raw.get("skus", {}).items()}
        self.campaigns = {
            UUID(k): CampaignRecord.model_validate(v) for k, v in raw.get("campaigns", {}).items()
        }
        policies = {
            k: PolicyRecord.model_validate(v) for k, v in raw.get("policies", {}).items()
        }
        self.policies = {**_default_policies(), **policies}
        self.snapshots = {
            UUID(k): SnapshotRecord.model_validate(v) for k, v in raw.get("snapshots", {}).items()
        }
        self.runs = {UUID(k): RunRecord.model_validate(v) for k, v in raw.get("runs", {}).items()}
        self.entity_universe = {
            UUID(k): [EntityUniverseRow.model_validate(r) for r in rows]
            for k, rows in raw.get("entity_universe", {}).items()
        }
        self.operational_snapshots = {
            UUID(k): [OperationalSnapshotRow.model_validate(r) for r in rows]
            for k, rows in raw.get("operational_snapshots", {}).items()
        }
        self.hourly_telemetry = {
            UUID(k): [HourlyTelemetryRow.model_validate(r) for r in rows]
            for k, rows in raw.get("hourly_telemetry", {}).items()
        }
        self.snapshot_shocks = {
            UUID(k): [SnapshotShockRow.model_validate(r) for r in rows]
            for k, rows in raw.get("snapshot_shocks", {}).items()
        }
        self.decisions = {
            UUID(k): [BidDecisionRow.model_validate(r) for r in rows]
            for k, rows in raw.get("decisions", {}).items()
        }
        self.replay_reports = {
            UUID(k): ReplayReportRow.model_validate(v)
            for k, v in raw.get("replay_reports", {}).items()
        }

    def persist(self) -> None:
        if self._session_path is None:
            return
        self.ensure_loaded()
        with self._lock:
            total_bulk_rows = (
                sum(len(v) for v in self.operational_snapshots.values())
                + sum(len(v) for v in self.hourly_telemetry.values())
                + sum(len(v) for v in self.decisions.values())
            )
            if total_bulk_rows > 50_000:
                # Avoid multi-minute synchronous JSON serialization of >50k rows on
                # local session fallback; keep large datasets live in memory for the session.
                logging.getLogger("adquant.local_session").warning(
                    "Skipping local session disk persistence because total_bulk_rows=%d "
                    "exceeds 50,000; data remains in memory for this session only.",
                    total_bulk_rows,
                )
                return
            payload = {
                "skus": {k: v.model_dump(mode="json") for k, v in self.skus.items()},
                "campaigns": {
                    str(k): v.model_dump(mode="json") for k, v in self.campaigns.items()
                },
                "policies": {k: v.model_dump(mode="json") for k, v in self.policies.items()},
                "snapshots": {
                    str(k): v.model_dump(mode="json") for k, v in self.snapshots.items()
                },
                "runs": {str(k): v.model_dump(mode="json") for k, v in self.runs.items()},
                "entity_universe": {
                    str(k): [r.model_dump(mode="json") for r in rows]
                    for k, rows in self.entity_universe.items()
                },
                "operational_snapshots": {
                    str(k): [r.model_dump(mode="json") for r in rows]
                    for k, rows in self.operational_snapshots.items()
                },
                "hourly_telemetry": {
                    str(k): [r.model_dump(mode="json") for r in rows]
                    for k, rows in self.hourly_telemetry.items()
                },
                "snapshot_shocks": {
                    str(k): [r.model_dump(mode="json") for r in rows]
                    for k, rows in self.snapshot_shocks.items()
                },
                "decisions": {
                    str(k): [r.model_dump(mode="json") for r in rows]
                    for k, rows in self.decisions.items()
                },
                "replay_reports": {
                    str(k): v.model_dump(mode="json") for k, v in self.replay_reports.items()
                },
            }
            encoded = json.dumps(payload)
            if len(encoded) > 50_000_000:
                logging.getLogger("adquant.local_session").warning(
                    "Skipping local session disk persistence because encoded payload size "
                    "(%d bytes) exceeds 50 MB; data remains in memory for this session only.",
                    len(encoded),
                )
                return
            tmp_path = self._session_path.with_suffix(self._session_path.suffix + ".tmp")
            try:
                self._session_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path.write_text(encoded, encoding="utf-8")
                tmp_path.replace(self._session_path)
            except OSError:
                # Serverless runtimes (e.g. Vercel /var/task) may mount CWD read-only.
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                return


_STORE_CACHE: dict[str, LocalSessionStore] = {}
_CACHE_LOCK = threading.Lock()


def get_local_session_store(settings: Settings) -> LocalSessionStore:
    raw_file = (settings.session_file or "").strip()
    if not raw_file or raw_file == ":memory:":
        return LocalSessionStore(session_path=None)
    candidate = Path(raw_file)
    if os.environ.get("VERCEL") and not candidate.is_absolute():
        candidate = Path(tempfile.gettempdir()) / candidate.name
    resolved = str(candidate.resolve())
    with _CACHE_LOCK:
        store = _STORE_CACHE.get(resolved)
        if store is None:
            store = LocalSessionStore(session_path=Path(resolved))
            _STORE_CACHE[resolved] = store
        return store


def clear_local_session_cache() -> None:
    with _CACHE_LOCK:
        _STORE_CACHE.clear()


class LocalSessionPostgresRepository:
    """In-session drop-in replacement for PostgresRepository when PostgreSQL is absent."""

    is_local_session = True

    def __init__(self, store: LocalSessionStore) -> None:
        self._store = store

    async def open(self) -> None:
        self._store.ensure_loaded()
        return None

    async def close(self) -> None:
        self._store.persist()

    async def ping_and_check_migrations(
        self,
        required_versions: Sequence[str] = ("001_init.sql", "002_snapshot_replace_guard.sql"),
    ) -> bool:
        _ = required_versions
        return True

    async def upsert_skus(self, skus: Sequence[SkuRecord]) -> None:
        with self._store._lock:
            for s in skus:
                price_c = int(s.price_cents)
                unit_contrib = price_c - int(s.cogs_cents) - int(s.fulfillment_fee_cents)
                margin = (Decimal(unit_contrib) / Decimal(price_c)).quantize(Decimal("0.0001"))
                self._store.skus[s.sku_id] = s.model_copy(
                    update={
                        "unit_contribution_cents": unit_contrib,
                        "margin_fraction": margin,
                        "updated_at": datetime.now(UTC),
                    }
                )
            self._store.persist()

    async def get_skus_by_ids(self, sku_ids: Sequence[str]) -> dict[str, SkuRecord]:
        with self._store._lock:
            return {sid: self._store.skus[sid] for sid in sku_ids if sid in self._store.skus}

    async def upsert_campaigns(self, campaigns: Sequence[CampaignRecord]) -> None:
        with self._store._lock:
            for c in campaigns:
                self._store.campaigns[c.campaign_id] = c.model_copy(
                    update={"created_at": c.created_at or datetime.now(UTC)}
                )
            self._store.persist()

    async def get_campaigns_by_ids(
        self, campaign_ids: Sequence[UUID]
    ) -> dict[UUID, CampaignRecord]:
        with self._store._lock:
            return {
                cid: self._store.campaigns[cid]
                for cid in campaign_ids
                if cid in self._store.campaigns
            }

    async def register_policy(
        self,
        *,
        policy_id: UUID,
        version: str,
        name: str,
        config: PolicyConfig,
        is_active: bool = True,
    ) -> PolicyRecord:
        digest = config.digest()
        with self._store._lock:
            existing = self._store.policies.get(version)
            if existing is not None:
                if existing.config_digest != digest:
                    raise AdquantError(
                        ErrorCode.EXECUTION_CONFLICT,
                        f"Policy version '{version}' already exists with a different config",
                        details={"version": version},
                    )
                return existing
            rec = PolicyRecord(
                policy_id=policy_id,
                version=version,
                name=name,
                config=config,
                config_digest=digest,
                is_active=is_active,
                created_at=datetime.now(UTC),
            )
            self._store.policies[version] = rec
            self._store.persist()
            return rec

    async def get_policy(self, version: str) -> PolicyRecord:
        self._store.ensure_loaded()
        with self._store._lock:
            rec = self._store.policies.get(version)
            if rec is None:
                raise AdquantError(
                    ErrorCode.NOT_FOUND,
                    f"Policy version '{version}' not found",
                    details={"version": version},
                )
            return rec

    async def create_snapshot(self, snapshot: SnapshotRecord) -> SnapshotRecord:
        with self._store._lock:
            if snapshot.snapshot_id in self._store.snapshots:
                raise AdquantError(
                    ErrorCode.EXECUTION_CONFLICT,
                    f"Snapshot '{snapshot.snapshot_id}' already exists",
                )
            rec = snapshot.model_copy(update={"created_at": datetime.now(UTC)})
            self._store.snapshots[snapshot.snapshot_id] = rec
            self._store.persist()
            return rec

    async def seal_snapshot(
        self,
        *,
        snapshot_id: UUID,
        entity_count: int,
        telemetry_row_count: int,
        checksum: str,
        manifest_json: dict[str, Any] | None = None,
    ) -> SnapshotRecord:
        with self._store._lock:
            existing = self._store.snapshots.get(snapshot_id)
            if existing is None:
                raise AdquantError(
                    ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' does not exist"
                )
            if existing.status == "sealed":
                raise AdquantError(
                    ErrorCode.EXECUTION_CONFLICT,
                    f"Snapshot '{snapshot_id}' is already sealed",
                )
            upd = existing.model_copy(
                update={
                    "entity_count": entity_count,
                    "telemetry_row_count": telemetry_row_count,
                    "checksum": checksum,
                    "manifest_json": (
                        manifest_json if manifest_json is not None else existing.manifest_json
                    ),
                    "status": "sealed",
                    "sealed_at": datetime.now(UTC),
                }
            )
            self._store.snapshots[snapshot_id] = upd
            self._store.persist()
            return upd

    async def find_snapshot(self, snapshot_id: UUID) -> SnapshotRecord | None:
        self._store.ensure_loaded()
        with self._store._lock:
            return self._store.snapshots.get(snapshot_id)

    async def delete_snapshot(self, snapshot_id: UUID) -> None:
        self._store.ensure_loaded()
        with self._store._lock:
            doomed_runs = [
                rid for rid, r in self._store.runs.items() if r.snapshot_id == snapshot_id
            ]
            for rid in doomed_runs:
                self._store.runs.pop(rid, None)
                self._store.decisions.pop(rid, None)
                self._store.replay_reports.pop(rid, None)
            self._store.snapshots.pop(snapshot_id, None)
            self._store.persist()

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        self._store.ensure_loaded()
        with self._store._lock:
            rec = self._store.snapshots.get(snapshot_id)
            if rec is None:
                raise AdquantError(
                    ErrorCode.NOT_FOUND, f"Snapshot '{snapshot_id}' does not exist"
                )
            return rec

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        self._store.ensure_loaded()
        with self._store._lock:
            sealed = [s for s in self._store.snapshots.values() if s.status == "sealed"]
            if not sealed:
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "No sealed snapshot exists in local session storage",
                )
            sealed.sort(
                key=lambda s: s.sealed_at or s.created_at or datetime(1970, 1, 1, tzinfo=UTC),
                reverse=True,
            )
            return sealed[0]

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = await self.get_snapshot(snapshot_id)
        if snap.status != "sealed" or not snap.checksum:
            raise AdquantError(
                ErrorCode.SNAPSHOT_INCOMPLETE,
                f"Snapshot '{snapshot_id}' is not sealed (status={snap.status})",
                details={"snapshot_id": str(snapshot_id), "status": snap.status},
            )
        return snap

    async def acquire_run_lock(
        self,
        *,
        run_id: UUID,
        run_type: str,
        snapshot_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
        random_seed: int,
        request_payload_hash: str,
        policy_version: str | None = None,
        parent_run_id: UUID | None = None,
        idempotency_key: str | None = None,
        reproducibility_manifest: dict[str, Any] | None = None,
        expected_row_count: int = 0,
    ) -> tuple[RunRecord, bool]:
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)
        validated_run_type = next(
            (rt for rt in _VALID_RUN_TYPES if rt == run_type),
            None,
        )
        if validated_run_type is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Invalid run_type '{run_type}'",
                details={"run_type": run_type},
            )
        with self._store._lock:
            if idempotency_key is not None:
                for existing in self._store.runs.values():
                    if existing.idempotency_key == idempotency_key:
                        if existing.request_payload_hash != request_payload_hash:
                            raise AdquantError(
                                ErrorCode.EXECUTION_CONFLICT,
                                "Idempotency-Key reused with a different request payload",
                                details={"idempotency_key": idempotency_key},
                            )
                        if existing.status == "running":
                            raise AdquantError(
                                ErrorCode.EXECUTION_CONFLICT,
                                "An execution with this Idempotency-Key is currently running",
                            )
                        if existing.status == "failed":
                            raise AdquantError(
                                ErrorCode.EXECUTION_CONFLICT,
                                "Previous execution for this Idempotency-Key failed",
                            )
                        return existing, True

            if parent_run_id is None and any(
                r.parent_run_id is None and r.status == "running"
                for r in self._store.runs.values()
            ):
                raise AdquantError(
                    ErrorCode.EXECUTION_CONFLICT,
                    "Another execution job is currently active",
                )

            rec = RunRecord(
                run_id=run_id,
                parent_run_id=parent_run_id,
                run_type=validated_run_type,
                status="running",
                policy_version=policy_version,
                snapshot_id=snapshot_id,
                start_ts=start_utc,
                end_ts=end_utc,
                random_seed=random_seed,
                idempotency_key=idempotency_key,
                request_payload_hash=request_payload_hash,
                reproducibility_manifest=reproducibility_manifest or {},
                expected_row_count=expected_row_count,
                created_at=datetime.now(UTC),
            )
            self._store.runs[run_id] = rec
            self._store.persist()
            return rec, False

    async def complete_run(
        self,
        *,
        run_id: UUID,
        expected_row_count: int,
        actual_row_count: int,
        output_checksum: str,
    ) -> RunRecord:
        if actual_row_count != expected_row_count:
            raise AdquantError(
                ErrorCode.SNAPSHOT_INCOMPLETE,
                "Cannot mark run completed: persisted row count does not match expected count",
            )
        with self._store._lock:
            existing = self._store.runs.get(run_id)
            if existing is None or existing.status != "running":
                raise AdquantError(
                    ErrorCode.NOT_FOUND, f"Active running execution '{run_id}' not found"
                )
            upd = existing.model_copy(
                update={
                    "status": "completed",
                    "expected_row_count": expected_row_count,
                    "actual_row_count": actual_row_count,
                    "output_checksum": output_checksum,
                    "completed_at": datetime.now(UTC),
                }
            )
            self._store.runs[run_id] = upd
            self._store.persist()
            return upd

    async def fail_run(
        self,
        *,
        run_id: UUID,
        error_code: str,
        error_message: str,
        actual_row_count: int = 0,
    ) -> RunRecord | None:
        with self._store._lock:
            existing = self._store.runs.get(run_id)
            if existing is None or existing.status != "running":
                return None
            upd = existing.model_copy(
                update={
                    "status": "failed",
                    "actual_row_count": actual_row_count,
                    "error_code": error_code,
                    "error_message": error_message,
                    "completed_at": datetime.now(UTC),
                }
            )
            self._store.runs[run_id] = upd
            self._store.persist()
            return upd

    async def get_run(self, run_id: UUID) -> RunRecord:
        self._store.ensure_loaded()
        with self._store._lock:
            rec = self._store.runs.get(run_id)
            if rec is None:
                raise AdquantError(ErrorCode.NOT_FOUND, f"Run '{run_id}' does not exist")
            return rec

    async def list_snapshots(self, *, limit: int = 50) -> list[SnapshotRecord]:
        self._store.ensure_loaded()
        with self._store._lock:
            snaps = sorted(
                self._store.snapshots.values(),
                key=lambda s: s.created_at or datetime(1970, 1, 1, tzinfo=UTC),
                reverse=True,
            )
            return snaps[:limit]

    async def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        self._store.ensure_loaded()
        with self._store._lock:
            runs = sorted(
                self._store.runs.values(),
                key=lambda r: r.created_at or datetime(1970, 1, 1, tzinfo=UTC),
                reverse=True,
            )
            return runs[:limit]


class LocalSessionClickHouseRepository:
    """In-session drop-in replacement for ClickHouseRepository when ClickHouse is absent."""

    is_local_session = True

    def __init__(self, store: LocalSessionStore) -> None:
        self._store = store

    def open(self) -> None:
        self._store.ensure_loaded()
        return None

    def close(self) -> None:
        self._store.persist()

    async def ping_and_check_migrations(
        self,
        required_versions: Sequence[str] = (
            "001_init.sql",
            "002_operational_snapshots_and_shocks.sql",
        ),
    ) -> bool:
        _ = required_versions
        return True

    async def insert_entity_universe(
        self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
    ) -> BatchVerificationResult:
        row_list = list(rows)
        with self._store._lock:
            self._store.entity_universe[snapshot_id] = row_list
            self._store.persist()
        hasher = hashlib.sha256()
        for r in row_list:
            hasher.update(
                f"{r.campaign_id}|{r.search_term}|{r.sku_id}|{r.cluster_id}|"
                f"{int(r.is_thin_data)}|{r.initial_bid_cents:.4f}\n".encode()
            )
        return BatchVerificationResult(
            expected_rows=len(row_list), verified_rows=len(row_list), checksum=hasher.hexdigest()
        )

    async def insert_hourly_telemetry(
        self, snapshot_id: UUID, rows: Sequence[HourlyTelemetryRow]
    ) -> BatchVerificationResult:
        row_list = list(rows)
        with self._store._lock:
            self._store.hourly_telemetry[snapshot_id] = row_list
            self._store.persist()
        return BatchVerificationResult(
            expected_rows=len(row_list),
            verified_rows=len(row_list),
            checksum=compute_telemetry_checksum(row_list),
        )

    async def insert_operational_snapshots(
        self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
    ) -> BatchVerificationResult:
        return await self.stream_operational_snapshots(snapshot_id, [list(rows)])

    async def stream_operational_snapshots(
        self, snapshot_id: UUID, batches: Iterable[Sequence[OperationalSnapshotRow]]
    ) -> BatchVerificationResult:
        accumulated: list[OperationalSnapshotRow] = []
        hasher = hashlib.sha256()
        for chunk in batches:
            for r in chunk:
                accumulated.append(r)
                hasher.update(
                    (
                        f"{r.sku_id}|{r.campaign_id}|"
                        f"{ensure_utc(r.effective_hour_ts).isoformat()}|"
                        f"{r.price_cents}|{r.inventory_units}|{r.daily_budget_cents}\n"
                    ).encode()
                )
        with self._store._lock:
            self._store.operational_snapshots[snapshot_id] = accumulated
            self._store.persist()
        return BatchVerificationResult(
            expected_rows=len(accumulated),
            verified_rows=len(accumulated),
            checksum=hasher.hexdigest(),
        )

    async def stream_hourly_telemetry(
        self, snapshot_id: UUID, batches: Iterable[Sequence[HourlyTelemetryRow]]
    ) -> BatchVerificationResult:
        accumulated: list[HourlyTelemetryRow] = []
        for chunk in batches:
            accumulated.extend(chunk)
        with self._store._lock:
            self._store.hourly_telemetry[snapshot_id] = accumulated
            self._store.persist()
        return BatchVerificationResult(
            expected_rows=len(accumulated),
            verified_rows=len(accumulated),
            checksum=compute_telemetry_checksum(accumulated),
        )

    async def insert_snapshot_shocks(
        self, snapshot_id: UUID, rows: Sequence[SnapshotShockRow]
    ) -> BatchVerificationResult:
        row_list = list(rows)
        with self._store._lock:
            self._store.snapshot_shocks[snapshot_id] = row_list
            self._store.persist()
        hasher = hashlib.sha256()
        for r in row_list:
            hasher.update(
                f"{r.shock_type}|{r.target_id}|{ensure_utc(r.shock_hour_ts).isoformat()}\n".encode()
            )
        return BatchVerificationResult(
            expected_rows=len(row_list), verified_rows=len(row_list), checksum=hasher.hexdigest()
        )

    async def read_snapshot_shocks(self, snapshot_id: UUID) -> list[SnapshotShockRow]:
        with self._store._lock:
            return sorted(
                self._store.snapshot_shocks.get(snapshot_id, []),
                key=lambda s: (s.shock_hour_ts, s.shock_type, s.target_id),
            )

    async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
        with self._store._lock:
            self._store.entity_universe.pop(snapshot_id, None)
            self._store.operational_snapshots.pop(snapshot_id, None)
            self._store.hourly_telemetry.pop(snapshot_id, None)
            self._store.snapshot_shocks.pop(snapshot_id, None)
            self._store.persist()

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        row_list = list(rows)
        with self._store._lock:
            self._store.decisions[run_id] = row_list
            self._store.persist()
        return BatchVerificationResult(
            expected_rows=len(row_list),
            verified_rows=len(row_list),
            checksum=compute_decision_checksum(row_list),
        )

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        with self._store._lock:
            self._store.replay_reports[report.comparison_run_id] = report
            self._store.persist()

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        with self._store._lock:
            rows = sorted(
                self._store.entity_universe.get(snapshot_id, []),
                key=lambda r: (str(r.campaign_id), r.search_term),
            )
        return EntityUniverseArrays(
            campaign_ids=[r.campaign_id for r in rows],
            search_terms=[r.search_term for r in rows],
            sku_ids=[r.sku_id for r in rows],
            cluster_ids=[r.cluster_id for r in rows],
            is_thin_data=np.array([1 if r.is_thin_data else 0 for r in rows], dtype=np.uint8),
            initial_bid_cents=np.array([r.initial_bid_cents for r in rows], dtype=np.float64),
        )

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        with self._store._lock:
            keep = [
                t
                for t in self._store.hourly_telemetry.get(snapshot_id, [])
                if s_utc <= ensure_utc(t.hour_ts) < e_utc
            ]
        keep.sort(key=lambda t: (t.hour_ts, str(t.campaign_id), t.search_term))
        return HourlyTelemetryArrays(
            hour_ts=[t.hour_ts for t in keep],
            campaign_ids=[t.campaign_id for t in keep],
            search_terms=[t.search_term for t in keep],
            sku_ids=[t.sku_id for t in keep],
            cluster_ids=[t.cluster_id for t in keep],
            impressions=np.array([t.impressions for t in keep], dtype=np.uint32),
            clicks=np.array([t.clicks for t in keep], dtype=np.uint32),
            orders=np.array([t.orders for t in keep], dtype=np.uint32),
            spend_cents=np.array([t.spend_cents for t in keep], dtype=np.uint64),
            revenue_cents=np.array([t.revenue_cents for t in keep], dtype=np.uint64),
        )

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        with self._store._lock:
            keep = [
                o
                for o in self._store.operational_snapshots.get(snapshot_id, [])
                if s_utc <= ensure_utc(o.effective_hour_ts) < e_utc
            ]
        keep.sort(key=lambda o: (o.effective_hour_ts, str(o.campaign_id), o.sku_id))
        return OperationalSnapshotArrays(
            sku_ids=[o.sku_id for o in keep],
            campaign_ids=[o.campaign_id for o in keep],
            effective_hour_ts=[o.effective_hour_ts for o in keep],
            price_cents=np.array([o.price_cents for o in keep], dtype=np.int64),
            cogs_cents=np.array([o.cogs_cents for o in keep], dtype=np.int64),
            fulfillment_fee_cents=np.array(
                [o.fulfillment_fee_cents for o in keep], dtype=np.int64
            ),
            margin_fraction=np.array([o.margin_fraction for o in keep], dtype=np.float64),
            inventory_units=np.array([o.inventory_units for o in keep], dtype=np.uint64),
            avg_daily_sales=np.array([o.avg_daily_sales for o in keep], dtype=np.float64),
            daily_budget_cents=np.array([o.daily_budget_cents for o in keep], dtype=np.uint64),
            campaign_statuses=[o.campaign_status for o in keep],
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        with self._store._lock:
            rows = list(self._store.decisions.get(run_id, []))
        rows.sort(key=lambda r: (r.decision_hour, str(r.campaign_id), r.search_term))
        return rows

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        with self._store._lock:
            return self._store.replay_reports.get(comparison_run_id)

    async def read_operational_snapshots_at_hour(
        self, snapshot_id: UUID, decision_hour: datetime
    ) -> OperationalSnapshotArrays:
        return await self.read_operational_snapshots_arrays(
            snapshot_id, decision_hour, decision_hour + timedelta(hours=1)
        )

    async def read_prior_run_bids(
        self, run_id: UUID, decision_hour: datetime
    ) -> dict[tuple[UUID, str], float]:
        h_utc = ensure_utc(decision_hour)
        with self._store._lock:
            out: dict[tuple[UUID, str], float] = {}
            for row in self._store.decisions.get(run_id, []):
                if ensure_utc(row.decision_hour) == h_utc:
                    out[(row.campaign_id, row.search_term)] = float(row.final_bid_cents)
            return out

    async def campaign_exists_in_snapshot(self, snapshot_id: UUID, campaign_id: UUID) -> bool:
        with self._store._lock:
            return campaign_id in {
                e.campaign_id for e in self._store.entity_universe.get(snapshot_id, [])
            }

    async def read_campaign_hourly_financials(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[CampaignHourlyFinancialRow]:
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        with self._store._lock:
            op_margin: dict[tuple[datetime, str], float] = {}
            fallback_margin = 0.0
            for op in self._store.operational_snapshots.get(snapshot_id, []):
                if op.campaign_id == campaign_id:
                    op_margin[(ensure_utc(op.effective_hour_ts), op.sku_id)] = float(
                        op.margin_fraction
                    )
                    fallback_margin = float(op.margin_fraction)

            agg: dict[tuple[datetime, str], list[int]] = {}
            for t in self._store.hourly_telemetry.get(snapshot_id, []):
                hr = ensure_utc(t.hour_ts)
                if t.campaign_id == campaign_id and s_utc <= hr < e_utc:
                    acc = agg.setdefault((hr, t.sku_id), [0, 0, 0, 0, 0])
                    acc[0] += int(t.impressions)
                    acc[1] += int(t.clicks)
                    acc[2] += int(t.orders)
                    acc[3] += int(t.spend_cents)
                    acc[4] += int(t.revenue_cents)

            return [
                CampaignHourlyFinancialRow(
                    hour_ts=hr,
                    sku_id=sku,
                    impressions=vals[0],
                    clicks=vals[1],
                    orders=vals[2],
                    spend_cents=vals[3],
                    revenue_cents=vals[4],
                    historical_margin_fraction=op_margin.get((hr, sku), fallback_margin),
                )
                for (hr, sku), vals in sorted(agg.items())
            ]

    async def read_campaign_hourly_spend_and_clicks(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[CampaignHourlySpendRow]:
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        with self._store._lock:
            agg: dict[datetime, list[int]] = {}
            for t in self._store.hourly_telemetry.get(snapshot_id, []):
                hr = ensure_utc(t.hour_ts)
                if t.campaign_id == campaign_id and s_utc <= hr < e_utc:
                    acc = agg.setdefault(hr, [0, 0])
                    acc[0] += int(t.spend_cents)
                    acc[1] += int(t.clicks)
            return [
                CampaignHourlySpendRow(hour_ts=hr, spend_cents=v[0], clicks=v[1])
                for hr, v in sorted(agg.items())
            ]

    async def read_campaign_hourly_decision_reasons(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> dict[datetime, list[str]]:
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)
        with self._store._lock:
            out: dict[datetime, set[str]] = {}
            for rows in self._store.decisions.values():
                for r in rows:
                    hr = ensure_utc(r.decision_hour)
                    if (
                        r.snapshot_id == snapshot_id
                        and r.campaign_id == campaign_id
                        and s_utc <= hr < e_utc
                    ):
                        out.setdefault(hr, set()).add(r.primary_reason)
            return {hr: sorted(reasons) for hr, reasons in sorted(out.items())}

    async def query_bid_decisions_for_attribution(
        self,
        *,
        sku_id: str,
        search_term: str,
        decision_hour: datetime,
        campaign_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[BidDecisionRow]:
        h_utc = ensure_utc(decision_hour)
        with self._store._lock:
            matches: list[BidDecisionRow] = []
            for r_id, rows in self._store.decisions.items():
                if run_id is not None and r_id != run_id:
                    continue
                for r in rows:
                    if (
                        r.sku_id == sku_id
                        and r.search_term == search_term
                        and ensure_utc(r.decision_hour) == h_utc
                        and (campaign_id is None or r.campaign_id == campaign_id)
                    ):
                        matches.append(r)
            matches.sort(key=lambda r: (str(r.run_id), str(r.campaign_id)))
            return matches


def should_use_local_session(settings: Settings) -> bool:
    """Return True when local in-session storage should be used instead of external DBs."""
    if settings.storage_backend == "session":
        return True
    if settings.storage_backend == "database" or settings.mode == "remote":
        return False
    # Preserve monkeypatched repository hooks in unit tests.
    if (
        PostgresRepository.open is not _ORIG_PG_OPEN
        or ClickHouseRepository.open is not _ORIG_CH_OPEN
    ):
        return False

    pg_host, pg_port = _parse_pg_host_port(settings.pg_dsn.get_secret_value())
    pg_ok = _tcp_port_open(pg_host, pg_port)
    ch_ok = _tcp_port_open(settings.ch_host, settings.ch_port)
    return not (pg_ok and ch_ok)


def resolve_repositories(
    settings: Settings,
) -> tuple[
    PostgresRepository | LocalSessionPostgresRepository,
    ClickHouseRepository | LocalSessionClickHouseRepository,
    bool,
]:
    """Instantiate live database repositories or fallback local-session repositories."""
    if should_use_local_session(settings):
        store = get_local_session_store(settings)
        return (
            LocalSessionPostgresRepository(store),
            LocalSessionClickHouseRepository(store),
            True,
        )
    return PostgresRepository(settings), ClickHouseRepository(settings), False


def resolve_pg_ch(
    settings: Settings,
    *,
    pg_repo: Any = None,
    ch_repo: Any = None,
) -> tuple[Any, Any, bool, bool]:
    """Resolve explicit test repos, live DB repos, or automatic local-session repos."""
    owns_pg = pg_repo is None
    owns_ch = ch_repo is None
    if pg_repo is not None and ch_repo is not None:
        return pg_repo, ch_repo, False, False

    default_pg, default_ch, _ = resolve_repositories(settings)
    pg = pg_repo if pg_repo is not None else default_pg
    ch = ch_repo if ch_repo is not None else default_ch
    return pg, ch, owns_pg, owns_ch
