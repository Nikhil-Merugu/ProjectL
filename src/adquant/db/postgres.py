from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from adquant.config import Settings
from adquant.db.models import (
    CampaignRecord,
    PolicyConfig,
    PolicyRecord,
    RunRecord,
    SkuRecord,
    SnapshotRecord,
    ensure_utc,
)
from adquant.errors import AdquantError, ErrorCode


class PostgresRepository:
    """Async PostgreSQL control-plane repository with explicit lifespan pool control."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: AsyncConnectionPool[psycopg.AsyncConnection[dict[str, Any]]] | None = None

    def _require_pool(self) -> AsyncConnectionPool[psycopg.AsyncConnection[dict[str, Any]]]:
        if self._pool is None:
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "PostgreSQL connection pool is not open",
                retryable=True,
            )
        return self._pool

    async def open(self) -> None:
        if self._pool is not None:
            return
        pool: AsyncConnectionPool[psycopg.AsyncConnection[dict[str, Any]]] = AsyncConnectionPool(
            conninfo=self._settings.pg_dsn.get_secret_value(),
            min_size=self._settings.pg_pool_min_size,
            max_size=self._settings.pg_pool_max_size,
            open=False,
            kwargs={"row_factory": dict_row},
        )
        await pool.open(wait=True)
        self._pool = pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ping_and_check_migrations(
        self,
        required_versions: Sequence[str] = ("001_init.sql", "002_snapshot_replace_guard.sql"),
    ) -> bool:
        pool = self._require_pool()
        try:
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT 1 AS ok")
                await cur.execute("SELECT version FROM schema_migrations")
                rows = await cur.fetchall()
                applied = {str(row["version"]) for row in rows}
                return all(v in applied for v in required_versions)
        except psycopg.Error:
            return False

    async def upsert_skus(self, skus: Sequence[SkuRecord]) -> None:
        if not skus:
            return
        pool = self._require_pool()
        sql = """
            INSERT INTO skus (
                sku_id, price_cents, cogs_cents, fulfillment_fee_cents,
                inventory_units, avg_daily_sales, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (sku_id) DO UPDATE SET
                price_cents = EXCLUDED.price_cents,
                cogs_cents = EXCLUDED.cogs_cents,
                fulfillment_fee_cents = EXCLUDED.fulfillment_fee_cents,
                inventory_units = EXCLUDED.inventory_units,
                avg_daily_sales = EXCLUDED.avg_daily_sales,
                updated_at = now()
        """
        params = [
            (
                s.sku_id,
                s.price_cents,
                s.cogs_cents,
                s.fulfillment_fee_cents,
                s.inventory_units,
                s.avg_daily_sales,
            )
            for s in skus
        ]
        try:
            async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.executemany(sql, params)
        except psycopg.Error as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Failed to upsert SKUs: {exc.__class__.__name__}",
            ) from exc

    async def get_skus_by_ids(self, sku_ids: Sequence[str]) -> dict[str, SkuRecord]:
        if not sku_ids:
            return {}
        pool = self._require_pool()
        sql = """
            SELECT sku_id, price_cents, cogs_cents, fulfillment_fee_cents,
                   unit_contribution_cents, margin_fraction, inventory_units,
                   avg_daily_sales, updated_at
            FROM skus
            WHERE sku_id = ANY(%s)
        """
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, (list(sku_ids),))
            rows = await cur.fetchall()
        return {
            str(r["sku_id"]): SkuRecord(
                sku_id=str(r["sku_id"]),
                price_cents=int(r["price_cents"]),
                cogs_cents=int(r["cogs_cents"]),
                fulfillment_fee_cents=int(r["fulfillment_fee_cents"]),
                inventory_units=int(r["inventory_units"]),
                avg_daily_sales=Decimal(r["avg_daily_sales"]),
                unit_contribution_cents=int(r["unit_contribution_cents"]),
                margin_fraction=Decimal(r["margin_fraction"]),
                updated_at=ensure_utc(r["updated_at"]),
            )
            for r in rows
        }

    async def upsert_campaigns(self, campaigns: Sequence[CampaignRecord]) -> None:
        if not campaigns:
            return
        pool = self._require_pool()
        sql = """
            INSERT INTO campaigns (
                campaign_id, sku_id, channel, daily_budget_cents, status
            ) VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (campaign_id) DO UPDATE SET
                sku_id = EXCLUDED.sku_id,
                channel = EXCLUDED.channel,
                daily_budget_cents = EXCLUDED.daily_budget_cents,
                status = EXCLUDED.status
        """
        params = [
            (
                c.campaign_id,
                c.sku_id,
                c.channel,
                c.daily_budget_cents,
                c.status,
            )
            for c in campaigns
        ]
        try:
            async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.executemany(sql, params)
        except psycopg.Error as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Failed to upsert campaigns: {exc.__class__.__name__}",
            ) from exc

    async def get_campaigns_by_ids(
        self, campaign_ids: Sequence[UUID]
    ) -> dict[UUID, CampaignRecord]:
        if not campaign_ids:
            return {}
        pool = self._require_pool()
        sql = """
            SELECT campaign_id, sku_id, channel, daily_budget_cents, status, created_at
            FROM campaigns
            WHERE campaign_id = ANY(%s)
        """
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, (list(campaign_ids),))
            rows = await cur.fetchall()
        return {
            UUID(str(r["campaign_id"])): CampaignRecord(
                campaign_id=UUID(str(r["campaign_id"])),
                sku_id=str(r["sku_id"]),
                channel=r["channel"],
                daily_budget_cents=int(r["daily_budget_cents"]),
                status=r["status"],
                created_at=ensure_utc(r["created_at"]),
            )
            for r in rows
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
        pool = self._require_pool()
        digest = config.digest()
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                SELECT policy_id, version, name, config_json, config_digest, is_active, created_at
                FROM policies
                WHERE version = %s
                """,
                (version,),
            )
            existing = await cur.fetchone()
            if existing is not None:
                if str(existing["config_digest"]) != digest:
                    raise AdquantError(
                        ErrorCode.EXECUTION_CONFLICT,
                        f"Policy version '{version}' is immutable and cannot be modified",
                        details={"version": version},
                    )
                return _row_to_policy(existing)

            await cur.execute(
                """
                INSERT INTO policies (
                    policy_id, version, name, config_json, config_digest, is_active
                ) VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING policy_id, version, name, config_json, config_digest,
                          is_active, created_at
                """,
                (
                    policy_id,
                    version,
                    name,
                    Jsonb(config.model_dump(mode="json")),
                    digest,
                    is_active,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return _row_to_policy(row)

    async def get_policy(self, version: str) -> PolicyRecord:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT policy_id, version, name, config_json, config_digest, is_active, created_at
                FROM policies
                WHERE version = %s
                """,
                (version,),
            )
            row = await cur.fetchone()
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Policy version '{version}' does not exist",
                details={"policy_version": version},
            )
        return _row_to_policy(row)

    async def create_snapshot(self, snapshot: SnapshotRecord) -> SnapshotRecord:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO snapshots (
                    snapshot_id, profile, root_seed, warmup_start_ts, eval_start_ts,
                    eval_end_ts, attribution_cutoff_ts, entity_count, telemetry_row_count,
                    checksum, manifest_json, status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    snapshot.snapshot_id,
                    snapshot.profile,
                    snapshot.root_seed,
                    ensure_utc(snapshot.warmup_start_ts),
                    ensure_utc(snapshot.eval_start_ts),
                    ensure_utc(snapshot.eval_end_ts),
                    ensure_utc(snapshot.attribution_cutoff_ts),
                    snapshot.entity_count,
                    snapshot.telemetry_row_count,
                    snapshot.checksum,
                    Jsonb(snapshot.manifest_json),
                    snapshot.status,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return _row_to_snapshot(row)

    async def seal_snapshot(
        self,
        *,
        snapshot_id: UUID,
        entity_count: int,
        telemetry_row_count: int,
        checksum: str,
        manifest_json: dict[str, Any],
    ) -> SnapshotRecord:
        pool = self._require_pool()
        try:
            async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE snapshots
                    SET entity_count = %s,
                        telemetry_row_count = %s,
                        checksum = %s,
                        manifest_json = %s,
                        status = 'sealed',
                        sealed_at = now()
                    WHERE snapshot_id = %s
                    RETURNING *
                    """,
                    (
                        entity_count,
                        telemetry_row_count,
                        checksum,
                        Jsonb(manifest_json),
                        snapshot_id,
                    ),
                )
                row = await cur.fetchone()
        except psycopg.Error as exc:
            raise AdquantError(
                ErrorCode.EXECUTION_CONFLICT,
                f"Cannot seal snapshot {snapshot_id}: {exc.__class__.__name__}",
                details={"snapshot_id": str(snapshot_id)},
            ) from exc
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Snapshot '{snapshot_id}' does not exist",
                details={"snapshot_id": str(snapshot_id)},
            )
        return _row_to_snapshot(row)

    async def find_snapshot(self, snapshot_id: UUID) -> SnapshotRecord | None:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT * FROM snapshots WHERE snapshot_id = %s", (snapshot_id,))
            row = await cur.fetchone()
        return _row_to_snapshot(row) if row is not None else None

    async def delete_snapshot(self, snapshot_id: UUID) -> None:
        """Delete a snapshot and its dependent runs for explicit local seed --replace."""
        pool = self._require_pool()
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute("SET LOCAL adquant.allow_snapshot_replace = 'on'")
            await cur.execute("DELETE FROM run_registry WHERE snapshot_id = %s", (snapshot_id,))
            await cur.execute("DELETE FROM snapshots WHERE snapshot_id = %s", (snapshot_id,))

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT * FROM snapshots WHERE snapshot_id = %s", (snapshot_id,))
            row = await cur.fetchone()
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Snapshot '{snapshot_id}' does not exist",
                details={"snapshot_id": str(snapshot_id)},
            )
        return _row_to_snapshot(row)

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT * FROM snapshots
                WHERE status = 'sealed'
                ORDER BY sealed_at DESC NULLS LAST, created_at DESC
                LIMIT 1
                """
            )
            row = await cur.fetchone()
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                "No sealed snapshot exists; run 'adquant seed' first",
            )
        return _row_to_snapshot(row)

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snapshot = await self.get_snapshot(snapshot_id)
        if snapshot.status != "sealed":
            raise AdquantError(
                ErrorCode.SNAPSHOT_INCOMPLETE,
                f"Snapshot '{snapshot_id}' is not sealed (status={snapshot.status})",
                details={"snapshot_id": str(snapshot_id), "status": snapshot.status},
            )
        return snapshot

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
        """Register an execution run atomically, enforcing idempotency and single-active-job lock.

        Returns `(run_record, is_idempotent_hit)`.
        """
        pool = self._require_pool()
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)

        try:
            async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                if idempotency_key is not None:
                    await cur.execute(
                        "SELECT * FROM run_registry WHERE idempotency_key = %s FOR UPDATE",
                        (idempotency_key,),
                    )
                    existing = await cur.fetchone()
                    if existing is not None:
                        existing_run = _row_to_run(existing)
                        if existing_run.request_payload_hash != request_payload_hash:
                            raise AdquantError(
                                ErrorCode.EXECUTION_CONFLICT,
                                "Idempotency-Key reused with a different request payload",
                                details={"idempotency_key": idempotency_key},
                            )
                        if existing_run.status == "running":
                            raise AdquantError(
                                ErrorCode.EXECUTION_CONFLICT,
                                "An execution with this Idempotency-Key is currently running",
                                details={
                                    "run_id": str(existing_run.run_id),
                                    "idempotency_key": idempotency_key,
                                },
                            )
                        if existing_run.status == "failed":
                            raise AdquantError(
                                ErrorCode.EXECUTION_CONFLICT,
                                "Previous execution for this Idempotency-Key failed",
                                details={
                                    "run_id": str(existing_run.run_id),
                                    "error_code": existing_run.error_code,
                                },
                            )
                        return existing_run, True

                await cur.execute(
                    """
                    INSERT INTO run_registry (
                        run_id, parent_run_id, run_type, status, policy_version,
                        snapshot_id, start_ts, end_ts, random_seed, idempotency_key,
                        request_payload_hash, reproducibility_manifest, expected_row_count
                    ) VALUES (%s, %s, %s, 'running', %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        run_id,
                        parent_run_id,
                        run_type,
                        policy_version,
                        snapshot_id,
                        start_utc,
                        end_utc,
                        random_seed,
                        idempotency_key,
                        request_payload_hash,
                        Jsonb(reproducibility_manifest or {}),
                        expected_row_count,
                    ),
                )
                row = await cur.fetchone()
                assert row is not None
                return _row_to_run(row), False
        except psycopg.errors.UniqueViolation as exc:
            raise AdquantError(
                ErrorCode.EXECUTION_CONFLICT,
                "Another execution job is currently active",
                details={"constraint": exc.diag.constraint_name},
            ) from exc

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
                details={
                    "run_id": str(run_id),
                    "expected_row_count": expected_row_count,
                    "actual_row_count": actual_row_count,
                },
            )
        pool = self._require_pool()
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE run_registry
                SET status = 'completed',
                    expected_row_count = %s,
                    actual_row_count = %s,
                    output_checksum = %s,
                    completed_at = now()
                WHERE run_id = %s AND status = 'running'
                RETURNING *
                """,
                (expected_row_count, actual_row_count, output_checksum, run_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Active running execution '{run_id}' not found",
                details={"run_id": str(run_id)},
            )
        return _row_to_run(row)

    async def fail_run(
        self,
        *,
        run_id: UUID,
        error_code: str,
        error_message: str,
        actual_row_count: int = 0,
    ) -> RunRecord:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE run_registry
                SET status = 'failed',
                    actual_row_count = %s,
                    error_code = %s,
                    error_message = %s,
                    completed_at = now()
                WHERE run_id = %s
                RETURNING *
                """,
                (actual_row_count, error_code, error_message, run_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Run '{run_id}' does not exist",
                details={"run_id": str(run_id)},
            )
        return _row_to_run(row)

    async def get_run(self, run_id: UUID) -> RunRecord:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT * FROM run_registry WHERE run_id = %s", (run_id,))
            row = await cur.fetchone()
        if row is None:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"Run '{run_id}' does not exist",
                details={"run_id": str(run_id)},
            )
        return _row_to_run(row)

    async def list_snapshots(self, *, limit: int = 50) -> list[SnapshotRecord]:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT * FROM snapshots ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
            rows = await cur.fetchall()
        return [_row_to_snapshot(row) for row in rows]

    async def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT * FROM run_registry ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
            rows = await cur.fetchall()
        return [_row_to_run(row) for row in rows]


def _row_to_policy(row: dict[str, Any]) -> PolicyRecord:
    raw_cfg = row["config_json"]
    cfg_dict = json.loads(raw_cfg) if isinstance(raw_cfg, str) else dict(raw_cfg)
    return PolicyRecord(
        policy_id=UUID(str(row["policy_id"])),
        version=str(row["version"]),
        name=str(row["name"]),
        config=PolicyConfig.model_validate(cfg_dict),
        config_digest=str(row["config_digest"]),
        is_active=bool(row["is_active"]),
        created_at=ensure_utc(row["created_at"]),
    )


def _row_to_snapshot(row: dict[str, Any]) -> SnapshotRecord:
    raw_manifest = row["manifest_json"]
    manifest = json.loads(raw_manifest) if isinstance(raw_manifest, str) else dict(raw_manifest)
    sealed_at = row["sealed_at"]
    return SnapshotRecord(
        snapshot_id=UUID(str(row["snapshot_id"])),
        profile=row["profile"],
        root_seed=int(row["root_seed"]),
        warmup_start_ts=ensure_utc(row["warmup_start_ts"]),
        eval_start_ts=ensure_utc(row["eval_start_ts"]),
        eval_end_ts=ensure_utc(row["eval_end_ts"]),
        attribution_cutoff_ts=ensure_utc(row["attribution_cutoff_ts"]),
        entity_count=int(row["entity_count"]),
        telemetry_row_count=int(row["telemetry_row_count"]),
        checksum=row["checksum"],
        manifest_json=manifest,
        status=row["status"],
        created_at=ensure_utc(row["created_at"]),
        sealed_at=ensure_utc(sealed_at) if sealed_at is not None else None,
    )


def _row_to_run(row: dict[str, Any]) -> RunRecord:
    raw_manifest = row["reproducibility_manifest"]
    manifest = json.loads(raw_manifest) if isinstance(raw_manifest, str) else dict(raw_manifest)
    completed_at = row["completed_at"]
    parent_run_id = row["parent_run_id"]
    return RunRecord(
        run_id=UUID(str(row["run_id"])),
        parent_run_id=UUID(str(parent_run_id)) if parent_run_id is not None else None,
        run_type=row["run_type"],
        status=row["status"],
        policy_version=row["policy_version"],
        snapshot_id=UUID(str(row["snapshot_id"])),
        start_ts=ensure_utc(row["start_ts"]),
        end_ts=ensure_utc(row["end_ts"]),
        random_seed=int(row["random_seed"]),
        idempotency_key=row["idempotency_key"],
        request_payload_hash=str(row["request_payload_hash"]),
        reproducibility_manifest=manifest,
        expected_row_count=int(row["expected_row_count"]),
        actual_row_count=int(row["actual_row_count"]),
        output_checksum=row["output_checksum"],
        error_code=row["error_code"],
        error_message=row["error_message"],
        created_at=ensure_utc(row["created_at"]),
        completed_at=ensure_utc(completed_at) if completed_at is not None else None,
    )


def utc_now() -> datetime:
    return datetime.now(UTC)
