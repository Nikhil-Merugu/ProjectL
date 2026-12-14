from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Iterable, Sequence
from typing import Any
from uuid import UUID

import clickhouse_connect
from clickhouse_connect.driver.client import Client

from adquant.config import Settings
from adquant.db.clickhouse_queries import (
    _SQL_ATTRIBUTION_BASE as _SQL_ATTRIBUTION_BASE,
)
from adquant.db.clickhouse_queries import (
    _SQL_ATTRIBUTION_WITH_CAMPAIGN as _SQL_ATTRIBUTION_WITH_CAMPAIGN,
)
from adquant.db.clickhouse_queries import (
    _SQL_ATTRIBUTION_WITH_CAMPAIGN_AND_RUN as _SQL_ATTRIBUTION_WITH_CAMPAIGN_AND_RUN,
)
from adquant.db.clickhouse_queries import (
    _SQL_ATTRIBUTION_WITH_RUN as _SQL_ATTRIBUTION_WITH_RUN,
)
from adquant.db.clickhouse_queries import (
    _SQL_CHECK_MIGRATIONS,
    _SQL_COUNT_DECISIONS,
    _SQL_COUNT_ENTITY_UNIVERSE,
    _SQL_COUNT_OPERATIONAL_SNAPSHOTS,
    _SQL_COUNT_SHOCKS,
    _SQL_COUNT_TELEMETRY,
    _SQL_DELETE_EU,
    _SQL_DELETE_OPS,
    _SQL_DELETE_SHOCKS,
    _SQL_DELETE_TEL,
    _SQL_READ_SHOCKS,
    ClickHouseAnalyticsMixin,
)
from adquant.db.clickhouse_queries import (
    _SQL_READ_CAMPAIGN_HOURLY_FINANCIALS as _SQL_READ_CAMPAIGN_HOURLY_FINANCIALS,
)
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    EntityUniverseRow,
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    ReplayReportRow,
    SnapshotShockRow,
    compute_decision_checksum,
    compute_telemetry_checksum,
    ensure_utc,
)
from adquant.errors import AdquantError, ErrorCode


class ClickHouseRepository(ClickHouseAnalyticsMixin):
    """Thread-safe ClickHouse analytical & audit repository with per-thread clients."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._opened = False
        self._clients_lock = threading.Lock()
        self._thread_local = threading.local()
        self._all_clients: list[Client] = []

    def _query_settings(self) -> dict[str, Any]:
        return {
            "max_execution_time": self._settings.ch_query_timeout_sec,
            "max_memory_usage": self._settings.ch_max_memory_bytes,
        }

    def _new_ingest_client(self) -> Client:
        client = clickhouse_connect.get_client(
            host=self._settings.ch_host,
            port=self._settings.ch_port,
            username=self._settings.ch_ingest_user,
            password=self._settings.ch_ingest_password.get_secret_value(),
            database=self._settings.ch_database,
            connect_timeout=self._settings.ch_query_timeout_sec,
            send_receive_timeout=self._settings.ch_query_timeout_sec,
            autogenerate_session_id=False,
            settings=self._query_settings(),
        )
        with self._clients_lock:
            self._all_clients.append(client)
        return client

    def _new_analytics_client(self) -> Client:
        client = clickhouse_connect.get_client(
            host=self._settings.ch_host,
            port=self._settings.ch_port,
            username=self._settings.ch_analytics_user,
            password=self._settings.ch_analytics_password.get_secret_value(),
            database=self._settings.ch_database,
            connect_timeout=self._settings.ch_query_timeout_sec,
            send_receive_timeout=self._settings.ch_query_timeout_sec,
            autogenerate_session_id=False,
            settings=self._query_settings(),
        )
        with self._clients_lock:
            self._all_clients.append(client)
        return client

    def open(self) -> None:
        if self._opened:
            return
        ingest_c = self._new_ingest_client()
        try:
            analytics_c = self._new_analytics_client()
        except Exception:
            with self._clients_lock:
                if ingest_c in self._all_clients:
                    self._all_clients.remove(ingest_c)
            ingest_c.close()
            raise
        self._thread_local.ingest_client = ingest_c
        self._thread_local.analytics_client = analytics_c
        with self._clients_lock:
            self._opened = True

    def close(self) -> None:
        with self._clients_lock:
            self._opened = False
            clients = list(self._all_clients)
            self._all_clients.clear()
            self._thread_local = threading.local()
        for client in clients:
            client.close()

    def _ensure_open(self) -> None:
        if not self._opened:
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "ClickHouse repository is not open",
                retryable=True,
            )

    def _require_ingest(self) -> Client:
        self._ensure_open()
        client: Client | None = getattr(self._thread_local, "ingest_client", None)
        if client is None:
            client = self._new_ingest_client()
            self._thread_local.ingest_client = client
        return client

    def _require_analytics(self) -> Client:
        self._ensure_open()
        client: Client | None = getattr(self._thread_local, "analytics_client", None)
        if client is None:
            client = self._new_analytics_client()
            self._thread_local.analytics_client = client
        return client

    async def ping_and_check_migrations(
        self, required_versions: Sequence[str] = ("001_init.sql",)
    ) -> bool:
        self._ensure_open()

        def _check() -> bool:
            client = self._require_analytics()
            try:
                res = client.query(_SQL_CHECK_MIGRATIONS, settings=self._query_settings())
                applied = {str(r[0]) for r in res.result_rows}
                return all(v in applied for v in required_versions)
            except Exception:
                return False

        return await asyncio.to_thread(_check)

    async def insert_entity_universe(
        self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
    ) -> BatchVerificationResult:
        self._ensure_open()
        batch_size = self._settings.ch_batch_size

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            hasher = hashlib.sha256()
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset : offset + batch_size]
                columns = [
                    [r.snapshot_id for r in chunk],
                    [r.campaign_id for r in chunk],
                    [r.search_term for r in chunk],
                    [r.sku_id for r in chunk],
                    [r.cluster_id for r in chunk],
                    [1 if r.is_thin_data else 0 for r in chunk],
                    [float(r.initial_bid_cents) for r in chunk],
                ]
                client.insert(
                    "entity_universe",
                    columns,
                    column_names=[
                        "snapshot_id",
                        "campaign_id",
                        "search_term",
                        "sku_id",
                        "cluster_id",
                        "is_thin_data",
                        "initial_bid_cents",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
                for r in chunk:
                    hasher.update(
                        (
                            f"{r.campaign_id}|{r.search_term}|{r.sku_id}|"
                            f"{r.cluster_id}|{int(r.is_thin_data)}|{r.initial_bid_cents:.4f}\n"
                        ).encode()
                    )
            count_res = client.query(
                _SQL_COUNT_ENTITY_UNIVERSE,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != len(rows):
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse entity_universe verification count mismatch",
                    details={"expected": len(rows), "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=len(rows),
                verified_rows=verified,
                checksum=hasher.hexdigest(),
            )

        return await asyncio.to_thread(_write)

    async def insert_hourly_telemetry(
        self, snapshot_id: UUID, rows: Sequence[HourlyTelemetryRow]
    ) -> BatchVerificationResult:
        self._ensure_open()
        batch_size = self._settings.ch_batch_size
        checksum = compute_telemetry_checksum(list(rows))

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset : offset + batch_size]
                columns = [
                    [r.snapshot_id for r in chunk],
                    [ensure_utc(r.hour_ts) for r in chunk],
                    [r.campaign_id for r in chunk],
                    [r.search_term for r in chunk],
                    [r.sku_id for r in chunk],
                    [r.cluster_id for r in chunk],
                    [int(r.impressions) for r in chunk],
                    [int(r.clicks) for r in chunk],
                    [int(r.orders) for r in chunk],
                    [int(r.spend_cents) for r in chunk],
                    [int(r.revenue_cents) for r in chunk],
                ]
                client.insert(
                    "hourly_telemetry",
                    columns,
                    column_names=[
                        "snapshot_id",
                        "hour_ts",
                        "campaign_id",
                        "search_term",
                        "sku_id",
                        "cluster_id",
                        "impressions",
                        "clicks",
                        "orders",
                        "spend_cents",
                        "revenue_cents",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
            count_res = client.query(
                _SQL_COUNT_TELEMETRY,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != len(rows):
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse hourly_telemetry verification count mismatch",
                    details={"expected": len(rows), "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=len(rows),
                verified_rows=verified,
                checksum=checksum,
            )

        return await asyncio.to_thread(_write)

    async def insert_operational_snapshots(
        self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
    ) -> BatchVerificationResult:
        self._ensure_open()
        batch_size = self._settings.ch_batch_size

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset : offset + batch_size]
                columns = [
                    [r.snapshot_id for r in chunk],
                    [r.sku_id for r in chunk],
                    [r.campaign_id for r in chunk],
                    [ensure_utc(r.effective_hour_ts) for r in chunk],
                    [int(r.price_cents) for r in chunk],
                    [int(r.cogs_cents) for r in chunk],
                    [int(r.fulfillment_fee_cents) for r in chunk],
                    [float(r.margin_fraction) for r in chunk],
                    [int(r.inventory_units) for r in chunk],
                    [float(r.avg_daily_sales) for r in chunk],
                    [int(r.daily_budget_cents) for r in chunk],
                    [r.campaign_status for r in chunk],
                ]
                client.insert(
                    "operational_snapshots",
                    columns,
                    column_names=[
                        "snapshot_id",
                        "sku_id",
                        "campaign_id",
                        "effective_hour_ts",
                        "price_cents",
                        "cogs_cents",
                        "fulfillment_fee_cents",
                        "margin_fraction",
                        "inventory_units",
                        "avg_daily_sales",
                        "daily_budget_cents",
                        "campaign_status",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
            count_res = client.query(
                _SQL_COUNT_OPERATIONAL_SNAPSHOTS,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != len(rows):
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse operational_snapshots verification count mismatch",
                    details={"expected": len(rows), "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=len(rows),
                verified_rows=verified,
                checksum="",
            )

        return await asyncio.to_thread(_write)

    async def stream_operational_snapshots(
        self, snapshot_id: UUID, batches: Iterable[Sequence[OperationalSnapshotRow]]
    ) -> BatchVerificationResult:
        self._ensure_open()

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            total_rows = 0
            hasher = hashlib.sha256()
            for chunk in batches:
                if not chunk:
                    continue
                columns = [
                    [r.snapshot_id for r in chunk],
                    [r.sku_id for r in chunk],
                    [r.campaign_id for r in chunk],
                    [ensure_utc(r.effective_hour_ts) for r in chunk],
                    [int(r.price_cents) for r in chunk],
                    [int(r.cogs_cents) for r in chunk],
                    [int(r.fulfillment_fee_cents) for r in chunk],
                    [float(r.margin_fraction) for r in chunk],
                    [int(r.inventory_units) for r in chunk],
                    [float(r.avg_daily_sales) for r in chunk],
                    [int(r.daily_budget_cents) for r in chunk],
                    [r.campaign_status for r in chunk],
                ]
                client.insert(
                    "operational_snapshots",
                    columns,
                    column_names=[
                        "snapshot_id",
                        "sku_id",
                        "campaign_id",
                        "effective_hour_ts",
                        "price_cents",
                        "cogs_cents",
                        "fulfillment_fee_cents",
                        "margin_fraction",
                        "inventory_units",
                        "avg_daily_sales",
                        "daily_budget_cents",
                        "campaign_status",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
                for r in chunk:
                    hasher.update(
                        (
                            f"{r.sku_id}|{r.campaign_id}|"
                            f"{ensure_utc(r.effective_hour_ts).isoformat()}|"
                            f"{r.price_cents}|{r.inventory_units}|{r.daily_budget_cents}\n"
                        ).encode()
                    )
                total_rows += len(chunk)

            count_res = client.query(
                _SQL_COUNT_OPERATIONAL_SNAPSHOTS,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != total_rows:
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse operational_snapshots verification count mismatch",
                    details={"expected": total_rows, "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=total_rows,
                verified_rows=verified,
                checksum=hasher.hexdigest(),
            )

        return await asyncio.to_thread(_write)

    async def stream_hourly_telemetry(
        self, snapshot_id: UUID, batches: Iterable[Sequence[HourlyTelemetryRow]]
    ) -> BatchVerificationResult:
        self._ensure_open()

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            total_rows = 0
            hasher = hashlib.sha256()
            for chunk in batches:
                if not chunk:
                    continue
                columns = [
                    [r.snapshot_id for r in chunk],
                    [ensure_utc(r.hour_ts) for r in chunk],
                    [r.campaign_id for r in chunk],
                    [r.search_term for r in chunk],
                    [r.sku_id for r in chunk],
                    [r.cluster_id for r in chunk],
                    [int(r.impressions) for r in chunk],
                    [int(r.clicks) for r in chunk],
                    [int(r.orders) for r in chunk],
                    [int(r.spend_cents) for r in chunk],
                    [int(r.revenue_cents) for r in chunk],
                ]
                client.insert(
                    "hourly_telemetry",
                    columns,
                    column_names=[
                        "snapshot_id",
                        "hour_ts",
                        "campaign_id",
                        "search_term",
                        "sku_id",
                        "cluster_id",
                        "impressions",
                        "clicks",
                        "orders",
                        "spend_cents",
                        "revenue_cents",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
                for r in chunk:
                    hasher.update(
                        (
                            f"{r.campaign_id}|{r.search_term}|"
                            f"{ensure_utc(r.hour_ts).isoformat()}|"
                            f"{r.impressions}|{r.clicks}|{r.orders}|"
                            f"{r.spend_cents}|{r.revenue_cents}\n"
                        ).encode()
                    )
                total_rows += len(chunk)

            count_res = client.query(
                _SQL_COUNT_TELEMETRY,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != total_rows:
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse hourly_telemetry verification count mismatch",
                    details={"expected": total_rows, "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=total_rows,
                verified_rows=verified,
                checksum=hasher.hexdigest(),
            )

        return await asyncio.to_thread(_write)

    async def insert_snapshot_shocks(
        self, snapshot_id: UUID, rows: Sequence[SnapshotShockRow]
    ) -> BatchVerificationResult:
        self._ensure_open()

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            if rows:
                columns = [
                    [r.snapshot_id for r in rows],
                    [r.shock_type for r in rows],
                    [r.target_id for r in rows],
                    [ensure_utc(r.shock_hour_ts) for r in rows],
                    [float(r.before_value) for r in rows],
                    [float(r.after_value) for r in rows],
                    [r.notes for r in rows],
                ]
                client.insert(
                    "snapshot_shocks",
                    columns,
                    column_names=[
                        "snapshot_id",
                        "shock_type",
                        "target_id",
                        "shock_hour_ts",
                        "before_value",
                        "after_value",
                        "notes",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
            count_res = client.query(
                _SQL_COUNT_SHOCKS,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != len(rows):
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse snapshot_shocks verification count mismatch",
                    details={"expected": len(rows), "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=len(rows),
                verified_rows=verified,
                checksum="",
            )

        return await asyncio.to_thread(_write)

    async def read_snapshot_shocks(self, snapshot_id: UUID) -> list[SnapshotShockRow]:
        self._ensure_open()

        def _read() -> list[SnapshotShockRow]:
            client = self._require_analytics()
            res = client.query(
                _SQL_READ_SHOCKS,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            return [
                SnapshotShockRow(
                    snapshot_id=UUID(str(r[0])),
                    shock_type=str(r[1]),
                    target_id=str(r[2]),
                    shock_hour_ts=ensure_utc(r[3]),
                    before_value=float(r[4]),
                    after_value=float(r[5]),
                    notes=str(r[6]),
                )
                for r in res.result_rows
            ]

        return await asyncio.to_thread(_read)

    async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
        self._ensure_open()

        def _delete() -> None:
            client = self._require_ingest()
            params = {"snapshot_id": snapshot_id}
            for stmt in (_SQL_DELETE_EU, _SQL_DELETE_TEL, _SQL_DELETE_OPS, _SQL_DELETE_SHOCKS):
                client.command(stmt, parameters=params, settings=self._query_settings())

        await asyncio.to_thread(_delete)

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        self._ensure_open()
        batch_size = self._settings.ch_batch_size
        checksum = compute_decision_checksum(list(rows))

        def _write() -> BatchVerificationResult:
            client = self._require_ingest()
            for offset in range(0, len(rows), batch_size):
                chunk = rows[offset : offset + batch_size]
                columns = [
                    [r.run_id for r in chunk],
                    [r.snapshot_id for r in chunk],
                    [r.policy_version for r in chunk],
                    [ensure_utc(r.decision_hour) for r in chunk],
                    [r.campaign_id for r in chunk],
                    [r.sku_id for r in chunk],
                    [r.search_term for r in chunk],
                    [r.cluster_id for r in chunk],
                    [1 if r.is_dry_run else 0 for r in chunk],
                    [1 if r.is_actionable else 0 for r in chunk],
                    [r.failure_code for r in chunk],
                    [int(r.trailing_clicks) for r in chunk],
                    [int(r.trailing_orders) for r in chunk],
                    [float(r.cluster_cvr) for r in chunk],
                    [r.prior_source for r in chunk],
                    [float(r.prior_alpha0) for r in chunk],
                    [float(r.prior_beta0) for r in chunk],
                    [float(r.posterior_alpha) for r in chunk],
                    [float(r.posterior_beta) for r in chunk],
                    [float(r.selected_cvr) for r in chunk],
                    [r.pricing_mode for r in chunk],
                    [float(r.aov_cents) for r in chunk],
                    [r.aov_source for r in chunk],
                    [float(r.margin_fraction) for r in chunk],
                    [float(r.target_profit_factor) for r in chunk],
                    [float(r.expected_contribution_per_click_cents) for r in chunk],
                    [float(r.previous_bid_cents) for r in chunk],
                    [float(r.raw_bid_cents) for r in chunk],
                    [float(r.inventory_before_cents) for r in chunk],
                    [float(r.inventory_after_cents) for r in chunk],
                    [float(r.budget_before_cents) for r in chunk],
                    [float(r.budget_after_cents) for r in chunk],
                    [float(r.delta_before_cents) for r in chunk],
                    [float(r.delta_after_cents) for r in chunk],
                    [float(r.bounds_before_cents) for r in chunk],
                    [float(r.bounds_after_cents) for r in chunk],
                    [float(r.pre_round_bid_cents) for r in chunk],
                    [int(r.final_bid_cents) for r in chunk],
                    [list(r.triggered_reasons) for r in chunk],
                    [r.primary_reason for r in chunk],
                    [list(r.bypassed_constraints) for r in chunk],
                ]
                client.insert(
                    "bid_decision_log",
                    columns,
                    column_names=[
                        "run_id",
                        "snapshot_id",
                        "policy_version",
                        "decision_hour",
                        "campaign_id",
                        "sku_id",
                        "search_term",
                        "cluster_id",
                        "is_dry_run",
                        "is_actionable",
                        "failure_code",
                        "trailing_clicks",
                        "trailing_orders",
                        "cluster_cvr",
                        "prior_source",
                        "prior_alpha0",
                        "prior_beta0",
                        "posterior_alpha",
                        "posterior_beta",
                        "selected_cvr",
                        "pricing_mode",
                        "aov_cents",
                        "aov_source",
                        "margin_fraction",
                        "target_profit_factor",
                        "expected_contribution_per_click_cents",
                        "previous_bid_cents",
                        "raw_bid_cents",
                        "inventory_before_cents",
                        "inventory_after_cents",
                        "budget_before_cents",
                        "budget_after_cents",
                        "delta_before_cents",
                        "delta_after_cents",
                        "bounds_before_cents",
                        "bounds_after_cents",
                        "pre_round_bid_cents",
                        "final_bid_cents",
                        "triggered_reasons",
                        "primary_reason",
                        "bypassed_constraints",
                    ],
                    column_oriented=True,
                    settings=self._query_settings(),
                )
            count_res = client.query(
                _SQL_COUNT_DECISIONS,
                parameters={"run_id": run_id},
                settings=self._query_settings(),
            )
            verified = int(count_res.result_rows[0][0])
            if verified != len(rows):
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    "ClickHouse bid_decision_log verification count mismatch",
                    details={"expected": len(rows), "verified": verified},
                )
            return BatchVerificationResult(
                expected_rows=len(rows),
                verified_rows=verified,
                checksum=checksum,
            )

        return await asyncio.to_thread(_write)

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        self._ensure_open()

        def _write() -> None:
            client = self._require_ingest()
            client.insert(
                "replay_reports",
                [
                    [report.comparison_run_id],
                    [report.baseline_run_id],
                    [report.candidate_run_id],
                    [report.snapshot_id],
                    [report.report_version],
                    [report.report_json],
                    [report.report_checksum],
                    [ensure_utc(report.created_at)],
                ],
                column_names=[
                    "comparison_run_id",
                    "baseline_run_id",
                    "candidate_run_id",
                    "snapshot_id",
                    "report_version",
                    "report_json",
                    "report_checksum",
                    "created_at",
                ],
                column_oriented=True,
                settings=self._query_settings(),
            )

        await asyncio.to_thread(_write)

