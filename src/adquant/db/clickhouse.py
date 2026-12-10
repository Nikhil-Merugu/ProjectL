from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import clickhouse_connect
import numpy as np
from clickhouse_connect.driver.client import Client

from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    EntityUniverseArrays,
    EntityUniverseRow,
    HourlyTelemetryArrays,
    HourlyTelemetryRow,
    OperationalSnapshotArrays,
    OperationalSnapshotRow,
    ReplayReportRow,
    SnapshotShockRow,
    compute_decision_checksum,
    compute_telemetry_checksum,
    ensure_utc,
)
from adquant.errors import AdquantError, ErrorCode

_SQL_CHECK_MIGRATIONS = """
SELECT version FROM schema_migrations
"""

_SQL_COUNT_ENTITY_UNIVERSE = """
SELECT count() FROM entity_universe WHERE snapshot_id = {snapshot_id:UUID}
"""

_SQL_COUNT_TELEMETRY = """
SELECT count() FROM hourly_telemetry WHERE snapshot_id = {snapshot_id:UUID}
"""

_SQL_COUNT_OPERATIONAL_SNAPSHOTS = """
SELECT count() FROM operational_snapshots WHERE snapshot_id = {snapshot_id:UUID}
"""

_SQL_COUNT_SHOCKS = """
SELECT count() FROM snapshot_shocks WHERE snapshot_id = {snapshot_id:UUID}
"""

_SQL_READ_SHOCKS = """
SELECT snapshot_id, shock_type, target_id, shock_hour_ts, before_value, after_value, notes
FROM snapshot_shocks
WHERE snapshot_id = {snapshot_id:UUID}
ORDER BY (shock_type, shock_hour_ts, target_id)
"""

_SQL_DELETE_EU = """
ALTER TABLE entity_universe
DELETE WHERE snapshot_id = {snapshot_id:UUID}
SETTINGS mutations_sync = 1
"""
_SQL_DELETE_TEL = """
ALTER TABLE hourly_telemetry
DELETE WHERE snapshot_id = {snapshot_id:UUID}
SETTINGS mutations_sync = 1
"""
_SQL_DELETE_OPS = """
ALTER TABLE operational_snapshots
DELETE WHERE snapshot_id = {snapshot_id:UUID}
SETTINGS mutations_sync = 1
"""
_SQL_DELETE_SHOCKS = """
ALTER TABLE snapshot_shocks
DELETE WHERE snapshot_id = {snapshot_id:UUID}
SETTINGS mutations_sync = 1
"""

_SQL_COUNT_DECISIONS = """
SELECT count() FROM bid_decision_log WHERE run_id = {run_id:UUID}
"""

_SQL_READ_ENTITY_UNIVERSE = """
SELECT
    campaign_id,
    search_term,
    sku_id,
    cluster_id,
    is_thin_data,
    initial_bid_cents
FROM entity_universe
WHERE snapshot_id = {snapshot_id:UUID}
ORDER BY (toString(campaign_id), search_term)
"""

_SQL_READ_TELEMETRY_RANGE = """
SELECT
    hour_ts,
    campaign_id,
    search_term,
    sku_id,
    cluster_id,
    impressions,
    clicks,
    orders,
    spend_cents,
    revenue_cents
FROM hourly_telemetry
WHERE snapshot_id = {snapshot_id:UUID}
  AND hour_ts >= {start_ts:DateTime('UTC')}
  AND hour_ts < {end_ts:DateTime('UTC')}
ORDER BY (campaign_id, search_term, hour_ts)
"""

_SQL_READ_OPERATIONAL_SNAPSHOTS = """
SELECT
    sku_id,
    campaign_id,
    effective_hour_ts,
    price_cents,
    cogs_cents,
    fulfillment_fee_cents,
    margin_fraction,
    inventory_units,
    avg_daily_sales,
    daily_budget_cents,
    campaign_status
FROM operational_snapshots
WHERE snapshot_id = {snapshot_id:UUID}
  AND effective_hour_ts >= {start_ts:DateTime('UTC')}
  AND effective_hour_ts < {end_ts:DateTime('UTC')}
ORDER BY (sku_id, campaign_id, effective_hour_ts)
"""

_SQL_READ_OPERATIONAL_SNAPSHOT_AT_HOUR = """
SELECT
    sku_id,
    campaign_id,
    effective_hour_ts,
    price_cents,
    cogs_cents,
    fulfillment_fee_cents,
    margin_fraction,
    inventory_units,
    avg_daily_sales,
    daily_budget_cents,
    campaign_status
FROM operational_snapshots
WHERE snapshot_id = {snapshot_id:UUID}
  AND effective_hour_ts = {decision_hour:DateTime('UTC')}
ORDER BY (sku_id, campaign_id, effective_hour_ts)
"""

_SQL_READ_PRIOR_RUN_BIDS = """
SELECT
    campaign_id,
    search_term,
    final_bid_cents,
    is_actionable,
    previous_bid_cents
FROM bid_decision_log
WHERE run_id = {run_id:UUID}
  AND decision_hour = {decision_hour:DateTime('UTC')}
ORDER BY (campaign_id, search_term)
"""

_SQL_READ_BID_DECISIONS = """
SELECT
    run_id,
    snapshot_id,
    policy_version,
    decision_hour,
    campaign_id,
    sku_id,
    search_term,
    cluster_id,
    is_dry_run,
    is_actionable,
    failure_code,
    trailing_clicks,
    trailing_orders,
    cluster_cvr,
    prior_source,
    prior_alpha0,
    prior_beta0,
    posterior_alpha,
    posterior_beta,
    selected_cvr,
    pricing_mode,
    aov_cents,
    aov_source,
    margin_fraction,
    target_profit_factor,
    expected_contribution_per_click_cents,
    previous_bid_cents,
    raw_bid_cents,
    inventory_before_cents,
    inventory_after_cents,
    budget_before_cents,
    budget_after_cents,
    delta_before_cents,
    delta_after_cents,
    bounds_before_cents,
    bounds_after_cents,
    pre_round_bid_cents,
    final_bid_cents,
    triggered_reasons,
    primary_reason,
    bypassed_constraints
FROM bid_decision_log
WHERE run_id = {run_id:UUID}
ORDER BY (decision_hour, campaign_id, search_term)
"""

_SQL_READ_REPLAY_REPORT = """
SELECT
    comparison_run_id,
    baseline_run_id,
    candidate_run_id,
    snapshot_id,
    report_version,
    report_json,
    report_checksum,
    created_at
FROM replay_reports
WHERE comparison_run_id = {comparison_run_id:UUID}
LIMIT 1
"""

_SQL_CAMPAIGN_EXISTS_IN_SNAPSHOT = """
SELECT count()
FROM entity_universe
WHERE snapshot_id = {snapshot_id:UUID}
  AND campaign_id = {campaign_id:UUID}
"""

# Native-grain pre-aggregation before joining prevents join fanout / multiplication
_SQL_READ_CAMPAIGN_HOURLY_FINANCIALS = """
WITH telemetry_hourly AS (
    SELECT
        hour_ts,
        sku_id,
        campaign_id,
        sum(impressions) AS impressions,
        sum(clicks) AS clicks,
        sum(orders) AS orders,
        sum(spend_cents) AS spend_cents,
        sum(revenue_cents) AS revenue_cents
    FROM hourly_telemetry
    WHERE snapshot_id = {snapshot_id:UUID}
      AND campaign_id = {campaign_id:UUID}
      AND hour_ts >= {start_ts:DateTime('UTC')}
      AND hour_ts < {end_ts:DateTime('UTC')}
    GROUP BY hour_ts, sku_id, campaign_id
),
ops_hourly AS (
    SELECT
        effective_hour_ts,
        sku_id,
        campaign_id,
        any(margin_fraction) AS margin_fraction
    FROM operational_snapshots
    WHERE snapshot_id = {snapshot_id:UUID}
      AND campaign_id = {campaign_id:UUID}
      AND effective_hour_ts >= {start_ts:DateTime('UTC')}
      AND effective_hour_ts < {end_ts:DateTime('UTC')}
    GROUP BY effective_hour_ts, sku_id, campaign_id
)
SELECT
    t.hour_ts,
    t.sku_id,
    t.impressions,
    t.clicks,
    t.orders,
    t.spend_cents,
    t.revenue_cents,
    o.margin_fraction
FROM telemetry_hourly AS t
INNER JOIN ops_hourly AS o
    ON t.hour_ts = o.effective_hour_ts
   AND t.sku_id = o.sku_id
   AND t.campaign_id = o.campaign_id
ORDER BY t.hour_ts, t.sku_id
"""

_SQL_READ_CAMPAIGN_HOURLY_SPEND_AND_CLICKS = """
SELECT
    hour_ts,
    sum(spend_cents) AS spend_cents,
    sum(clicks) AS clicks
FROM hourly_telemetry
WHERE snapshot_id = {snapshot_id:UUID}
  AND campaign_id = {campaign_id:UUID}
  AND hour_ts >= {start_ts:DateTime('UTC')}
  AND hour_ts < {end_ts:DateTime('UTC')}
GROUP BY hour_ts
ORDER BY hour_ts
"""

_SQL_READ_CAMPAIGN_HOURLY_DECISION_REASONS = """
SELECT
    decision_hour,
    arrayDistinct(groupArray(primary_reason)) AS reasons
FROM bid_decision_log
WHERE snapshot_id = {snapshot_id:UUID}
  AND campaign_id = {campaign_id:UUID}
  AND decision_hour >= {start_ts:DateTime('UTC')}
  AND decision_hour < {end_ts:DateTime('UTC')}
GROUP BY decision_hour
ORDER BY decision_hour
"""

_SQL_ATTRIBUTION_SELECT_PREFIX = """
SELECT
    run_id,
    snapshot_id,
    policy_version,
    decision_hour,
    campaign_id,
    sku_id,
    search_term,
    cluster_id,
    is_dry_run,
    is_actionable,
    failure_code,
    trailing_clicks,
    trailing_orders,
    cluster_cvr,
    prior_source,
    prior_alpha0,
    prior_beta0,
    posterior_alpha,
    posterior_beta,
    selected_cvr,
    pricing_mode,
    aov_cents,
    aov_source,
    margin_fraction,
    target_profit_factor,
    expected_contribution_per_click_cents,
    previous_bid_cents,
    raw_bid_cents,
    inventory_before_cents,
    inventory_after_cents,
    budget_before_cents,
    budget_after_cents,
    delta_before_cents,
    delta_after_cents,
    bounds_before_cents,
    bounds_after_cents,
    pre_round_bid_cents,
    final_bid_cents,
    triggered_reasons,
    primary_reason,
    bypassed_constraints
FROM bid_decision_log
WHERE sku_id = {sku_id:String}
  AND search_term = {search_term:String}
  AND decision_hour = {decision_hour:DateTime('UTC')}
"""

_SQL_ATTRIBUTION_BASE = (
    _SQL_ATTRIBUTION_SELECT_PREFIX + "ORDER BY (run_id, campaign_id, search_term)\n"
)
_SQL_ATTRIBUTION_WITH_CAMPAIGN = (
    _SQL_ATTRIBUTION_SELECT_PREFIX
    + "  AND campaign_id = {campaign_id:UUID}\n"
    + "ORDER BY (run_id, campaign_id, search_term)\n"
)
_SQL_ATTRIBUTION_WITH_RUN = (
    _SQL_ATTRIBUTION_SELECT_PREFIX
    + "  AND run_id = {run_id:UUID}\n"
    + "ORDER BY (run_id, campaign_id, search_term)\n"
)
_SQL_ATTRIBUTION_WITH_CAMPAIGN_AND_RUN = (
    _SQL_ATTRIBUTION_SELECT_PREFIX
    + "  AND campaign_id = {campaign_id:UUID}\n"
    + "  AND run_id = {run_id:UUID}\n"
    + "ORDER BY (run_id, campaign_id, search_term)\n"
)


class ClickHouseRepository:
    """ClickHouse analytical & audit repository with separate ingest/read-only clients."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ingest_client: Client | None = None
        self._analytics_client: Client | None = None

    def _query_settings(self) -> dict[str, Any]:
        return {
            "max_execution_time": self._settings.ch_query_timeout_sec,
            "max_memory_usage": self._settings.ch_max_memory_bytes,
        }

    def open(self) -> None:
        if self._ingest_client is None:
            self._ingest_client = clickhouse_connect.get_client(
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
        if self._analytics_client is None:
            self._analytics_client = clickhouse_connect.get_client(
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

    def close(self) -> None:
        if self._ingest_client is not None:
            self._ingest_client.close()
            self._ingest_client = None
        if self._analytics_client is not None:
            self._analytics_client.close()
            self._analytics_client = None

    def _require_ingest(self) -> Client:
        if self._ingest_client is None:
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "ClickHouse ingestion client is not open",
                retryable=True,
            )
        return self._ingest_client

    def _require_analytics(self) -> Client:
        if self._analytics_client is None:
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "ClickHouse analytics client is not open",
                retryable=True,
            )
        return self._analytics_client

    async def ping_and_check_migrations(
        self, required_versions: Sequence[str] = ("001_init.sql",)
    ) -> bool:
        client = self._require_analytics()

        def _check() -> bool:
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
        client = self._require_ingest()
        batch_size = self._settings.ch_batch_size

        def _write() -> BatchVerificationResult:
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
        client = self._require_ingest()
        batch_size = self._settings.ch_batch_size
        checksum = compute_telemetry_checksum(list(rows))

        def _write() -> BatchVerificationResult:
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
        client = self._require_ingest()
        batch_size = self._settings.ch_batch_size

        def _write() -> BatchVerificationResult:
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
        client = self._require_ingest()

        def _write() -> BatchVerificationResult:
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
        client = self._require_ingest()

        def _write() -> BatchVerificationResult:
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
        client = self._require_ingest()

        def _write() -> BatchVerificationResult:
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
        client = self._require_analytics()

        def _read() -> list[SnapshotShockRow]:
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
        client = self._require_ingest()

        def _delete() -> None:
            params = {"snapshot_id": snapshot_id}
            for stmt in (_SQL_DELETE_EU, _SQL_DELETE_TEL, _SQL_DELETE_OPS, _SQL_DELETE_SHOCKS):
                client.command(stmt, parameters=params, settings=self._query_settings())

        await asyncio.to_thread(_delete)

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        client = self._require_ingest()
        batch_size = self._settings.ch_batch_size
        checksum = compute_decision_checksum(list(rows))

        def _write() -> BatchVerificationResult:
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
        client = self._require_ingest()

        def _write() -> None:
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

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        client = self._require_analytics()

        def _read() -> EntityUniverseArrays:
            res = client.query(
                _SQL_READ_ENTITY_UNIVERSE,
                parameters={"snapshot_id": snapshot_id},
                settings=self._query_settings(),
                column_oriented=True,
                tz_mode="aware",
                query_tz="UTC",
            )
            cols = res.result_columns
            if not cols:
                return EntityUniverseArrays(
                    campaign_ids=[],
                    search_terms=[],
                    sku_ids=[],
                    cluster_ids=[],
                    is_thin_data=np.empty(0, dtype=np.uint8),
                    initial_bid_cents=np.empty(0, dtype=np.float64),
                )
            return EntityUniverseArrays(
                campaign_ids=[UUID(str(x)) for x in cols[0]],
                search_terms=[str(x) for x in cols[1]],
                sku_ids=[str(x) for x in cols[2]],
                cluster_ids=[str(x) for x in cols[3]],
                is_thin_data=np.asarray(cols[4], dtype=np.uint8),
                initial_bid_cents=np.asarray(cols[5], dtype=np.float64),
            )

        return await asyncio.to_thread(_read)

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        client = self._require_analytics()
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)

        def _read() -> HourlyTelemetryArrays:
            res = client.query(
                _SQL_READ_TELEMETRY_RANGE,
                parameters={
                    "snapshot_id": snapshot_id,
                    "start_ts": start_utc,
                    "end_ts": end_utc,
                },
                settings=self._query_settings(),
                column_oriented=True,
                tz_mode="aware",
                query_tz="UTC",
            )
            cols = res.result_columns
            if not cols:
                return HourlyTelemetryArrays(
                    hour_ts=[],
                    campaign_ids=[],
                    search_terms=[],
                    sku_ids=[],
                    cluster_ids=[],
                    impressions=np.empty(0, dtype=np.uint32),
                    clicks=np.empty(0, dtype=np.uint32),
                    orders=np.empty(0, dtype=np.uint32),
                    spend_cents=np.empty(0, dtype=np.uint64),
                    revenue_cents=np.empty(0, dtype=np.uint64),
                )
            return HourlyTelemetryArrays(
                hour_ts=[ensure_utc(x) for x in cols[0]],
                campaign_ids=[UUID(str(x)) for x in cols[1]],
                search_terms=[str(x) for x in cols[2]],
                sku_ids=[str(x) for x in cols[3]],
                cluster_ids=[str(x) for x in cols[4]],
                impressions=np.asarray(cols[5], dtype=np.uint32),
                clicks=np.asarray(cols[6], dtype=np.uint32),
                orders=np.asarray(cols[7], dtype=np.uint32),
                spend_cents=np.asarray(cols[8], dtype=np.uint64),
                revenue_cents=np.asarray(cols[9], dtype=np.uint64),
            )

        return await asyncio.to_thread(_read)

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        client = self._require_analytics()
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)

        def _read() -> OperationalSnapshotArrays:
            res = client.query(
                _SQL_READ_OPERATIONAL_SNAPSHOTS,
                parameters={
                    "snapshot_id": snapshot_id,
                    "start_ts": start_utc,
                    "end_ts": end_utc,
                },
                settings=self._query_settings(),
                column_oriented=True,
                tz_mode="aware",
                query_tz="UTC",
            )
            cols = res.result_columns
            if not cols:
                return OperationalSnapshotArrays(
                    sku_ids=[],
                    campaign_ids=[],
                    effective_hour_ts=[],
                    price_cents=np.empty(0, dtype=np.int64),
                    cogs_cents=np.empty(0, dtype=np.int64),
                    fulfillment_fee_cents=np.empty(0, dtype=np.int64),
                    margin_fraction=np.empty(0, dtype=np.float64),
                    inventory_units=np.empty(0, dtype=np.uint64),
                    avg_daily_sales=np.empty(0, dtype=np.float64),
                    daily_budget_cents=np.empty(0, dtype=np.uint64),
                    campaign_statuses=[],
                )
            return OperationalSnapshotArrays(
                sku_ids=[str(x) for x in cols[0]],
                campaign_ids=[UUID(str(x)) for x in cols[1]],
                effective_hour_ts=[ensure_utc(x) for x in cols[2]],
                price_cents=np.asarray(cols[3], dtype=np.int64),
                cogs_cents=np.asarray(cols[4], dtype=np.int64),
                fulfillment_fee_cents=np.asarray(cols[5], dtype=np.int64),
                margin_fraction=np.asarray(cols[6], dtype=np.float64),
                inventory_units=np.asarray(cols[7], dtype=np.uint64),
                avg_daily_sales=np.asarray(cols[8], dtype=np.float64),
                daily_budget_cents=np.asarray(cols[9], dtype=np.uint64),
                campaign_statuses=[str(x) for x in cols[10]],
            )

        return await asyncio.to_thread(_read)

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        client = self._require_analytics()

        def _read() -> list[BidDecisionRow]:
            res = client.query(
                _SQL_READ_BID_DECISIONS,
                parameters={"run_id": run_id},
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            rows: list[BidDecisionRow] = []
            for r in res.result_rows:
                rows.append(
                    BidDecisionRow(
                        run_id=UUID(str(r[0])),
                        snapshot_id=UUID(str(r[1])),
                        policy_version=str(r[2]),
                        decision_hour=ensure_utc(r[3]),
                        campaign_id=UUID(str(r[4])),
                        sku_id=str(r[5]),
                        search_term=str(r[6]),
                        cluster_id=str(r[7]),
                        is_dry_run=bool(r[8]),
                        is_actionable=bool(r[9]),
                        failure_code=str(r[10]),
                        trailing_clicks=int(r[11]),
                        trailing_orders=int(r[12]),
                        cluster_cvr=float(r[13]),
                        prior_source=str(r[14]),
                        prior_alpha0=float(r[15]),
                        prior_beta0=float(r[16]),
                        posterior_alpha=float(r[17]),
                        posterior_beta=float(r[18]),
                        selected_cvr=float(r[19]),
                        pricing_mode=r[20],
                        aov_cents=float(r[21]),
                        aov_source=r[22],
                        margin_fraction=float(r[23]),
                        target_profit_factor=float(r[24]),
                        expected_contribution_per_click_cents=float(r[25]),
                        previous_bid_cents=float(r[26]),
                        raw_bid_cents=float(r[27]),
                        inventory_before_cents=float(r[28]),
                        inventory_after_cents=float(r[29]),
                        budget_before_cents=float(r[30]),
                        budget_after_cents=float(r[31]),
                        delta_before_cents=float(r[32]),
                        delta_after_cents=float(r[33]),
                        bounds_before_cents=float(r[34]),
                        bounds_after_cents=float(r[35]),
                        pre_round_bid_cents=float(r[36]),
                        final_bid_cents=int(r[37]),
                        triggered_reasons=[str(x) for x in r[38]],
                        primary_reason=str(r[39]),
                        bypassed_constraints=[str(x) for x in r[40]],
                    )
                )
            return rows

        return await asyncio.to_thread(_read)

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        client = self._require_analytics()

        def _read() -> ReplayReportRow | None:
            res = client.query(
                _SQL_READ_REPLAY_REPORT,
                parameters={"comparison_run_id": comparison_run_id},
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            if not res.result_rows:
                return None
            r = res.result_rows[0]
            return ReplayReportRow(
                comparison_run_id=UUID(str(r[0])),
                baseline_run_id=UUID(str(r[1])),
                candidate_run_id=UUID(str(r[2])),
                snapshot_id=UUID(str(r[3])),
                report_version=str(r[4]),
                report_json=str(r[5]),
                report_checksum=str(r[6]),
                created_at=ensure_utc(r[7]),
            )

        return await asyncio.to_thread(_read)

    async def read_operational_snapshots_at_hour(
        self, snapshot_id: UUID, decision_hour: datetime
    ) -> OperationalSnapshotArrays:
        client = self._require_analytics()
        hour_utc = ensure_utc(decision_hour)

        def _read() -> OperationalSnapshotArrays:
            res = client.query(
                _SQL_READ_OPERATIONAL_SNAPSHOT_AT_HOUR,
                parameters={
                    "snapshot_id": snapshot_id,
                    "decision_hour": hour_utc,
                },
                settings=self._query_settings(),
                column_oriented=True,
                tz_mode="aware",
                query_tz="UTC",
            )
            cols = res.result_columns
            if not cols:
                return OperationalSnapshotArrays(
                    sku_ids=[],
                    campaign_ids=[],
                    effective_hour_ts=[],
                    price_cents=np.empty(0, dtype=np.int64),
                    cogs_cents=np.empty(0, dtype=np.int64),
                    fulfillment_fee_cents=np.empty(0, dtype=np.int64),
                    margin_fraction=np.empty(0, dtype=np.float64),
                    inventory_units=np.empty(0, dtype=np.uint64),
                    avg_daily_sales=np.empty(0, dtype=np.float64),
                    daily_budget_cents=np.empty(0, dtype=np.uint64),
                    campaign_statuses=[],
                )
            return OperationalSnapshotArrays(
                sku_ids=[str(x) for x in cols[0]],
                campaign_ids=[UUID(str(x)) for x in cols[1]],
                effective_hour_ts=[ensure_utc(x) for x in cols[2]],
                price_cents=np.asarray(cols[3], dtype=np.int64),
                cogs_cents=np.asarray(cols[4], dtype=np.int64),
                fulfillment_fee_cents=np.asarray(cols[5], dtype=np.int64),
                margin_fraction=np.asarray(cols[6], dtype=np.float64),
                inventory_units=np.asarray(cols[7], dtype=np.uint64),
                avg_daily_sales=np.asarray(cols[8], dtype=np.float64),
                daily_budget_cents=np.asarray(cols[9], dtype=np.uint64),
                campaign_statuses=[str(x) for x in cols[10]],
            )

        return await asyncio.to_thread(_read)

    async def read_prior_run_bids(
        self, run_id: UUID, decision_hour: datetime
    ) -> dict[tuple[UUID, str], float]:
        client = self._require_analytics()
        hour_utc = ensure_utc(decision_hour)

        def _read() -> dict[tuple[UUID, str], float]:
            res = client.query(
                _SQL_READ_PRIOR_RUN_BIDS,
                parameters={"run_id": run_id, "decision_hour": hour_utc},
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            bids: dict[tuple[UUID, str], float] = {}
            for r in res.result_rows:
                cid = UUID(str(r[0]))
                term = str(r[1])
                final_bid = int(r[2])
                is_actionable = bool(r[3])
                prev_bid = float(r[4])
                bids[(cid, term)] = float(final_bid) if is_actionable else prev_bid
            return bids

        return await asyncio.to_thread(_read)

    async def campaign_exists_in_snapshot(
        self, snapshot_id: UUID, campaign_id: UUID
    ) -> bool:
        client = self._require_analytics()

        def _read() -> bool:
            res = client.query(
                _SQL_CAMPAIGN_EXISTS_IN_SNAPSHOT,
                parameters={"snapshot_id": snapshot_id, "campaign_id": campaign_id},
                settings=self._query_settings(),
            )
            return bool(res.result_rows and int(res.result_rows[0][0]) > 0)

        return await asyncio.to_thread(_read)

    async def read_campaign_hourly_financials(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[CampaignHourlyFinancialRow]:
        client = self._require_analytics()
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)

        def _read() -> list[CampaignHourlyFinancialRow]:
            res = client.query(
                _SQL_READ_CAMPAIGN_HOURLY_FINANCIALS,
                parameters={
                    "snapshot_id": snapshot_id,
                    "campaign_id": campaign_id,
                    "start_ts": s_utc,
                    "end_ts": e_utc,
                },
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            return [
                CampaignHourlyFinancialRow(
                    hour_ts=ensure_utc(r[0]),
                    sku_id=str(r[1]),
                    impressions=int(r[2]),
                    clicks=int(r[3]),
                    orders=int(r[4]),
                    spend_cents=int(r[5]),
                    revenue_cents=int(r[6]),
                    historical_margin_fraction=float(r[7]),
                )
                for r in res.result_rows
            ]

        return await asyncio.to_thread(_read)

    async def read_campaign_hourly_spend_and_clicks(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[CampaignHourlySpendRow]:
        client = self._require_analytics()
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)

        def _read() -> list[CampaignHourlySpendRow]:
            res = client.query(
                _SQL_READ_CAMPAIGN_HOURLY_SPEND_AND_CLICKS,
                parameters={
                    "snapshot_id": snapshot_id,
                    "campaign_id": campaign_id,
                    "start_ts": s_utc,
                    "end_ts": e_utc,
                },
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            return [
                CampaignHourlySpendRow(
                    hour_ts=ensure_utc(r[0]),
                    spend_cents=int(r[1]),
                    clicks=int(r[2]),
                )
                for r in res.result_rows
            ]

        return await asyncio.to_thread(_read)

    async def read_campaign_hourly_decision_reasons(
        self,
        snapshot_id: UUID,
        campaign_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
    ) -> dict[datetime, list[str]]:
        client = self._require_analytics()
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)

        def _read() -> dict[datetime, list[str]]:
            res = client.query(
                _SQL_READ_CAMPAIGN_HOURLY_DECISION_REASONS,
                parameters={
                    "snapshot_id": snapshot_id,
                    "campaign_id": campaign_id,
                    "start_ts": s_utc,
                    "end_ts": e_utc,
                },
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            out: dict[datetime, list[str]] = {}
            for r in res.result_rows:
                hr = ensure_utc(r[0])
                out[hr] = sorted({str(x) for x in r[1]})
            return out

        return await asyncio.to_thread(_read)

    async def query_bid_decisions_for_attribution(
        self,
        *,
        sku_id: str,
        search_term: str,
        decision_hour: datetime,
        campaign_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[BidDecisionRow]:
        client = self._require_analytics()
        hour_utc = ensure_utc(decision_hour)

        params: dict[str, Any] = {
            "sku_id": sku_id,
            "search_term": search_term,
            "decision_hour": hour_utc,
        }
        if campaign_id is not None and run_id is not None:
            sql = _SQL_ATTRIBUTION_WITH_CAMPAIGN_AND_RUN
            params["campaign_id"] = campaign_id
            params["run_id"] = run_id
        elif campaign_id is not None:
            sql = _SQL_ATTRIBUTION_WITH_CAMPAIGN
            params["campaign_id"] = campaign_id
        elif run_id is not None:
            sql = _SQL_ATTRIBUTION_WITH_RUN
            params["run_id"] = run_id
        else:
            sql = _SQL_ATTRIBUTION_BASE

        def _read() -> list[BidDecisionRow]:
            res = client.query(
                sql,
                parameters=params,
                settings=self._query_settings(),
                tz_mode="aware",
                query_tz="UTC",
            )
            return [
                BidDecisionRow(
                    run_id=UUID(str(r[0])),
                    snapshot_id=UUID(str(r[1])),
                    policy_version=str(r[2]),
                    decision_hour=ensure_utc(r[3]),
                    campaign_id=UUID(str(r[4])),
                    sku_id=str(r[5]),
                    search_term=str(r[6]),
                    cluster_id=str(r[7]),
                    is_dry_run=bool(r[8]),
                    is_actionable=bool(r[9]),
                    failure_code=str(r[10]),
                    trailing_clicks=int(r[11]),
                    trailing_orders=int(r[12]),
                    cluster_cvr=float(r[13]),
                    prior_source=str(r[14]),
                    prior_alpha0=float(r[15]),
                    prior_beta0=float(r[16]),
                    posterior_alpha=float(r[17]),
                    posterior_beta=float(r[18]),
                    selected_cvr=float(r[19]),
                    pricing_mode=r[20],
                    aov_cents=float(r[21]),
                    aov_source=r[22],
                    margin_fraction=float(r[23]),
                    target_profit_factor=float(r[24]),
                    expected_contribution_per_click_cents=float(r[25]),
                    previous_bid_cents=float(r[26]),
                    raw_bid_cents=float(r[27]),
                    inventory_before_cents=float(r[28]),
                    inventory_after_cents=float(r[29]),
                    budget_before_cents=float(r[30]),
                    budget_after_cents=float(r[31]),
                    delta_before_cents=float(r[32]),
                    delta_after_cents=float(r[33]),
                    bounds_before_cents=float(r[34]),
                    bounds_after_cents=float(r[35]),
                    pre_round_bid_cents=float(r[36]),
                    final_bid_cents=int(r[37]),
                    triggered_reasons=[str(x) for x in r[38]],
                    primary_reason=str(r[39]),
                    bypassed_constraints=[str(x) for x in r[40]],
                )
                for r in res.result_rows
            ]

        return await asyncio.to_thread(_read)
