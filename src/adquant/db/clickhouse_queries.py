from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from uuid import UUID

import numpy as np
from clickhouse_connect.driver.client import Client

from adquant.db.models import (
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    OperationalSnapshotArrays,
    ReplayReportRow,
    ensure_utc,
)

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

_SQL_READ_TELEMETRY_WINDOW_AGGREGATES = """
SELECT
    bucket_ts AS hour_ts,
    campaign_id,
    search_term,
    sku_id,
    cluster_id,
    sum(impressions) AS impressions,
    sum(clicks) AS clicks,
    sum(orders) AS orders,
    sum(spend_cents) AS spend_cents,
    sum(revenue_cents) AS revenue_cents
FROM (
    SELECT
        if(
            hour_ts >= {midnight_ts:DateTime('UTC')},
            {midnight_ts:DateTime('UTC')},
            {start_ts:DateTime('UTC')}
        ) AS bucket_ts,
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
)
GROUP BY bucket_ts, campaign_id, search_term, sku_id, cluster_id
ORDER BY (campaign_id, search_term, bucket_ts)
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


class ClickHouseAnalyticsMixin:
    """Read-only analytical & audit query methods for ClickHouseRepository."""

    def _ensure_open(self) -> None:
        raise NotImplementedError

    def _require_analytics(self) -> Client:
        raise NotImplementedError

    def _query_settings(self) -> dict[str, Any]:
        raise NotImplementedError

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        self._ensure_open()

        def _read() -> EntityUniverseArrays:
            client = self._require_analytics()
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

    @staticmethod
    def _build_telemetry_arrays(cols: list[Any]) -> HourlyTelemetryArrays:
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

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        self._ensure_open()
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)

        def _read() -> HourlyTelemetryArrays:
            client = self._require_analytics()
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
            return self._build_telemetry_arrays(res.result_columns)

        return await asyncio.to_thread(_read)

    async def read_window_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        """Push 30d + intraday telemetry aggregation into ClickHouse SQL for single-hour runs."""
        self._ensure_open()
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)
        midnight_utc = end_utc.replace(hour=0, minute=0, second=0, microsecond=0)

        def _read() -> HourlyTelemetryArrays:
            client = self._require_analytics()
            res = client.query(
                _SQL_READ_TELEMETRY_WINDOW_AGGREGATES,
                parameters={
                    "snapshot_id": snapshot_id,
                    "start_ts": start_utc,
                    "end_ts": end_utc,
                    "midnight_ts": midnight_utc,
                },
                settings=self._query_settings(),
                column_oriented=True,
                tz_mode="aware",
                query_tz="UTC",
            )
            return self._build_telemetry_arrays(res.result_columns)

        return await asyncio.to_thread(_read)

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        self._ensure_open()
        start_utc = ensure_utc(start_ts)
        end_utc = ensure_utc(end_ts)

        def _read() -> OperationalSnapshotArrays:
            client = self._require_analytics()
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
        self._ensure_open()

        def _read() -> list[BidDecisionRow]:
            client = self._require_analytics()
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
        self._ensure_open()

        def _read() -> ReplayReportRow | None:
            client = self._require_analytics()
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
        self._ensure_open()
        hour_utc = ensure_utc(decision_hour)

        def _read() -> OperationalSnapshotArrays:
            client = self._require_analytics()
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
        self._ensure_open()
        hour_utc = ensure_utc(decision_hour)

        def _read() -> dict[tuple[UUID, str], float]:
            client = self._require_analytics()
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
        self._ensure_open()

        def _read() -> bool:
            client = self._require_analytics()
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
        self._ensure_open()
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)

        def _read() -> list[CampaignHourlyFinancialRow]:
            client = self._require_analytics()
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
        self._ensure_open()
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)

        def _read() -> list[CampaignHourlySpendRow]:
            client = self._require_analytics()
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
        self._ensure_open()
        s_utc = ensure_utc(start_ts)
        e_utc = ensure_utc(end_ts)

        def _read() -> dict[datetime, list[str]]:
            client = self._require_analytics()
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
        self._ensure_open()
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
            client = self._require_analytics()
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
