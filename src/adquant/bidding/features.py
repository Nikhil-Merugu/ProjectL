from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.models import (
    EntityUniverseArrays,
    HourlyTelemetryArrays,
    OperationalSnapshotArrays,
    SnapshotRecord,
    ensure_utc,
)
from adquant.errors import AdquantError, ErrorCode


def _readonly_copy_i64(values: NDArray[np.int64] | list[int]) -> NDArray[np.int64]:
    arr = np.array(values, dtype=np.int64, copy=True)
    arr.setflags(write=False)
    return arr


def _readonly_copy_f64(values: NDArray[np.float64] | list[float]) -> NDArray[np.float64]:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class FrozenFeatureBatch:
    """Validated, immutable feature batch sorted strictly by (campaign_id, search_term)."""

    snapshot_id: UUID
    decision_hour: datetime
    campaign_ids: tuple[UUID, ...]
    sku_ids: tuple[str, ...]
    cluster_ids: tuple[str, ...]
    search_terms: tuple[str, ...]
    clicks: NDArray[np.int64]
    orders: NDArray[np.int64]
    cluster_clicks: NDArray[np.int64]
    cluster_orders: NDArray[np.int64]
    sku_clicks: NDArray[np.int64]
    sku_orders: NDArray[np.int64]
    dataset_clicks: NDArray[np.int64]
    dataset_orders: NDArray[np.int64]
    attributed_revenue_cents: NDArray[np.float64]
    price_cents: NDArray[np.float64]
    cogs_cents: NDArray[np.float64]
    fulfillment_fee_cents: NDArray[np.float64]
    margin_fraction: NDArray[np.float64]
    inventory_units: NDArray[np.float64]
    avg_daily_sales: NDArray[np.float64]
    daily_budget_cents: NDArray[np.float64]
    spend_today_cents: NDArray[np.float64]
    campaign_statuses: tuple[str, ...]
    previous_bid_cents: NDArray[np.float64]
    reference_bid_cents: NDArray[np.float64]

    @classmethod
    def create(
        cls,
        *,
        snapshot_id: UUID,
        decision_hour: datetime,
        campaign_ids: tuple[UUID, ...] | list[UUID],
        sku_ids: tuple[str, ...] | list[str],
        cluster_ids: tuple[str, ...] | list[str],
        search_terms: tuple[str, ...] | list[str],
        clicks: NDArray[np.int64] | list[int],
        orders: NDArray[np.int64] | list[int],
        cluster_clicks: NDArray[np.int64] | list[int],
        cluster_orders: NDArray[np.int64] | list[int],
        sku_clicks: NDArray[np.int64] | list[int],
        sku_orders: NDArray[np.int64] | list[int],
        dataset_clicks: NDArray[np.int64] | list[int],
        dataset_orders: NDArray[np.int64] | list[int],
        attributed_revenue_cents: NDArray[np.float64] | list[float],
        price_cents: NDArray[np.float64] | list[float],
        cogs_cents: NDArray[np.float64] | list[float],
        fulfillment_fee_cents: NDArray[np.float64] | list[float],
        margin_fraction: NDArray[np.float64] | list[float],
        inventory_units: NDArray[np.float64] | list[float],
        avg_daily_sales: NDArray[np.float64] | list[float],
        daily_budget_cents: NDArray[np.float64] | list[float],
        spend_today_cents: NDArray[np.float64] | list[float],
        campaign_statuses: tuple[str, ...] | list[str],
        previous_bid_cents: NDArray[np.float64] | list[float],
        reference_bid_cents: NDArray[np.float64] | list[float] | None = None,
    ) -> FrozenFeatureBatch:
        utc_hour = ensure_utc(decision_hour)
        if utc_hour.minute != 0 or utc_hour.second != 0 or utc_hour.microsecond != 0:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "decision_hour must be aligned to an exact UTC hour",
                details={"decision_hour": utc_hour.isoformat()},
            )

        cids = tuple(campaign_ids)
        skus = tuple(sku_ids)
        clusters = tuple(cluster_ids)
        terms = tuple(search_terms)
        statuses = tuple(campaign_statuses)
        n = len(cids)

        if any(len(seq) != n for seq in (skus, clusters, terms, statuses)):
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Entity metadata sequences must have equal length",
            )

        keys = list(zip(cids, terms, strict=True))
        for idx in range(1, len(keys)):
            if keys[idx - 1] >= keys[idx]:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    "FrozenFeatureBatch must be strictly sorted by unique "
                    "(campaign_id, search_term)",
                )

        clicks_arr = _readonly_copy_i64(clicks)
        orders_arr = _readonly_copy_i64(orders)
        c_clicks_arr = _readonly_copy_i64(cluster_clicks)
        c_orders_arr = _readonly_copy_i64(cluster_orders)
        s_clicks_arr = _readonly_copy_i64(sku_clicks)
        s_orders_arr = _readonly_copy_i64(sku_orders)
        d_clicks_arr = _readonly_copy_i64(dataset_clicks)
        d_orders_arr = _readonly_copy_i64(dataset_orders)

        rev_arr = _readonly_copy_f64(attributed_revenue_cents)
        price_arr = _readonly_copy_f64(price_cents)
        cogs_arr = _readonly_copy_f64(cogs_cents)
        fee_arr = _readonly_copy_f64(fulfillment_fee_cents)
        margin_arr = _readonly_copy_f64(margin_fraction)
        inv_arr = _readonly_copy_f64(inventory_units)
        sales_arr = _readonly_copy_f64(avg_daily_sales)
        budget_arr = _readonly_copy_f64(daily_budget_cents)
        spend_arr = _readonly_copy_f64(spend_today_cents)
        prev_arr = _readonly_copy_f64(previous_bid_cents)
        ref_arr = (
            prev_arr
            if reference_bid_cents is None
            else _readonly_copy_f64(reference_bid_cents)
        )

        all_arrays = (
            clicks_arr,
            orders_arr,
            c_clicks_arr,
            c_orders_arr,
            s_clicks_arr,
            s_orders_arr,
            d_clicks_arr,
            d_orders_arr,
            rev_arr,
            price_arr,
            cogs_arr,
            fee_arr,
            margin_arr,
            inv_arr,
            sales_arr,
            budget_arr,
            spend_arr,
            prev_arr,
            ref_arr,
        )
        if any(arr.shape != (n,) for arr in all_arrays):
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"All feature arrays must have shape ({n},)",
            )

        for label, c_arr, o_arr in (
            ("entity", clicks_arr, orders_arr),
            ("cluster", c_clicks_arr, c_orders_arr),
            ("sku", s_clicks_arr, s_orders_arr),
            ("dataset", d_clicks_arr, d_orders_arr),
        ):
            if np.any(c_arr < 0) or np.any(o_arr < 0):
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"Negative {label} click/order counts are invalid",
                )
            if np.any(o_arr > c_arr):
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"{label} orders cannot exceed {label} clicks",
                )

        return cls(
            snapshot_id=snapshot_id,
            decision_hour=utc_hour,
            campaign_ids=cids,
            sku_ids=skus,
            cluster_ids=clusters,
            search_terms=terms,
            clicks=clicks_arr,
            orders=orders_arr,
            cluster_clicks=c_clicks_arr,
            cluster_orders=c_orders_arr,
            sku_clicks=s_clicks_arr,
            sku_orders=s_orders_arr,
            dataset_clicks=d_clicks_arr,
            dataset_orders=d_orders_arr,
            attributed_revenue_cents=rev_arr,
            price_cents=price_arr,
            cogs_cents=cogs_arr,
            fulfillment_fee_cents=fee_arr,
            margin_fraction=margin_arr,
            inventory_units=inv_arr,
            avg_daily_sales=sales_arr,
            daily_budget_cents=budget_arr,
            spend_today_cents=spend_arr,
            campaign_statuses=statuses,
            previous_bid_cents=prev_arr,
            reference_bid_cents=ref_arr,
        )


def validate_snapshot_coverage_for_hour(
    snapshot: SnapshotRecord, decision_hour: datetime
) -> datetime:
    """Validate snapshot is sealed and covers [H - 30d, H] for the target UTC hour."""
    if snapshot.status != "sealed":
        raise AdquantError(
            ErrorCode.SNAPSHOT_INCOMPLETE,
            f"Snapshot '{snapshot.snapshot_id}' is not sealed (status={snapshot.status})",
            details={"snapshot_id": str(snapshot.snapshot_id), "status": snapshot.status},
        )
    hour_utc = ensure_utc(decision_hour)
    if hour_utc.minute != 0 or hour_utc.second != 0 or hour_utc.microsecond != 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "decision_hour must be aligned to an exact UTC hour",
            details={"decision_hour": hour_utc.isoformat()},
        )
    window_start = hour_utc - timedelta(days=30)
    if window_start < snapshot.warmup_start_ts or hour_utc >= snapshot.eval_end_ts:
        raise AdquantError(
            ErrorCode.SNAPSHOT_INCOMPLETE,
            "Snapshot does not cover the required [H - 30d, H] window",
            details={
                "snapshot_id": str(snapshot.snapshot_id),
                "decision_hour": hour_utc.isoformat(),
                "warmup_start_ts": snapshot.warmup_start_ts.isoformat(),
                "eval_end_ts": snapshot.eval_end_ts.isoformat(),
            },
        )
    return hour_utc


def build_feature_batch_from_arrays(
    *,
    snapshot: SnapshotRecord,
    decision_hour: datetime,
    universe: EntityUniverseArrays,
    telemetry: HourlyTelemetryArrays,
    operational: OperationalSnapshotArrays,
    previous_bids_override: Mapping[tuple[UUID, str], float] | None = None,
    campaign_ids_filter: set[UUID] | None = None,
) -> FrozenFeatureBatch:
    """Assemble a canonical FrozenFeatureBatch enforcing strict < H cutoffs."""
    hour_utc = validate_snapshot_coverage_for_hour(snapshot, decision_hour)
    window_start = hour_utc - timedelta(days=30)
    midnight_utc = hour_utc.replace(hour=0, minute=0, second=0, microsecond=0)

    n_universe = len(universe.campaign_ids)
    if n_universe == 0:
        raise AdquantError(
            ErrorCode.SNAPSHOT_INCOMPLETE,
            f"Snapshot '{snapshot.snapshot_id}' has an empty entity_universe",
            details={"snapshot_id": str(snapshot.snapshot_id)},
        )

    universe_campaigns = set(universe.campaign_ids)
    if campaign_ids_filter is not None:
        missing = [str(cid) for cid in sorted(campaign_ids_filter) if cid not in universe_campaigns]
        if missing:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                "Requested campaign_ids do not exist in the snapshot universe",
                details={"missing_campaign_ids": missing},
            )

    # Aggregate trailing [H - 30d, H) telemetry and intraday [00:00 UTC, H) spend.
    # Strictly ignore any rows outside [window_start, hour_utc) to guarantee zero future leakage.
    ent_clicks: dict[tuple[UUID, str], int] = {}
    ent_orders: dict[tuple[UUID, str], int] = {}
    ent_rev: dict[tuple[UUID, str], int] = {}
    cluster_clicks: dict[tuple[str, str], int] = {}
    cluster_orders: dict[tuple[str, str], int] = {}
    sku_clicks: dict[str, int] = {}
    sku_orders: dict[str, int] = {}
    dataset_clicks = 0
    dataset_orders = 0
    spend_today_by_camp: dict[UUID, int] = {}

    for idx, row_hour_raw in enumerate(telemetry.hour_ts):
        row_hour = ensure_utc(row_hour_raw)
        if not (window_start <= row_hour < hour_utc):
            continue
        cid = telemetry.campaign_ids[idx]
        term = telemetry.search_terms[idx]
        sku_id = telemetry.sku_ids[idx]
        cluster_id = telemetry.cluster_ids[idx]
        clk = int(telemetry.clicks[idx])
        ord_cnt = int(telemetry.orders[idx])
        rev = int(telemetry.revenue_cents[idx])
        spend = int(telemetry.spend_cents[idx])

        ent_key = (cid, term)
        ent_clicks[ent_key] = ent_clicks.get(ent_key, 0) + clk
        ent_orders[ent_key] = ent_orders.get(ent_key, 0) + ord_cnt
        ent_rev[ent_key] = ent_rev.get(ent_key, 0) + rev

        clu_key = (sku_id, cluster_id)
        cluster_clicks[clu_key] = cluster_clicks.get(clu_key, 0) + clk
        cluster_orders[clu_key] = cluster_orders.get(clu_key, 0) + ord_cnt

        sku_clicks[sku_id] = sku_clicks.get(sku_id, 0) + clk
        sku_orders[sku_id] = sku_orders.get(sku_id, 0) + ord_cnt

        dataset_clicks += clk
        dataset_orders += ord_cnt

        if midnight_utc <= row_hour < hour_utc:
            spend_today_by_camp[cid] = spend_today_by_camp.get(cid, 0) + spend

    # Index operational snapshots valid at hour H
    op_by_key: dict[tuple[str, UUID], int] = {}
    for idx, eff_raw in enumerate(operational.effective_hour_ts):
        if ensure_utc(eff_raw) == hour_utc:
            op_by_key[(operational.sku_ids[idx], operational.campaign_ids[idx])] = idx

    # Select and sort evaluated entities strictly by (campaign_id, search_term)
    selected_indices = [
        idx
        for idx in range(n_universe)
        if campaign_ids_filter is None or universe.campaign_ids[idx] in campaign_ids_filter
    ]
    selected_indices.sort(
        key=lambda idx: (universe.campaign_ids[idx], universe.search_terms[idx])
    )

    cids: list[UUID] = []
    skus: list[str] = []
    clusters: list[str] = []
    terms: list[str] = []
    clicks_list: list[int] = []
    orders_list: list[int] = []
    clu_clicks_list: list[int] = []
    clu_orders_list: list[int] = []
    sku_clicks_list: list[int] = []
    sku_orders_list: list[int] = []
    ds_clicks_list: list[int] = []
    ds_orders_list: list[int] = []
    rev_list: list[float] = []
    price_list: list[float] = []
    cogs_list: list[float] = []
    fee_list: list[float] = []
    margin_list: list[float] = []
    inv_list: list[float] = []
    sales_list: list[float] = []
    budget_list: list[float] = []
    spend_list: list[float] = []
    statuses_list: list[str] = []
    prev_bids_list: list[float] = []

    for u_idx in selected_indices:
        cid = universe.campaign_ids[u_idx]
        term = universe.search_terms[u_idx]
        sku_id = universe.sku_ids[u_idx]
        cluster_id = universe.cluster_ids[u_idx]

        op_idx = op_by_key.get((sku_id, cid))
        if op_idx is None:
            raise AdquantError(
                ErrorCode.SNAPSHOT_INCOMPLETE,
                f"Missing operational snapshot for (sku_id={sku_id}, campaign_id={cid}) "
                f"at {hour_utc.isoformat()}",
                details={
                    "snapshot_id": str(snapshot.snapshot_id),
                    "sku_id": sku_id,
                    "campaign_id": str(cid),
                    "decision_hour": hour_utc.isoformat(),
                },
            )

        ent_key = (cid, term)
        clu_key = (sku_id, cluster_id)
        prev_bid = (
            previous_bids_override[ent_key]
            if previous_bids_override is not None and ent_key in previous_bids_override
            else float(universe.initial_bid_cents[u_idx])
        )

        cids.append(cid)
        skus.append(sku_id)
        clusters.append(cluster_id)
        terms.append(term)

        ent_c = ent_clicks.get(ent_key, 0)
        ent_o = ent_orders.get(ent_key, 0)
        # Leave-one-out peer counts: subtract the entity's own clicks/orders before
        # building the empirical prior so each term's data is never double-counted.
        loo_clu_c = max(0, cluster_clicks.get(clu_key, 0) - ent_c)
        loo_clu_o = min(loo_clu_c, max(0, cluster_orders.get(clu_key, 0) - ent_o))
        loo_sku_c = max(0, sku_clicks.get(sku_id, 0) - ent_c)
        loo_sku_o = min(loo_sku_c, max(0, sku_orders.get(sku_id, 0) - ent_o))
        loo_ds_c = max(0, dataset_clicks - ent_c)
        loo_ds_o = min(loo_ds_c, max(0, dataset_orders - ent_o))

        clicks_list.append(ent_c)
        orders_list.append(ent_o)
        clu_clicks_list.append(loo_clu_c)
        clu_orders_list.append(loo_clu_o)
        sku_clicks_list.append(loo_sku_c)
        sku_orders_list.append(loo_sku_o)
        ds_clicks_list.append(loo_ds_c)
        ds_orders_list.append(loo_ds_o)

        rev_list.append(float(ent_rev.get(ent_key, 0)))
        price_list.append(float(operational.price_cents[op_idx]))
        cogs_list.append(float(operational.cogs_cents[op_idx]))
        fee_list.append(float(operational.fulfillment_fee_cents[op_idx]))
        margin_list.append(float(operational.margin_fraction[op_idx]))
        inv_list.append(float(operational.inventory_units[op_idx]))
        sales_list.append(float(operational.avg_daily_sales[op_idx]))
        budget_list.append(float(operational.daily_budget_cents[op_idx]))
        spend_list.append(float(spend_today_by_camp.get(cid, 0)))
        statuses_list.append(operational.campaign_statuses[op_idx])
        prev_bids_list.append(prev_bid)

    return FrozenFeatureBatch.create(
        snapshot_id=snapshot.snapshot_id,
        decision_hour=hour_utc,
        campaign_ids=cids,
        sku_ids=skus,
        cluster_ids=clusters,
        search_terms=terms,
        clicks=clicks_list,
        orders=orders_list,
        cluster_clicks=clu_clicks_list,
        cluster_orders=clu_orders_list,
        sku_clicks=sku_clicks_list,
        sku_orders=sku_orders_list,
        dataset_clicks=ds_clicks_list,
        dataset_orders=ds_orders_list,
        attributed_revenue_cents=rev_list,
        price_cents=price_list,
        cogs_cents=cogs_list,
        fulfillment_fee_cents=fee_list,
        margin_fraction=margin_list,
        inventory_units=inv_list,
        avg_daily_sales=sales_list,
        daily_budget_cents=budget_list,
        spend_today_cents=spend_list,
        campaign_statuses=statuses_list,
        previous_bid_cents=prev_bids_list,
    )


async def load_frozen_features_for_hour(
    *,
    ch_repo: ClickHouseRepository,
    snapshot: SnapshotRecord,
    decision_hour: datetime,
    previous_bids_override: Mapping[tuple[UUID, str], float] | None = None,
    campaign_ids_filter: set[UUID] | None = None,
) -> FrozenFeatureBatch:
    """Single-pass bounded feature retrieval from ClickHouse for decision hour H."""
    hour_utc = validate_snapshot_coverage_for_hour(snapshot, decision_hour)
    window_start = hour_utc - timedelta(days=30)

    universe = await ch_repo.read_entity_universe_arrays(snapshot.snapshot_id)
    window_reader = getattr(ch_repo, "read_window_telemetry_arrays", None)
    if callable(window_reader):
        telemetry = await window_reader(snapshot.snapshot_id, window_start, hour_utc)
    else:
        telemetry = await ch_repo.read_hourly_telemetry_arrays(
            snapshot.snapshot_id, window_start, hour_utc
        )
    operational = await ch_repo.read_operational_snapshots_at_hour(
        snapshot.snapshot_id, hour_utc
    )
    return build_feature_batch_from_arrays(
        snapshot=snapshot,
        decision_hour=hour_utc,
        universe=universe,
        telemetry=telemetry,
        operational=operational,
        previous_bids_override=previous_bids_override,
        campaign_ids_filter=campaign_ids_filter,
    )


def validate_snapshot_coverage_for_interval(
    snapshot: SnapshotRecord,
    start_ts: datetime,
    end_ts: datetime,
) -> tuple[datetime, datetime]:
    """Validate snapshot is sealed and covers [start_ts - 30d, end_ts) up to 90 days."""
    if snapshot.status != "sealed":
        raise AdquantError(
            ErrorCode.SNAPSHOT_INCOMPLETE,
            f"Snapshot '{snapshot.snapshot_id}' is not sealed (status={snapshot.status})",
            details={"snapshot_id": str(snapshot.snapshot_id), "status": snapshot.status},
        )
    s_utc = ensure_utc(start_ts)
    e_utc = ensure_utc(end_ts)
    for label, dt in (("start_ts", s_utc), ("end_ts", e_utc)):
        if dt.minute != 0 or dt.second != 0 or dt.microsecond != 0:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"{label} must be aligned to an exact UTC hour",
                details={label: dt.isoformat()},
            )
    if s_utc >= e_utc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "start_ts must be strictly before end_ts",
            details={"start_ts": s_utc.isoformat(), "end_ts": e_utc.isoformat()},
        )
    if (e_utc - s_utc) > timedelta(days=90):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Replay interval cannot exceed 90 days",
            details={"start_ts": s_utc.isoformat(), "end_ts": e_utc.isoformat()},
        )
    warmup_req = s_utc - timedelta(days=30)
    if warmup_req < snapshot.warmup_start_ts or e_utc > snapshot.eval_end_ts:
        raise AdquantError(
            ErrorCode.SNAPSHOT_INCOMPLETE,
            "Snapshot does not cover the required [start_ts - 30d, end_ts) interval",
            details={
                "snapshot_id": str(snapshot.snapshot_id),
                "required_warmup_start": warmup_req.isoformat(),
                "required_end": e_utc.isoformat(),
                "snapshot_warmup_start": snapshot.warmup_start_ts.isoformat(),
                "snapshot_eval_end": snapshot.eval_end_ts.isoformat(),
            },
        )
    return s_utc, e_utc


@dataclass(frozen=True, slots=True)
class _HourTelemetryBucket:
    ent_indices: NDArray[np.int64]
    clu_indices: NDArray[np.int64]
    sku_indices: NDArray[np.int64]
    camp_indices: NDArray[np.int64]
    clicks: NDArray[np.int64]
    orders: NDArray[np.int64]
    revenue_cents: NDArray[np.int64]
    spend_cents: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ReplayHourState:
    decision_hour: datetime
    clicks: NDArray[np.int64]
    orders: NDArray[np.int64]
    cluster_clicks: NDArray[np.int64]
    cluster_orders: NDArray[np.int64]
    sku_clicks: NDArray[np.int64]
    sku_orders: NDArray[np.int64]
    dataset_clicks: NDArray[np.int64]
    dataset_orders: NDArray[np.int64]
    attributed_revenue_cents: NDArray[np.float64]
    price_cents: NDArray[np.float64]
    cogs_cents: NDArray[np.float64]
    fulfillment_fee_cents: NDArray[np.float64]
    margin_fraction: NDArray[np.float64]
    inventory_units: NDArray[np.float64]
    avg_daily_sales: NDArray[np.float64]
    daily_budget_cents: NDArray[np.float64]
    spend_today_cents: NDArray[np.float64]
    campaign_statuses: tuple[str, ...]


class ReplayFeatureStepper:
    """Sliding 30-day window feature stepper over pre-loaded replay arrays (zero DB queries)."""

    def __init__(
        self,
        *,
        snapshot: SnapshotRecord,
        start_ts: datetime,
        end_ts: datetime,
        universe: EntityUniverseArrays,
        telemetry: HourlyTelemetryArrays,
        operational: OperationalSnapshotArrays,
    ) -> None:
        s_utc, e_utc = validate_snapshot_coverage_for_interval(snapshot, start_ts, end_ts)
        self.snapshot = snapshot
        self.start_ts = s_utc
        self.end_ts = e_utc
        self.warmup_start_ts = s_utc - timedelta(days=30)
        self.total_eval_hours = int((e_utc - s_utc).total_seconds() // 3600)
        self.warmup_hours = 30 * 24

        n_universe = len(universe.campaign_ids)
        if n_universe == 0:
            raise AdquantError(
                ErrorCode.SNAPSHOT_INCOMPLETE,
                f"Snapshot '{snapshot.snapshot_id}' has an empty entity_universe",
                details={"snapshot_id": str(snapshot.snapshot_id)},
            )

        sorted_indices = sorted(
            range(n_universe),
            key=lambda idx: (universe.campaign_ids[idx], universe.search_terms[idx]),
        )
        self.entity_count = n_universe
        self.campaign_ids = tuple(universe.campaign_ids[i] for i in sorted_indices)
        self.sku_ids = tuple(universe.sku_ids[i] for i in sorted_indices)
        self.cluster_ids = tuple(universe.cluster_ids[i] for i in sorted_indices)
        self.search_terms = tuple(universe.search_terms[i] for i in sorted_indices)
        self.initial_bid_cents = np.array(
            [float(universe.initial_bid_cents[i]) for i in sorted_indices],
            dtype=np.float64,
        )
        self.initial_bid_cents.setflags(write=False)

        ent_to_idx: dict[tuple[UUID, str], int] = {
            (self.campaign_ids[i], self.search_terms[i]): i for i in range(n_universe)
        }
        unique_clusters = sorted(set(zip(self.sku_ids, self.cluster_ids, strict=True)))
        clu_to_idx = {key: i for i, key in enumerate(unique_clusters)}
        unique_skus = sorted(set(self.sku_ids))
        sku_to_idx = {s: i for i, s in enumerate(unique_skus)}
        unique_camps = sorted(set(self.campaign_ids))
        camp_to_idx = {c: i for i, c in enumerate(unique_camps)}

        self._ent_clu_idx = np.array(
            [clu_to_idx[(self.sku_ids[i], self.cluster_ids[i])] for i in range(n_universe)],
            dtype=np.int64,
        )
        self._ent_sku_idx = np.array(
            [sku_to_idx[self.sku_ids[i]] for i in range(n_universe)], dtype=np.int64
        )
        self._ent_camp_idx = np.array(
            [camp_to_idx[self.campaign_ids[i]] for i in range(n_universe)], dtype=np.int64
        )

        self._n_clusters = len(unique_clusters)
        self._n_skus = len(unique_skus)
        self._n_camps = len(unique_camps)

        # Bucket telemetry rows by hour offset from warmup_start_ts
        raw_buckets: dict[int, list[tuple[int, int, int, int, int, int, int, float]]] = {}
        total_span_hours = self.warmup_hours + self.total_eval_hours
        for idx, hr_raw in enumerate(telemetry.hour_ts):
            hr = ensure_utc(hr_raw)
            h_rel = int((hr - self.warmup_start_ts).total_seconds() // 3600)
            if not (0 <= h_rel < total_span_hours):
                continue
            cid = telemetry.campaign_ids[idx]
            term = telemetry.search_terms[idx]
            sku_id = telemetry.sku_ids[idx]
            clu_id = telemetry.cluster_ids[idx]
            e_i = ent_to_idx.get((cid, term), -1)
            cl_i = clu_to_idx.get((sku_id, clu_id), -1)
            sk_i = sku_to_idx.get(sku_id, -1)
            cp_i = camp_to_idx.get(cid, -1)
            raw_buckets.setdefault(h_rel, []).append(
                (
                    e_i,
                    cl_i,
                    sk_i,
                    cp_i,
                    int(telemetry.clicks[idx]),
                    int(telemetry.orders[idx]),
                    int(telemetry.revenue_cents[idx]),
                    float(telemetry.spend_cents[idx]),
                )
            )

        self._buckets: dict[int, _HourTelemetryBucket] = {}
        for h_rel, rows in raw_buckets.items():
            self._buckets[h_rel] = _HourTelemetryBucket(
                ent_indices=np.array([r[0] for r in rows], dtype=np.int64),
                clu_indices=np.array([r[1] for r in rows], dtype=np.int64),
                sku_indices=np.array([r[2] for r in rows], dtype=np.int64),
                camp_indices=np.array([r[3] for r in rows], dtype=np.int64),
                clicks=np.array([r[4] for r in rows], dtype=np.int64),
                orders=np.array([r[5] for r in rows], dtype=np.int64),
                revenue_cents=np.array([r[6] for r in rows], dtype=np.int64),
                spend_cents=np.array([r[7] for r in rows], dtype=np.float64),
            )

        # Index operational snapshots by (effective_hour_ts, sku_id, campaign_id)
        self._op_index: dict[tuple[datetime, str, UUID], int] = {}
        for idx, eff_raw in enumerate(operational.effective_hour_ts):
            self._op_index[
                (ensure_utc(eff_raw), operational.sku_ids[idx], operational.campaign_ids[idx])
            ] = idx
        self._operational = operational

        # Running 30-day accumulators initialized over [warmup_start_ts, start_ts)
        self._ent_clicks = np.zeros(n_universe, dtype=np.int64)
        self._ent_orders = np.zeros(n_universe, dtype=np.int64)
        self._ent_rev = np.zeros(n_universe, dtype=np.int64)
        self._clu_clicks = np.zeros(self._n_clusters, dtype=np.int64)
        self._clu_orders = np.zeros(self._n_clusters, dtype=np.int64)
        self._sku_clicks = np.zeros(self._n_skus, dtype=np.int64)
        self._sku_orders = np.zeros(self._n_skus, dtype=np.int64)
        self._dataset_clicks = 0
        self._dataset_orders = 0
        self._spend_today = np.zeros(self._n_camps, dtype=np.float64)

        start_midnight = s_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        midnight_rel = int((start_midnight - self.warmup_start_ts).total_seconds() // 3600)

        for h_rel in range(self.warmup_hours):
            self._apply_bucket(h_rel, sign=1)
            if h_rel >= midnight_rel:
                self._add_spend_today(h_rel)

        self._next_step = 0

    def _apply_bucket(self, h_rel: int, sign: int) -> None:
        bucket = self._buckets.get(h_rel)
        if bucket is None:
            return
        clicks = bucket.clicks * sign
        orders = bucket.orders * sign
        rev = bucket.revenue_cents * sign

        ent_valid = bucket.ent_indices >= 0
        if np.any(ent_valid):
            np.add.at(self._ent_clicks, bucket.ent_indices[ent_valid], clicks[ent_valid])
            np.add.at(self._ent_orders, bucket.ent_indices[ent_valid], orders[ent_valid])
            np.add.at(self._ent_rev, bucket.ent_indices[ent_valid], rev[ent_valid])

        clu_valid = bucket.clu_indices >= 0
        if np.any(clu_valid):
            np.add.at(self._clu_clicks, bucket.clu_indices[clu_valid], clicks[clu_valid])
            np.add.at(self._clu_orders, bucket.clu_indices[clu_valid], orders[clu_valid])

        sku_valid = bucket.sku_indices >= 0
        if np.any(sku_valid):
            np.add.at(self._sku_clicks, bucket.sku_indices[sku_valid], clicks[sku_valid])
            np.add.at(self._sku_orders, bucket.sku_indices[sku_valid], orders[sku_valid])

        self._dataset_clicks += int(np.sum(clicks))
        self._dataset_orders += int(np.sum(orders))

    def _add_spend_today(self, h_rel: int) -> None:
        bucket = self._buckets.get(h_rel)
        if bucket is None:
            return
        camp_valid = bucket.camp_indices >= 0
        if np.any(camp_valid):
            np.add.at(
                self._spend_today,
                bucket.camp_indices[camp_valid],
                bucket.spend_cents[camp_valid],
            )

    def step_hour(self, step_idx: int) -> ReplayHourState:
        if step_idx != self._next_step:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                (
                    "ReplayFeatureStepper must advance sequentially "
                    f"(expected {self._next_step}, got {step_idx})"
                ),
            )
        hour_ts = self.start_ts + timedelta(hours=step_idx)
        h_abs = self.warmup_hours + step_idx
        if step_idx > 0:
            self._apply_bucket(h_abs - 1, sign=1)
            self._apply_bucket(h_abs - 1 - self.warmup_hours, sign=-1)
            if hour_ts.hour == 0:
                self._spend_today.fill(0.0)
            else:
                self._add_spend_today(h_abs - 1)
        self._next_step += 1

        n = self.entity_count
        price = np.empty(n, dtype=np.float64)
        cogs = np.empty(n, dtype=np.float64)
        fee = np.empty(n, dtype=np.float64)
        margin = np.empty(n, dtype=np.float64)
        inv = np.empty(n, dtype=np.float64)
        sales = np.empty(n, dtype=np.float64)
        budget = np.empty(n, dtype=np.float64)
        statuses: list[str] = []

        op = self._operational
        for i in range(n):
            sku_id = self.sku_ids[i]
            cid = self.campaign_ids[i]
            op_idx = self._op_index.get((hour_ts, sku_id, cid))
            if op_idx is None:
                raise AdquantError(
                    ErrorCode.SNAPSHOT_INCOMPLETE,
                    f"Missing operational snapshot for (sku_id={sku_id}, campaign_id={cid}) "
                    f"at {hour_ts.isoformat()}",
                    details={
                        "snapshot_id": str(self.snapshot.snapshot_id),
                        "sku_id": sku_id,
                        "campaign_id": str(cid),
                        "decision_hour": hour_ts.isoformat(),
                    },
                )
            price[i] = float(op.price_cents[op_idx])
            cogs[i] = float(op.cogs_cents[op_idx])
            fee[i] = float(op.fulfillment_fee_cents[op_idx])
            margin[i] = float(op.margin_fraction[op_idx])
            inv[i] = float(op.inventory_units[op_idx])
            sales[i] = float(op.avg_daily_sales[op_idx])
            budget[i] = float(op.daily_budget_cents[op_idx])
            statuses.append(op.campaign_statuses[op_idx])

        ent_c = self._ent_clicks.copy()
        ent_o = self._ent_orders.copy()
        # Leave-one-out peer counts so the term's own observations are not double-counted.
        loo_clu_c = np.maximum(self._clu_clicks[self._ent_clu_idx] - ent_c, 0)
        loo_clu_o = np.minimum(
            loo_clu_c, np.maximum(self._clu_orders[self._ent_clu_idx] - ent_o, 0)
        )
        loo_sku_c = np.maximum(self._sku_clicks[self._ent_sku_idx] - ent_c, 0)
        loo_sku_o = np.minimum(
            loo_sku_c, np.maximum(self._sku_orders[self._ent_sku_idx] - ent_o, 0)
        )
        loo_ds_c = np.maximum(np.full(n, self._dataset_clicks, dtype=np.int64) - ent_c, 0)
        loo_ds_o = np.minimum(
            loo_ds_c, np.maximum(np.full(n, self._dataset_orders, dtype=np.int64) - ent_o, 0)
        )

        return ReplayHourState(
            decision_hour=hour_ts,
            clicks=ent_c,
            orders=ent_o,
            cluster_clicks=loo_clu_c,
            cluster_orders=loo_clu_o,
            sku_clicks=loo_sku_c,
            sku_orders=loo_sku_o,
            dataset_clicks=loo_ds_c,
            dataset_orders=loo_ds_o,
            attributed_revenue_cents=self._ent_rev.astype(np.float64),
            price_cents=price,
            cogs_cents=cogs,
            fulfillment_fee_cents=fee,
            margin_fraction=margin,
            inventory_units=inv,
            avg_daily_sales=sales,
            daily_budget_cents=budget,
            spend_today_cents=self._spend_today[self._ent_camp_idx],
            campaign_statuses=tuple(statuses),
        )

    def step_spend_cents(self, step_idx: int) -> NDArray[np.int64]:
        """Return observed spend in cents per entity during the given evaluation hour index."""
        out = np.zeros(self.entity_count, dtype=np.int64)
        h_rel = self.warmup_hours + step_idx
        bucket = self._buckets.get(h_rel)
        if bucket is not None and bucket.ent_indices.size > 0:
            np.add.at(out, bucket.ent_indices, bucket.spend_cents.astype(np.int64))
        return out

    def make_batch(
        self,
        state: ReplayHourState,
        previous_bid_cents: NDArray[np.float64],
        reference_bid_cents: NDArray[np.float64] | None = None,
    ) -> FrozenFeatureBatch:
        return FrozenFeatureBatch.create(
            snapshot_id=self.snapshot.snapshot_id,
            decision_hour=state.decision_hour,
            campaign_ids=self.campaign_ids,
            sku_ids=self.sku_ids,
            cluster_ids=self.cluster_ids,
            search_terms=self.search_terms,
            clicks=state.clicks,
            orders=state.orders,
            cluster_clicks=state.cluster_clicks,
            cluster_orders=state.cluster_orders,
            sku_clicks=state.sku_clicks,
            sku_orders=state.sku_orders,
            dataset_clicks=state.dataset_clicks,
            dataset_orders=state.dataset_orders,
            attributed_revenue_cents=state.attributed_revenue_cents,
            price_cents=state.price_cents,
            cogs_cents=state.cogs_cents,
            fulfillment_fee_cents=state.fulfillment_fee_cents,
            margin_fraction=state.margin_fraction,
            inventory_units=state.inventory_units,
            avg_daily_sales=state.avg_daily_sales,
            daily_budget_cents=state.daily_budget_cents,
            spend_today_cents=state.spend_today_cents,
            campaign_statuses=state.campaign_statuses,
            previous_bid_cents=previous_bid_cents,
            reference_bid_cents=reference_bid_cents,
        )


async def load_replay_stepper(
    *,
    ch_repo: ClickHouseRepository,
    snapshot: SnapshotRecord,
    start_ts: datetime,
    end_ts: datetime,
) -> ReplayFeatureStepper:
    """Single-pass bounded ClickHouse load for an entire replay interval + 30d warm-up."""
    s_utc, e_utc = validate_snapshot_coverage_for_interval(snapshot, start_ts, end_ts)
    warmup_start = s_utc - timedelta(days=30)

    universe = await ch_repo.read_entity_universe_arrays(snapshot.snapshot_id)
    telemetry = await ch_repo.read_hourly_telemetry_arrays(
        snapshot.snapshot_id, warmup_start, e_utc
    )
    operational = await ch_repo.read_operational_snapshots_arrays(
        snapshot.snapshot_id, s_utc, e_utc
    )
    return ReplayFeatureStepper(
        snapshot=snapshot,
        start_ts=s_utc,
        end_ts=e_utc,
        universe=universe,
        telemetry=telemetry,
        operational=operational,
    )
