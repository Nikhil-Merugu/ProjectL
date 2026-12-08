from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from adquant.db.models import ensure_utc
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
        )
