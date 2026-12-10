from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adquant.db.models import ensure_utc
from adquant.errors import AdquantError, ErrorCode

PRIOR_CVR_MIN = 0.000001
PRIOR_CVR_MAX = 0.999999
FIXED_FALLBACK_CVR = 0.05


@dataclass(frozen=True, slots=True)
class EstimatorResult:
    prior_cvr: NDArray[np.float64]
    prior_fallback_sources: tuple[str, ...]
    alpha0: NDArray[np.float64]
    beta0: NDArray[np.float64]
    alpha: NDArray[np.float64]
    beta: NDArray[np.float64]
    posterior_mean: NDArray[np.float64]
    selected_cvr: NDArray[np.float64]


def derive_hourly_rng(
    root_seed: int,
    snapshot_id: UUID,
    decision_hour: datetime,
) -> np.random.Generator:
    """Derive a deterministic PCG64 generator from root_seed + snapshot_id + decision_hour."""
    hour_utc = ensure_utc(decision_hour)
    material = f"{root_seed}|{snapshot_id}|{hour_utc.isoformat()}".encode()
    digest = hashlib.sha256(material).digest()
    seed_int = int.from_bytes(digest, byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))


def derive_policy_hourly_rng(
    root_seed: int,
    snapshot_id: UUID,
    policy_version: str,
    decision_hour: datetime,
) -> np.random.Generator:
    """Derive an isolated PCG64 generator per (root_seed, snapshot_id, policy_version, hour)."""
    hour_utc = ensure_utc(decision_hour)
    material = f"{root_seed}|{snapshot_id}|{policy_version}|{hour_utc.isoformat()}".encode()
    digest = hashlib.sha256(material).digest()
    seed_int = int.from_bytes(digest, byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))


def _to_validated_counts(
    clicks: ArrayLike,
    orders: ArrayLike,
    label: str,
    expected_len: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    c_arr = np.array(clicks, dtype=np.float64, copy=True)
    o_arr = np.array(orders, dtype=np.float64, copy=True)
    if c_arr.ndim == 0:
        c_arr = c_arr.reshape(1)
    if o_arr.ndim == 0:
        o_arr = o_arr.reshape(1)
    if c_arr.shape != o_arr.shape or c_arr.ndim != 1:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{label} clicks and orders must be 1D arrays of identical shape",
        )
    if expected_len is not None and c_arr.shape[0] != expected_len:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{label} array length {c_arr.shape[0]} does not match expected {expected_len}",
        )
    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(o_arr))):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{label} clicks/orders contain nonfinite values (NaN or Infinity)",
        )
    if np.any(c_arr < 0.0) or np.any(o_arr < 0.0):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{label} clicks and orders must be nonnegative",
        )
    if np.any(o_arr > c_arr):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"{label} orders cannot exceed {label} clicks",
        )
    return c_arr, o_arr


def estimate_cvr(
    *,
    clicks: ArrayLike,
    orders: ArrayLike,
    cluster_clicks: ArrayLike,
    cluster_orders: ArrayLike,
    sku_clicks: ArrayLike | None = None,
    sku_orders: ArrayLike | None = None,
    dataset_clicks: ArrayLike | None = None,
    dataset_orders: ArrayLike | None = None,
    prior_strength: float = 20.0,
    pricing_mode: Literal["posterior_mean", "thompson_sampling"] = "posterior_mean",
    rng: np.random.Generator | None = None,
) -> EstimatorResult:
    """Pure vectorized Beta-Binomial hierarchical CVR estimator.

    ``cluster_*``, ``sku_*``, and ``dataset_*`` are peer (leave-one-out) counts excluding
    the entity's own ``clicks`` and ``orders`` so each term's observations are never
    double-counted across the empirical prior and the posterior update.
    """
    if not math.isfinite(prior_strength) or prior_strength <= 0.0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "prior_strength must be finite and strictly positive",
            details={"prior_strength": prior_strength},
        )

    c_ent, o_ent = _to_validated_counts(clicks, orders, "entity")
    n = c_ent.shape[0]
    c_clu, o_clu = _to_validated_counts(cluster_clicks, cluster_orders, "cluster", n)

    if sku_clicks is None or sku_orders is None:
        c_sku = np.zeros(n, dtype=np.float64)
        o_sku = np.zeros(n, dtype=np.float64)
    else:
        c_sku, o_sku = _to_validated_counts(sku_clicks, sku_orders, "sku", n)

    if dataset_clicks is None or dataset_orders is None:
        c_ds = np.zeros(n, dtype=np.float64)
        o_ds = np.zeros(n, dtype=np.float64)
    else:
        c_ds, o_ds = _to_validated_counts(dataset_clicks, dataset_orders, "dataset", n)

    if pricing_mode == "thompson_sampling" and rng is None:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Explicit PCG64 rng is required when pricing_mode='thompson_sampling'",
        )

    # Deterministic fallback hierarchy: (sku_id, cluster_id) -> SKU -> dataset -> 0.05
    raw_prior = np.full(n, FIXED_FALLBACK_CVR, dtype=np.float64)
    sources = ["fixed_fallback"] * n

    ds_mask = c_ds > 0.0
    if np.any(ds_mask):
        raw_prior[ds_mask] = o_ds[ds_mask] / c_ds[ds_mask]
        for idx in np.flatnonzero(ds_mask):
            sources[int(idx)] = "dataset"

    sku_mask = c_sku > 0.0
    if np.any(sku_mask):
        raw_prior[sku_mask] = o_sku[sku_mask] / c_sku[sku_mask]
        for idx in np.flatnonzero(sku_mask):
            sources[int(idx)] = "sku"

    clu_mask = c_clu > 0.0
    if np.any(clu_mask):
        raw_prior[clu_mask] = o_clu[clu_mask] / c_clu[clu_mask]
        for idx in np.flatnonzero(clu_mask):
            sources[int(idx)] = "cluster"

    prior_cvr = np.clip(raw_prior, PRIOR_CVR_MIN, PRIOR_CVR_MAX)

    alpha0 = prior_cvr * float(prior_strength)
    beta0 = (1.0 - prior_cvr) * float(prior_strength)
    alpha = alpha0 + o_ent
    beta = beta0 + (c_ent - o_ent)
    posterior_mean = alpha / (alpha + beta)

    if pricing_mode == "thompson_sampling":
        assert rng is not None
        selected_cvr = np.asarray(rng.beta(alpha, beta), dtype=np.float64)
    else:
        selected_cvr = posterior_mean.copy()

    return EstimatorResult(
        prior_cvr=prior_cvr,
        prior_fallback_sources=tuple(sources),
        alpha0=alpha0,
        beta0=beta0,
        alpha=alpha,
        beta=beta,
        posterior_mean=posterior_mean,
        selected_cvr=selected_cvr,
    )
