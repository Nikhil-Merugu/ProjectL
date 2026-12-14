"""Out-of-sample prior-strength M sensitivity sweep (bias-variance ablation).

Usage:
    uv run python scripts/ablate_prior_strength.py
    uv run python scripts/ablate_prior_strength.py --profile demo --seed 42
"""

from __future__ import annotations

import argparse

import numpy as np

from adquant.bidding.calibration import (
    DEFAULT_PRIOR_STRENGTH_SWEEP,
    evaluate_prior_strength_sensitivity_from_arrays,
)
from adquant.db.models import EntityUniverseArrays, HourlyTelemetryArrays, SnapshotRecord
from adquant.simulator.generator import generate_in_memory_snapshot
from adquant.simulator.profiles import ProfileName, get_profile


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sweep Beta-Binomial prior strength M on chronological holdout."
    )
    parser.add_argument(
        "--profile",
        choices=["tiny", "demo"],
        default="demo",
        help="Deterministic synthetic snapshot profile (default: demo).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--split-ratio", type=float, default=0.7)
    parser.add_argument("--thin-threshold", type=int, default=10)
    args = parser.parse_args()

    profile: ProfileName = args.profile
    prof_spec = get_profile(profile)
    artifacts = generate_in_memory_snapshot(profile, root_seed=args.seed)
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile=profile,
        root_seed=args.seed,
        warmup_start_ts=prof_spec.warmup_start_ts,
        eval_start_ts=prof_spec.eval_start_ts,
        eval_end_ts=prof_spec.eval_end_ts,
        attribution_cutoff_ts=prof_spec.eval_end_ts,
        entity_count=len(artifacts.plan.entity_rows),
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )

    eu = EntityUniverseArrays(
        campaign_ids=[r.campaign_id for r in artifacts.plan.entity_rows],
        search_terms=[r.search_term for r in artifacts.plan.entity_rows],
        sku_ids=[r.sku_id for r in artifacts.plan.entity_rows],
        cluster_ids=[r.cluster_id for r in artifacts.plan.entity_rows],
        is_thin_data=np.array(
            [1 if r.is_thin_data else 0 for r in artifacts.plan.entity_rows], dtype=np.uint8
        ),
        initial_bid_cents=np.array(
            [r.initial_bid_cents for r in artifacts.plan.entity_rows], dtype=np.float64
        ),
    )
    tel = HourlyTelemetryArrays(
        hour_ts=[r.hour_ts for r in artifacts.telemetry_rows],
        campaign_ids=[r.campaign_id for r in artifacts.telemetry_rows],
        search_terms=[r.search_term for r in artifacts.telemetry_rows],
        sku_ids=[r.sku_id for r in artifacts.telemetry_rows],
        cluster_ids=[r.cluster_id for r in artifacts.telemetry_rows],
        impressions=np.array([r.impressions for r in artifacts.telemetry_rows], dtype=np.uint32),
        clicks=np.array([r.clicks for r in artifacts.telemetry_rows], dtype=np.uint32),
        orders=np.array([r.orders for r in artifacts.telemetry_rows], dtype=np.uint32),
        spend_cents=np.array([r.spend_cents for r in artifacts.telemetry_rows], dtype=np.uint64),
        revenue_cents=np.array(
            [r.revenue_cents for r in artifacts.telemetry_rows], dtype=np.uint64
        ),
    )

    points = evaluate_prior_strength_sensitivity_from_arrays(
        snapshot=snap,
        universe=eu,
        telemetry=tel,
        prior_strengths=DEFAULT_PRIOR_STRENGTH_SWEEP,
        split_ratio=args.split_ratio,
        thin_click_threshold=args.thin_threshold,
    )

    print(
        "| Prior Strength M | All Brier | All Log-Loss | Thin Brier | Thin Log-Loss | "
        "Thin Brier Red. | High-Vol Brier | High-Vol Log-Loss |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in points:
        print(
            f"| {p.prior_strength:g} | {p.all_entities.brier_score:.5f} | "
            f"{p.all_entities.log_loss:.5f} | {p.thin_data.brier_score:.5f} | "
            f"{p.thin_data.log_loss:.5f} | {p.thin_brier_reduction_pct:+.2f}% | "
            f"{p.high_volume.brier_score:.5f} | {p.high_volume.log_loss:.5f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
