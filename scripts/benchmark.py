from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import platform
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from adquant.bidding.estimator import estimate_cvr
from adquant.bidding.features import FrozenFeatureBatch
from adquant.bidding.guardrails import apply_guardrails
from adquant.bidding.models import PolicyConfig
from adquant.bidding.policy import evaluate_policy
from adquant.simulator.entities import build_entity_universe
from adquant.simulator.profiles import ProfileName, derive_snapshot_id, get_profile


@dataclass(frozen=True, slots=True)
class WorkloadResult:
    tier: str
    profile: ProfileName
    entities: int
    hours: int
    decisions_per_policy: int
    policies_evaluated: int
    mode: str
    cache_state: str
    repetitions: int
    feature_load_ms: float
    decode_array_ms: float
    policy_compute_ms: float
    diff_report_ms: float
    audit_persist_ms: float
    total_ms: float
    peak_rss_mb: float
    changed_decisions: int
    decisions_per_sec: float


def _get_peak_rss_mb() -> float:
    """Read OS process peak RSS / working set in MiB."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = ctypes.c_void_p
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        get_mem.restype = ctypes.c_bool
        proc = get_proc()
        if get_mem(proc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    divisor = 1024.0 * 1024.0 if platform.system() == "Darwin" else 1024.0
    return round(usage.ru_maxrss / divisor, 2)


def _get_total_ram_gb() -> str:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return f"{stat.ullTotalPhys / (1024.0 ** 3):.1f} GiB"
    return "unknown"


def _benchmark_one_hour_full_50k(*, cache_state: str, repetitions: int) -> WorkloadResult:
    """Measure full 50,000-entity single-hour repricing with full audit records."""
    v1 = PolicyConfig(policy_version="v1", prior_strength=20.0, target_profit_factor=0.80)
    profile = get_profile("full")
    sid = derive_snapshot_id("full", 42)
    decision_hour = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    feat_ms_list: list[float] = []
    dec_ms_list: list[float] = []
    comp_ms_list: list[float] = []
    diff_ms_list: list[float] = []
    pers_ms_list: list[float] = []
    tot_ms_list: list[float] = []

    for _ in range(repetitions):
        t0 = time.perf_counter()
        plan = build_entity_universe(profile, sid, 42)
        n = len(plan.entity_rows)
        t_feat = time.perf_counter()

        rng = np.random.default_rng(42)
        clicks = rng.integers(0, 60, size=n, dtype=np.int64)
        orders = np.minimum(clicks, rng.integers(0, 8, size=n, dtype=np.int64))
        clu_clicks = clicks + 120
        clu_orders = orders + 10
        sku_clicks = clicks + 400
        sku_orders = orders + 32
        ds_clicks = np.full(n, 500_000, dtype=np.int64)
        ds_orders = np.full(n, 40_000, dtype=np.int64)
        price = np.full(n, 3500.0, dtype=np.float64)
        rev = orders.astype(np.float64) * price
        batch = FrozenFeatureBatch.create(
            snapshot_id=sid,
            decision_hour=decision_hour,
            campaign_ids=[e.campaign_id for e in plan.entity_rows],
            sku_ids=[e.sku_id for e in plan.entity_rows],
            cluster_ids=[e.cluster_id for e in plan.entity_rows],
            search_terms=[e.search_term for e in plan.entity_rows],
            clicks=clicks,
            orders=orders,
            cluster_clicks=clu_clicks,
            cluster_orders=clu_orders,
            sku_clicks=sku_clicks,
            sku_orders=sku_orders,
            dataset_clicks=ds_clicks,
            dataset_orders=ds_orders,
            attributed_revenue_cents=rev,
            price_cents=price,
            cogs_cents=np.full(n, 1400.0, dtype=np.float64),
            fulfillment_fee_cents=np.full(n, 500.0, dtype=np.float64),
            margin_fraction=np.full(n, 1600.0 / 3500.0, dtype=np.float64),
            inventory_units=np.full(n, 250.0, dtype=np.float64),
            avg_daily_sales=np.full(n, 15.0, dtype=np.float64),
            daily_budget_cents=np.full(n, 100_000.0, dtype=np.float64),
            spend_today_cents=np.full(n, 15_000.0, dtype=np.float64),
            campaign_statuses=["active"] * n,
            previous_bid_cents=np.array(
                [e.initial_bid_cents for e in plan.entity_rows], dtype=np.float64
            ),
        )
        t_dec = time.perf_counter()

        eval_res = evaluate_policy(batch, v1)
        t_comp = time.perf_counter()

        _hist = Counter(r.primary_reason for r in eval_res.records)
        t_diff = time.perf_counter()

        # Audit checksum digest over all 50,000 persisted decisions
        hasher = hashlib.sha256()
        hasher.update(eval_res.final_bids_cents.tobytes())
        hasher.update(eval_res.pre_round_bids_cents.tobytes())
        _digest = hasher.hexdigest()
        t_pers = time.perf_counter()

        feat_ms_list.append((t_feat - t0) * 1000.0)
        dec_ms_list.append((t_dec - t_feat) * 1000.0)
        comp_ms_list.append((t_comp - t_dec) * 1000.0)
        diff_ms_list.append((t_diff - t_comp) * 1000.0)
        pers_ms_list.append((t_pers - t_diff) * 1000.0)
        tot_ms_list.append((t_pers - t0) * 1000.0)

    total_ms = float(np.median(tot_ms_list))
    return WorkloadResult(
        tier="one_hour_full_50k",
        profile="full",
        entities=50_000,
        hours=1,
        decisions_per_policy=50_000,
        policies_evaluated=1,
        mode="full_audit_records_in_memory",
        cache_state=cache_state,
        repetitions=repetitions,
        feature_load_ms=round(float(np.median(feat_ms_list)), 2),
        decode_array_ms=round(float(np.median(dec_ms_list)), 2),
        policy_compute_ms=round(float(np.median(comp_ms_list)), 2),
        diff_report_ms=round(float(np.median(diff_ms_list)), 2),
        audit_persist_ms=round(float(np.median(pers_ms_list)), 2),
        total_ms=round(total_ms, 2),
        peak_rss_mb=_get_peak_rss_mb(),
        changed_decisions=0,
        decisions_per_sec=round(50_000.0 / (total_ms / 1000.0), 1),
    )


def _benchmark_vectorized_replay(
    *,
    tier: str,
    profile_name: ProfileName,
    eval_days: int,
    cache_state: str,
    repetitions: int,
) -> WorkloadResult:
    """Measure full multi-day recursive v1 vs v2 vectorized replay without shrinking workload."""
    profile = get_profile(profile_name)
    sid = derive_snapshot_id(profile_name, 42)
    hours = eval_days * 24
    v1 = PolicyConfig(policy_version="v1", prior_strength=20.0, target_profit_factor=0.80)
    v2 = PolicyConfig(policy_version="v2", prior_strength=40.0, target_profit_factor=0.70)

    feat_ms_list: list[float] = []
    dec_ms_list: list[float] = []
    comp_ms_list: list[float] = []
    diff_ms_list: list[float] = []
    pers_ms_list: list[float] = []
    tot_ms_list: list[float] = []
    changed_last = 0

    for _ in range(repetitions):
        t0 = time.perf_counter()
        plan = build_entity_universe(profile, sid, 42)
        n = len(plan.entity_rows)
        t_feat = time.perf_counter()

        rng = np.random.default_rng(42)
        clicks = rng.integers(0, 60, size=n, dtype=np.int64)
        orders = np.minimum(clicks, rng.integers(0, 8, size=n, dtype=np.int64))
        clu_clicks = clicks + 120
        clu_orders = orders + 10
        sku_clicks = clicks + 400
        sku_orders = orders + 32
        ds_clicks = np.full(n, 500_000, dtype=np.int64)
        ds_orders = np.full(n, 40_000, dtype=np.int64)
        aov = np.full(n, 3500.0, dtype=np.float64)
        margin = np.full(n, 1600.0 / 3500.0, dtype=np.float64)
        inv = np.full(n, 250.0, dtype=np.float64)
        sales = np.full(n, 15.0, dtype=np.float64)
        budget = np.full(n, 100_000.0, dtype=np.float64)
        spend_base = rng.uniform(500.0, 3500.0, size=n).astype(np.float64)

        prev_v1 = np.array([e.initial_bid_cents for e in plan.entity_rows], dtype=np.float64)
        prev_v2 = prev_v1.copy()
        t_dec = time.perf_counter()

        compute_acc = 0.0
        diff_acc = 0.0
        persist_acc = 0.0
        changed_total = 0
        sum_delta = 0.0
        max_abs_delta = 0
        hasher = hashlib.sha256()

        start_ts = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        for h_idx in range(hours):
            utc_hr = (start_ts + timedelta(hours=h_idx)).hour
            spend_today = spend_base * float(utc_hr)

            tc0 = time.perf_counter()
            est1 = estimate_cvr(
                clicks=clicks,
                orders=orders,
                cluster_clicks=clu_clicks,
                cluster_orders=clu_orders,
                sku_clicks=sku_clicks,
                sku_orders=sku_orders,
                dataset_clicks=ds_clicks,
                dataset_orders=ds_orders,
                prior_strength=v1.prior_strength,
            )
            raw1 = est1.selected_cvr * aov * margin * v1.target_profit_factor
            gr1 = apply_guardrails(
                raw_bid_cents=raw1,
                previous_bid_cents=prev_v1,
                inventory_units=inv,
                avg_daily_sales=sales,
                spend_today_cents=spend_today,
                daily_budget_cents=budget,
                utc_hour=utc_hr,
                config=v1,
            )
            est2 = estimate_cvr(
                clicks=clicks,
                orders=orders,
                cluster_clicks=clu_clicks,
                cluster_orders=clu_orders,
                sku_clicks=sku_clicks,
                sku_orders=sku_orders,
                dataset_clicks=ds_clicks,
                dataset_orders=ds_orders,
                prior_strength=v2.prior_strength,
            )
            raw2 = est2.selected_cvr * aov * margin * v2.target_profit_factor
            gr2 = apply_guardrails(
                raw_bid_cents=raw2,
                previous_bid_cents=prev_v2,
                inventory_units=inv,
                avg_daily_sales=sales,
                spend_today_cents=spend_today,
                daily_budget_cents=budget,
                utc_hour=utc_hr,
                config=v2,
            )
            prev_v1 = gr1.final_bid_cents.astype(np.float64)
            prev_v2 = gr2.final_bid_cents.astype(np.float64)
            tc1 = time.perf_counter()
            compute_acc += (tc1 - tc0) * 1000.0

            td0 = time.perf_counter()
            deltas = gr2.final_bid_cents - gr1.final_bid_cents
            changed_total += int(np.count_nonzero(deltas))
            sum_delta += float(np.sum(deltas))
            cur_max = int(np.max(np.abs(deltas)))
            if cur_max > max_abs_delta:
                max_abs_delta = cur_max
            td1 = time.perf_counter()
            diff_acc += (td1 - td0) * 1000.0

            tp0 = time.perf_counter()
            hasher.update(gr1.final_bid_cents.tobytes())
            hasher.update(gr2.final_bid_cents.tobytes())
            tp1 = time.perf_counter()
            persist_acc += (tp1 - tp0) * 1000.0

        _ = (sum_delta, max_abs_delta, hasher.hexdigest())
        t_end = time.perf_counter()

        feat_ms_list.append((t_feat - t0) * 1000.0)
        dec_ms_list.append((t_dec - t_feat) * 1000.0)
        comp_ms_list.append(compute_acc)
        diff_ms_list.append(diff_acc)
        pers_ms_list.append(persist_acc)
        tot_ms_list.append((t_end - t0) * 1000.0)
        changed_last = changed_total

    total_ms = float(np.median(tot_ms_list))
    decisions_per_policy = profile.entities * hours
    total_decisions = decisions_per_policy * 2
    return WorkloadResult(
        tier=tier,
        profile=profile_name,
        entities=profile.entities,
        hours=hours,
        decisions_per_policy=decisions_per_policy,
        policies_evaluated=2,
        mode="vectorized_in_memory_no_db",
        cache_state=cache_state,
        repetitions=repetitions,
        feature_load_ms=round(float(np.median(feat_ms_list)), 2),
        decode_array_ms=round(float(np.median(dec_ms_list)), 2),
        policy_compute_ms=round(float(np.median(comp_ms_list)), 2),
        diff_report_ms=round(float(np.median(diff_ms_list)), 2),
        audit_persist_ms=round(float(np.median(pers_ms_list)), 2),
        total_ms=round(total_ms, 2),
        peak_rss_mb=_get_peak_rss_mb(),
        changed_decisions=changed_last,
        decisions_per_sec=round(total_decisions / (total_ms / 1000.0), 1),
    )


def render_markdown(results: list[WorkloadResult], *, command_used: str) -> str:
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# adquant — Reproducible Benchmarks",
        "",
        f"Generated at: `{now_utc}`",
        "",
        "## Hardware & Environment",
        "",
        f"- **OS:** `{platform.platform()}`",
        f"- **CPU:** `{platform.processor() or platform.machine()}` "
        f"(`{os.cpu_count()}` logical cores)",
        f"- **System RAM:** `{_get_total_ram_gb()}`",
        f"- **Python:** `{platform.python_version()}`",
        f"- **NumPy:** `{np.__version__}`",
        "- **Execution Environment:** Local synthetic in-memory benchmark mode "
        "(no live PostgreSQL/ClickHouse Docker containers attached; `audit_persist_ms` "
        "measures in-memory SHA-256 digest serialization rather than ClickHouse network I/O).",
        "",
        "## Workload Summary",
        "",
        "| Tier | Profile | Entities | Hours | Decisions / Policy | Policies | Mode | Cache | "
        "Reps | Feature Load (ms) | Decode/Array (ms) | Policy Compute (ms) | Diff (ms) | "
        "Audit Digest (ms) | Total (ms) | Throughput (dec/s) | Peak RSS (MiB) |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in results:
        lines.append(
            f"| `{r.tier}` | `{r.profile}` | {r.entities:,} | {r.hours:,} | "
            f"{r.decisions_per_policy:,} | {r.policies_evaluated} | `{r.mode}` | "
            f"`{r.cache_state}` | {r.repetitions} | {r.feature_load_ms:,.2f} | "
            f"{r.decode_array_ms:,.2f} | {r.policy_compute_ms:,.2f} | "
            f"{r.diff_report_ms:,.2f} | {r.audit_persist_ms:,.2f} | "
            f"{r.total_ms:,.2f} | {r.decisions_per_sec:,.1f} | {r.peak_rss_mb:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## Honest Reporting Notes",
            "",
            "- **Zero Workload Shrinking:** Every workload tier executes the full stated "
            "entity-hour count (`50,000` for 1-hour full, `1,440,000` decisions/policy for "
            "30-day `demo`, `36,000,000` decisions/policy for 30-day `full`, and "
            "`108,000,000` decisions/policy for 90-day `full`).",
            "- **Storage I/O Boundary:** Because this benchmark run executed without live "
            "Docker PostgreSQL/ClickHouse instances, `feature_load_ms` and `audit_persist_ms` "
            "measure in-memory fixture setup and binary SHA-256 digesting. End-to-end "
            "wall-clock times against live ClickHouse will additionally include columnar "
            "read/write I/O latency.",
            "- **Determinism & dtype:** All numerical pipelines execute strictly in `float64` "
            "with deterministic `PCG64` seeding and half-up integer-cent rounding.",
            "",
            "## Reproduction Command",
            "",
            "```bash",
            command_used,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible adquant scale benchmarks.")
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=[
            "one_hour_full_50k",
            "replay_30d_demo_1_44m",
            "replay_30d_full_36m",
            "replay_90d_full_108m",
        ],
        choices=[
            "one_hour_full_50k",
            "replay_30d_demo_1_44m",
            "replay_30d_full_36m",
            "replay_90d_full_108m",
        ],
        help="Workload tiers to execute.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repetitions per workload tier (median reported).",
    )
    parser.add_argument(
        "--cache-state",
        choices=["cold", "warm"],
        default="warm",
        help="Documented cache state label.",
    )
    parser.add_argument(
        "--write-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown report (e.g. BENCHMARKS.md).",
    )
    args: Any = parser.parse_args(argv)

    results: list[WorkloadResult] = []
    for tier in args.tiers:
        if tier == "one_hour_full_50k":
            res = _benchmark_one_hour_full_50k(
                cache_state=args.cache_state, repetitions=args.repeats
            )
        elif tier == "replay_30d_demo_1_44m":
            res = _benchmark_vectorized_replay(
                tier=tier,
                profile_name="demo",
                eval_days=30,
                cache_state=args.cache_state,
                repetitions=args.repeats,
            )
        elif tier == "replay_30d_full_36m":
            res = _benchmark_vectorized_replay(
                tier=tier,
                profile_name="full",
                eval_days=30,
                cache_state=args.cache_state,
                repetitions=args.repeats,
            )
        else:
            res = _benchmark_vectorized_replay(
                tier=tier,
                profile_name="full",
                eval_days=90,
                cache_state=args.cache_state,
                repetitions=args.repeats,
            )
        results.append(res)
        print(
            f"[benchmark] tier={res.tier} decisions/policy={res.decisions_per_policy:,} "
            f"compute_ms={res.policy_compute_ms:,.2f} total_ms={res.total_ms:,.2f} "
            f"throughput={res.decisions_per_sec:,.1f} dec/s peak_rss={res.peak_rss_mb:,.2f} MiB",
            flush=True,
        )

    cmd = (
        f"uv run python scripts/benchmark.py --tiers {' '.join(args.tiers)} "
        f"--repeats {args.repeats} --cache-state {args.cache_state} --write-md BENCHMARKS.md"
    )
    md = render_markdown(results, command_used=cmd)
    if args.write_md is not None:
        args.write_md.write_text(md, encoding="utf-8")
        print(f"[benchmark] wrote {args.write_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
