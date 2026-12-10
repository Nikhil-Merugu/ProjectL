from __future__ import annotations

import argparse
import asyncio
import ctypes
import hashlib
import os
import platform
import socket
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import numpy as np

from adquant.api.main import create_app
from adquant.bidding.estimator import estimate_cvr
from adquant.bidding.features import FrozenFeatureBatch
from adquant.bidding.guardrails import apply_guardrails
from adquant.bidding.models import PolicyConfig
from adquant.bidding.policy import evaluate_policy
from adquant.config import Settings, get_settings, run_async
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.postgres import PostgresRepository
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
    warmup: int
    repetitions: int
    compute_p50_ms: float
    compute_p95_ms: float
    total_p50_ms: float
    total_p95_ms: float
    total_max_ms: float
    peak_rss_mb: float
    changed_decisions: int
    decisions_per_sec: float


@dataclass(frozen=True, slots=True)
class TierBProbeResult:
    live_db_available: bool
    status_label: str
    ch_read_decode_p50_ms: float | None = None
    ch_read_decode_p95_ms: float | None = None
    policy_compute_p50_ms: float | None = None
    policy_compute_p95_ms: float | None = None
    ch_insert_p50_ms: float | None = None
    ch_insert_p95_ms: float | None = None
    ch_insert_rows_per_sec: float | None = None
    api_bidding_50k_p50_ms: float | None = None
    api_bidding_50k_p95_ms: float | None = None
    api_concurrent_read_p50_ms: float | None = None
    api_concurrent_read_p95_ms: float | None = None
    api_concurrent_read_req_per_sec: float | None = None
    api_concurrent_ask_p50_ms: float | None = None
    api_concurrent_ask_p95_ms: float | None = None
    api_concurrent_ask_req_per_sec: float | None = None
    asgi_health_p50_ms: float | None = None
    asgi_health_p95_ms: float | None = None
    asgi_concurrent_rps: float | None = None
    loopback_prof_p50_ms: float | None = None
    loopback_prof_p95_ms: float | None = None
    loopback_prof_rps: float | None = None
    loopback_ask_p50_ms: float | None = None
    loopback_ask_p95_ms: float | None = None
    loopback_ask_rps: float | None = None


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


def _stats(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return (
        round(float(np.percentile(arr, 50)), 2),
        round(float(np.percentile(arr, 95)), 2),
        round(float(np.max(arr)), 2),
    )


def _benchmark_one_hour_full_50k(
    *, cache_state: str, warmup: int, repetitions: int
) -> WorkloadResult:
    """Measure Tier A 50,000-entity single-hour vectorized policy + full audit records."""
    v1 = PolicyConfig(policy_version="v1", prior_strength=20.0, target_profit_factor=0.80)
    profile = get_profile("full")
    sid = derive_snapshot_id("full", 42)
    decision_hour = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    comp_ms_list: list[float] = []
    tot_ms_list: list[float] = []

    for it in range(warmup + repetitions):
        t0 = time.perf_counter()
        plan = build_entity_universe(profile, sid, 42)
        n = len(plan.entity_rows)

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
        hasher = hashlib.sha256()
        hasher.update(eval_res.final_bids_cents.tobytes())
        hasher.update(eval_res.pre_round_bids_cents.tobytes())
        _digest = hasher.hexdigest()
        t_end = time.perf_counter()

        if it >= warmup:
            comp_ms_list.append((t_comp - t_dec) * 1000.0)
            tot_ms_list.append((t_end - t0) * 1000.0)

    comp_p50, _, _ = _stats(comp_ms_list)
    tot_p50, tot_p95, tot_max = _stats(tot_ms_list)
    return WorkloadResult(
        tier="one_hour_full_50k",
        profile="full",
        entities=50_000,
        hours=1,
        decisions_per_policy=50_000,
        policies_evaluated=1,
        mode="tier_a_in_memory_compute_only",
        cache_state=cache_state,
        warmup=warmup,
        repetitions=repetitions,
        compute_p50_ms=comp_p50,
        compute_p95_ms=round(float(np.percentile(comp_ms_list, 95)), 2),
        total_p50_ms=tot_p50,
        total_p95_ms=tot_p95,
        total_max_ms=tot_max,
        peak_rss_mb=_get_peak_rss_mb(),
        changed_decisions=0,
        decisions_per_sec=round(50_000.0 / (tot_p50 / 1000.0), 1),
    )


def _benchmark_vectorized_replay(
    *,
    tier: str,
    profile_name: ProfileName,
    eval_days: int,
    cache_state: str,
    warmup: int,
    repetitions: int,
) -> WorkloadResult:
    """Measure Tier A multi-day recursive v1 vs v2 vectorized compute without DB I/O."""
    profile = get_profile(profile_name)
    sid = derive_snapshot_id(profile_name, 42)
    hours = eval_days * 24
    v1 = PolicyConfig(policy_version="v1", prior_strength=20.0, target_profit_factor=0.80)
    v2 = PolicyConfig(policy_version="v2", prior_strength=40.0, target_profit_factor=0.70)

    comp_ms_list: list[float] = []
    tot_ms_list: list[float] = []
    changed_last = 0

    for it in range(warmup + repetitions):
        t0 = time.perf_counter()
        plan = build_entity_universe(profile, sid, 42)
        n = len(plan.entity_rows)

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

        compute_acc = 0.0
        changed_total = 0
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

            deltas = gr2.final_bid_cents - gr1.final_bid_cents
            changed_total += int(np.count_nonzero(deltas))
            hasher.update(gr1.final_bid_cents.tobytes())
            hasher.update(gr2.final_bid_cents.tobytes())

        _ = hasher.hexdigest()
        t_end = time.perf_counter()

        if it >= warmup:
            comp_ms_list.append(compute_acc)
            tot_ms_list.append((t_end - t0) * 1000.0)
            changed_last = changed_total

    comp_p50, comp_p95, _ = _stats(comp_ms_list)
    tot_p50, tot_p95, tot_max = _stats(tot_ms_list)
    decisions_per_policy = profile.entities * hours
    total_decisions = decisions_per_policy * 2
    return WorkloadResult(
        tier=tier,
        profile=profile_name,
        entities=profile.entities,
        hours=hours,
        decisions_per_policy=decisions_per_policy,
        policies_evaluated=2,
        mode="tier_a_in_memory_compute_only",
        cache_state=cache_state,
        warmup=warmup,
        repetitions=repetitions,
        compute_p50_ms=comp_p50,
        compute_p95_ms=comp_p95,
        total_p50_ms=tot_p50,
        total_p95_ms=tot_p95,
        total_max_ms=tot_max,
        peak_rss_mb=_get_peak_rss_mb(),
        changed_decisions=changed_last,
        decisions_per_sec=round(total_decisions / (tot_p50 / 1000.0), 1),
    )


def _port_open(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.25)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


async def _measure_tier_b(
    *, warmup: int, repetitions: int, settings: Settings
) -> TierBProbeResult:
    pg_ok = _port_open("127.0.0.1", 5432)
    ch_ok = _port_open("127.0.0.1", settings.ch_port)

    from adquant.db.models import (
        CampaignHourlyFinancialRow,
        CampaignHourlySpendRow,
        PolicyRecord,
        RunRecord,
        SnapshotRecord,
        ensure_utc,
    )
    from adquant.db.models import (
        PolicyConfig as DbPolicyConfig,
    )
    from adquant.simulator.generator import generate_in_memory_snapshot

    tiny_prof = get_profile("tiny")
    tiny_snap_art = generate_in_memory_snapshot("tiny", root_seed=42)
    tiny_cid = tiny_snap_art.plan.entity_rows[0].campaign_id
    tiny_snap = SnapshotRecord(
        snapshot_id=tiny_snap_art.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=tiny_prof.warmup_start_ts,
        eval_start_ts=tiny_prof.eval_start_ts,
        eval_end_ts=tiny_prof.eval_end_ts,
        attribution_cutoff_ts=tiny_prof.eval_end_ts,
        entity_count=len(tiny_snap_art.plan.entity_rows),
        telemetry_row_count=len(tiny_snap_art.telemetry_rows),
        checksum=tiny_snap_art.checksum,
        status="sealed",
    )
    op_margin: dict[tuple[datetime, str, UUID], float] = {
        (ensure_utc(o.effective_hour_ts), o.sku_id, o.campaign_id): float(o.margin_fraction)
        for o in tiny_snap_art.operational_rows
    }
    fin_agg: dict[tuple[UUID, datetime, str], list[int]] = {}
    for row in tiny_snap_art.telemetry_rows:
        if row.campaign_id != tiny_cid:
            continue
        hr = ensure_utc(row.hour_ts)
        acc = fin_agg.setdefault((row.campaign_id, hr, row.sku_id), [0, 0, 0, 0, 0])
        acc[0] += int(row.impressions)
        acc[1] += int(row.clicks)
        acc[2] += int(row.orders)
        acc[3] += int(row.spend_cents)
        acc[4] += int(row.revenue_cents)
    fin_rows: list[CampaignHourlyFinancialRow] = [
        CampaignHourlyFinancialRow(
            hour_ts=hr,
            sku_id=sku,
            impressions=v[0],
            clicks=v[1],
            orders=v[2],
            spend_cents=v[3],
            revenue_cents=v[4],
            historical_margin_fraction=op_margin.get((hr, sku, cid), 0.35),
        )
        for (cid, hr, sku), v in sorted(fin_agg.items(), key=lambda kv: kv[0][1])
    ]
    entity_campaign_ids = {e.campaign_id for e in tiny_snap_art.plan.entity_rows}

    class _BenchPg:
        async def open(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def ping_and_check_migrations(self) -> bool:
            return True

        async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
            return tiny_snap

        async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
            return tiny_snap

        async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
            return tiny_snap

        async def list_snapshots(self) -> list[SnapshotRecord]:
            return [tiny_snap]

        async def list_runs(self, *, limit: int = 50) -> list[RunRecord]:
            return []

        async def get_policy(self, version: str) -> PolicyRecord:
            return PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version=version,
                name="Default",
                config=DbPolicyConfig(prior_strength=20, target_profit_factor=0.8),
                config_digest="bench",
                is_active=True,
            )

    class _BenchCh:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def ping_and_check_migrations(self) -> bool:
            return True

        async def campaign_exists_in_snapshot(
            self, snapshot_id: UUID, campaign_id: UUID
        ) -> bool:
            return campaign_id in entity_campaign_ids

        async def read_campaign_hourly_financials(
            self,
            snapshot_id: UUID,
            campaign_id: UUID,
            start_ts: datetime,
            end_ts: datetime,
        ) -> list[CampaignHourlyFinancialRow]:
            s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
            return [r for r in fin_rows if s_utc <= ensure_utc(r.hour_ts) < e_utc]

        async def read_campaign_hourly_spend_and_clicks(
            self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
        ) -> list[CampaignHourlySpendRow]:
            return []

        async def read_campaign_hourly_decision_reasons(
            self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
        ) -> dict[datetime, list[str]]:
            return {}

        async def query_bid_decisions_for_attribution(self, **kwargs: Any) -> list[Any]:
            return []

    app = create_app(
        Settings(mode="local"),
        pg_repo=_BenchPg(),  # type: ignore[arg-type]
        ch_repo=_BenchCh(),  # type: ignore[arg-type]
    )
    asgi_lat_ms: list[float] = []
    lb_prof_ms: list[float] = []
    lb_ask_ms: list[float] = []
    rps_last = 0.0
    lb_prof_rps_list: list[float] = []
    lb_ask_rps_list: list[float] = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for it in range(warmup + repetitions):
            t0 = time.perf_counter()
            resps = await asyncio.gather(*[client.get("/health/ready") for _ in range(10)])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert all(r.status_code == 200 for r in resps)

            tp0 = time.perf_counter()
            prof_resps = await asyncio.gather(
                *[
                    client.get(
                        "/v1/metrics/profitability",
                        params={
                            "campaign_id": str(tiny_cid),
                            "start_date": "2026-06-01",
                            "end_date": "2026-06-03",
                            "snapshot_id": str(tiny_snap.snapshot_id),
                        },
                    )
                    for _ in range(10)
                ]
            )
            dp_ms = (time.perf_counter() - tp0) * 1000.0
            assert all(r.status_code == 200 for r in prof_resps)

            ta0 = time.perf_counter()
            ask_resps = await asyncio.gather(
                *[
                    client.post(
                        "/v1/agent/ask",
                        json={
                            "question": "What is campaign profitability?",
                            "campaign_id": str(tiny_cid),
                            "start_date": "2026-06-01",
                            "end_date": "2026-06-03",
                            "snapshot_id": str(tiny_snap.snapshot_id),
                            "llm_provider": "deterministic",
                        },
                    )
                    for _ in range(10)
                ]
            )
            da_ms = (time.perf_counter() - ta0) * 1000.0
            assert all(r.status_code == 200 for r in ask_resps)

            if it >= warmup:
                asgi_lat_ms.append(dt_ms / 10.0)
                rps_last = 10.0 / (dt_ms / 1000.0)
                lb_prof_ms.append(dp_ms / 10.0)
                lb_prof_rps_list.append(10.0 / (dp_ms / 1000.0))
                lb_ask_ms.append(da_ms / 10.0)
                lb_ask_rps_list.append(10.0 / (da_ms / 1000.0))
    asgi_p50, asgi_p95, _ = _stats(asgi_lat_ms)
    lb_prof_p50, lb_prof_p95, _ = _stats(lb_prof_ms)
    lb_ask_p50, lb_ask_p95, _ = _stats(lb_ask_ms)
    lb_prof_rps = round(float(np.median(lb_prof_rps_list)), 1)
    lb_ask_rps = round(float(np.median(lb_ask_rps_list)), 1)

    if not (pg_ok and ch_ok):
        return TierBProbeResult(
            live_db_available=False,
            status_label="not_run_on_host (PostgreSQL 5432 / ClickHouse 8123 not listening)",
            asgi_health_p50_ms=asgi_p50,
            asgi_health_p95_ms=asgi_p95,
            asgi_concurrent_rps=round(rps_last, 1),
            loopback_prof_p50_ms=lb_prof_p50,
            loopback_prof_p95_ms=lb_prof_p95,
            loopback_prof_rps=lb_prof_rps,
            loopback_ask_p50_ms=lb_ask_p50,
            loopback_ask_p95_ms=lb_ask_p95,
            loopback_ask_rps=lb_ask_rps,
        )

    pg = PostgresRepository(settings)
    ch = ClickHouseRepository(settings)
    await pg.open()
    ch.open()
    try:
        sid = derive_snapshot_id("full", 42)
        snap = await pg.verify_snapshot_sealed(sid)
        live_app = create_app(settings, pg_repo=pg, ch_repo=ch)
        live_transport = httpx.ASGITransport(app=live_app)

        read_ms: list[float] = []
        comp_ms: list[float] = []
        ins_ms: list[float] = []
        api_run_ms: list[float] = []
        conc_read_ms: list[float] = []
        conc_rps_list: list[float] = []
        conc_ask_ms: list[float] = []
        conc_ask_rps_list: list[float] = []
        ins_rows_per_sec_list: list[float] = []

        eu = await ch.read_entity_universe_arrays(sid)
        sample_cid = str(eu.campaign_ids[0])
        v1 = PolicyConfig(policy_version="v1", prior_strength=20.0, target_profit_factor=0.80)
        hour_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

        async with httpx.AsyncClient(transport=live_transport, base_url="http://test") as client:
            for it in range(warmup + repetitions):
                tr0 = time.perf_counter()
                tel = await ch.read_hourly_telemetry_arrays(
                    sid, hour_ts - timedelta(days=30), hour_ts
                )
                _ = await ch.read_operational_snapshots_at_hour(sid, hour_ts)
                tr1 = time.perf_counter()

                n = len(eu.campaign_ids)
                batch = FrozenFeatureBatch.create(
                    snapshot_id=sid,
                    decision_hour=hour_ts,
                    campaign_ids=eu.campaign_ids,
                    sku_ids=eu.sku_ids,
                    cluster_ids=eu.cluster_ids,
                    search_terms=eu.search_terms,
                    clicks=np.zeros(n, dtype=np.int64),
                    orders=np.zeros(n, dtype=np.int64),
                    cluster_clicks=np.full(n, 100, dtype=np.int64),
                    cluster_orders=np.full(n, 10, dtype=np.int64),
                    sku_clicks=np.full(n, 100, dtype=np.int64),
                    sku_orders=np.full(n, 10, dtype=np.int64),
                    dataset_clicks=np.full(n, 1000, dtype=np.int64),
                    dataset_orders=np.full(n, 100, dtype=np.int64),
                    attributed_revenue_cents=np.zeros(n, dtype=np.float64),
                    price_cents=np.full(n, 3500.0, dtype=np.float64),
                    cogs_cents=np.full(n, 1400.0, dtype=np.float64),
                    fulfillment_fee_cents=np.full(n, 500.0, dtype=np.float64),
                    margin_fraction=np.full(n, 0.45, dtype=np.float64),
                    inventory_units=np.full(n, 250.0, dtype=np.float64),
                    avg_daily_sales=np.full(n, 15.0, dtype=np.float64),
                    daily_budget_cents=np.full(n, 100_000.0, dtype=np.float64),
                    spend_today_cents=np.full(n, 5000.0, dtype=np.float64),
                    campaign_statuses=["active"] * n,
                    previous_bid_cents=eu.initial_bid_cents,
                )
                tc0 = time.perf_counter()
                eval_res = evaluate_policy(batch, v1)
                tc1 = time.perf_counter()

                run_id = uuid4()
                ti0 = time.perf_counter()
                rows = [rec.to_db_row(run_id=run_id, is_dry_run=True) for rec in eval_res.records]
                await ch.insert_bid_decisions(run_id, rows)
                ti1 = time.perf_counter()

                ta0 = time.perf_counter()
                r_api = await client.post(
                    "/v1/bidding/run",
                    json={
                        "decision_hour": (hour_ts + timedelta(hours=it % 24)).isoformat(),
                        "policy_version": "v1",
                        "snapshot_id": str(snap.snapshot_id),
                        "random_seed": 42,
                    },
                )
                ta1 = time.perf_counter()
                assert r_api.status_code == 200, f"HTTP {r_api.status_code}: {r_api.text[:500]}"

                tc_r0 = time.perf_counter()
                r_reads = await asyncio.gather(
                    *[
                        client.get(
                            "/v1/metrics/profitability",
                            params={
                                "campaign_id": sample_cid,
                                "start_date": "2026-06-01",
                                "end_date": "2026-06-07",
                                "snapshot_id": str(snap.snapshot_id),
                            },
                        )
                        for _ in range(10)
                    ]
                )
                tc_r1 = time.perf_counter()
                assert all(rr.status_code == 200 for rr in r_reads)

                tc_a0 = time.perf_counter()
                r_asks = await asyncio.gather(
                    *[
                        client.post(
                            "/v1/agent/ask",
                            json={
                                "question": "What is campaign profitability?",
                                "campaign_id": sample_cid,
                                "start_date": "2026-06-01",
                                "end_date": "2026-06-07",
                                "snapshot_id": str(snap.snapshot_id),
                                "llm_provider": "deterministic",
                            },
                        )
                        for _ in range(10)
                    ]
                )
                tc_a1 = time.perf_counter()
                assert all(ra.status_code == 200 for ra in r_asks)
                _ = len(tel.hour_ts)

                if it >= warmup:
                    read_ms.append((tr1 - tr0) * 1000.0)
                    comp_ms.append((tc1 - tc0) * 1000.0)
                    ins_dur = (ti1 - ti0) * 1000.0
                    ins_ms.append(ins_dur)
                    ins_rows_per_sec_list.append(len(rows) / (ins_dur / 1000.0))
                    api_run_ms.append((ta1 - ta0) * 1000.0)
                    batch_dur = (tc_r1 - tc_r0) * 1000.0
                    conc_read_ms.append(batch_dur / 10.0)
                    conc_rps_list.append(10.0 / (batch_dur / 1000.0))
                    ask_dur = (tc_a1 - tc_a0) * 1000.0
                    conc_ask_ms.append(ask_dur / 10.0)
                    conc_ask_rps_list.append(10.0 / (ask_dur / 1000.0))

        r_p50, r_p95, _ = _stats(read_ms)
        c_p50, c_p95, _ = _stats(comp_ms)
        i_p50, i_p95, _ = _stats(ins_ms)
        a_p50, a_p95, _ = _stats(api_run_ms)
        cr_p50, cr_p95, _ = _stats(conc_read_ms)
        ca_p50, ca_p95, _ = _stats(conc_ask_ms)
        return TierBProbeResult(
            live_db_available=True,
            status_label="Measured against live PostgreSQL 16 + ClickHouse Server",
            ch_read_decode_p50_ms=r_p50,
            ch_read_decode_p95_ms=r_p95,
            policy_compute_p50_ms=c_p50,
            policy_compute_p95_ms=c_p95,
            ch_insert_p50_ms=i_p50,
            ch_insert_p95_ms=i_p95,
            ch_insert_rows_per_sec=round(float(np.median(ins_rows_per_sec_list)), 1),
            api_bidding_50k_p50_ms=a_p50,
            api_bidding_50k_p95_ms=a_p95,
            api_concurrent_read_p50_ms=cr_p50,
            api_concurrent_read_p95_ms=cr_p95,
            api_concurrent_read_req_per_sec=round(float(np.median(conc_rps_list)), 1),
            api_concurrent_ask_p50_ms=ca_p50,
            api_concurrent_ask_p95_ms=ca_p95,
            api_concurrent_ask_req_per_sec=round(float(np.median(conc_ask_rps_list)), 1),
            asgi_health_p50_ms=asgi_p50,
            asgi_health_p95_ms=asgi_p95,
            asgi_concurrent_rps=round(rps_last, 1),
            loopback_prof_p50_ms=lb_prof_p50,
            loopback_prof_p95_ms=lb_prof_p95,
            loopback_prof_rps=lb_prof_rps,
            loopback_ask_p50_ms=lb_ask_p50,
            loopback_ask_p95_ms=lb_ask_p95,
            loopback_ask_rps=lb_ask_rps,
        )
    finally:
        ch.close()
        await pg.close()


def _extract_tier_a_block(existing_md: str) -> str | None:
    start_marker = "## Tier A — Pure Vectorized Compute"
    end_marker = "\n---\n\n## Tier B"
    start = existing_md.find(start_marker)
    end = existing_md.find(end_marker)
    if start == -1 or end == -1 or end <= start:
        return None
    return existing_md[start:end].strip()


def render_markdown(
    results: list[WorkloadResult],
    tier_b: TierBProbeResult,
    *,
    command_used: str,
    existing_tier_a_block: str | None = None,
) -> str:
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# adquant — Two-Tier Reproducible Benchmarks",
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
        "",
        "---",
        "",
    ]

    if existing_tier_a_block is not None and not results:
        lines.append(existing_tier_a_block)
    else:
        lines.extend(
            [
                "## Tier A — Pure Vectorized Compute (In-Memory NumPy + Guardrail LUT)",
                "",
                "> **Scope:** CPU & memory compute throughput only "
                "(2 warm-up runs discarded + 10 measured iterations). "
                "Zero database network I/O is included in Tier A; "
                "live database reads/writes are isolated in Tier B.",
                "",
                "| Tier | Profile | Entities | Hours | Decisions / Policy | Policies | "
                "Warmup / Reps | Compute p50 (ms) | Compute p95 (ms) | Total p50 (ms) | "
                "Total p95 (ms) | Total Max (ms) | Throughput (dec/s) | Peak RSS (MiB) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in results:
            lines.append(
                f"| `{r.tier}` | `{r.profile}` | {r.entities:,} | {r.hours:,} | "
                f"{r.decisions_per_policy:,} | {r.policies_evaluated} | "
                f"{r.warmup}+{r.repetitions} | "
                f"{r.compute_p50_ms:,.2f} | {r.compute_p95_ms:,.2f} | "
                f"{r.total_p50_ms:,.2f} | {r.total_p95_ms:,.2f} | {r.total_max_ms:,.2f} | "
                f"{r.decisions_per_sec:,.1f} | {r.peak_rss_mb:,.2f} |"
            )

    asgi_p50 = (
        f"{tier_b.asgi_health_p50_ms:.2f}" if tier_b.asgi_health_p50_ms is not None else "n/a"
    )
    asgi_p95 = (
        f"{tier_b.asgi_health_p95_ms:.2f}" if tier_b.asgi_health_p95_ms is not None else "n/a"
    )
    asgi_rps = (
        f"{tier_b.asgi_concurrent_rps:,.1f}"
        if tier_b.asgi_concurrent_rps is not None
        else "n/a"
    )
    lb_prof_p50 = (
        f"{tier_b.loopback_prof_p50_ms:.2f}" if tier_b.loopback_prof_p50_ms is not None else "n/a"
    )
    lb_prof_p95 = (
        f"{tier_b.loopback_prof_p95_ms:.2f}" if tier_b.loopback_prof_p95_ms is not None else "n/a"
    )
    lb_prof_rps = (
        f"{tier_b.loopback_prof_rps:,.1f}" if tier_b.loopback_prof_rps is not None else "n/a"
    )
    lb_ask_p50 = (
        f"{tier_b.loopback_ask_p50_ms:.2f}" if tier_b.loopback_ask_p50_ms is not None else "n/a"
    )
    lb_ask_p95 = (
        f"{tier_b.loopback_ask_p95_ms:.2f}" if tier_b.loopback_ask_p95_ms is not None else "n/a"
    )
    lb_ask_rps = (
        f"{tier_b.loopback_ask_rps:,.1f}" if tier_b.loopback_ask_rps is not None else "n/a"
    )
    lines.extend(
        [
            "",
            "---",
            "",
            "## Tier B — Full Storage & API End-to-End",
            "",
            f"- **Database Status:** `{tier_b.status_label}`",
            "",
            "### Loopback ASGI API Concurrency "
            "(10 Parallel `httpx` Async Workers, In-Memory Fixture — Zero DB Network I/O)",
            "",
            "| Endpoint (10 Concurrent Async Workers) | p50 (ms) | p95 (ms) | Throughput (req/s) |",
            "|---|---:|---:|---:|",
            f"| `GET /health/ready` | {asgi_p50} | {asgi_p95} | {asgi_rps} |",
            f"| `GET /v1/metrics/profitability` | {lb_prof_p50} | {lb_prof_p95} | {lb_prof_rps} |",
            f"| `POST /v1/agent/ask` | {lb_ask_p50} | {lb_ask_p95} | {lb_ask_rps} |",
            "",
            "### Live Storage & End-to-End Database Benchmarks",
            "",
        ]
    )

    if tier_b.live_db_available:
        lines.extend(
            [
                "| Tier B Live-DB Measurement | p50 (ms) | p95 (ms) | Throughput |",
                "|---|---:|---:|---:|",
                f"| ClickHouse feature read + decode (50k entities) | "
                f"{tier_b.ch_read_decode_p50_ms:.2f} | {tier_b.ch_read_decode_p95_ms:.2f} | — |",
                f"| Policy compute (50k entities) | "
                f"{tier_b.policy_compute_p50_ms:.2f} | {tier_b.policy_compute_p95_ms:.2f} | — |",
                f"| ClickHouse `bid_decision_log` batch insert (50k rows) | "
                f"{tier_b.ch_insert_p50_ms:.2f} | {tier_b.ch_insert_p95_ms:.2f} | "
                f"{tier_b.ch_insert_rows_per_sec:,.1f} rows/s |",
                f"| Synchronous `POST /v1/bidding/run` E2E (50k entities) | "
                f"{tier_b.api_bidding_50k_p50_ms:.2f} | "
                f"{tier_b.api_bidding_50k_p95_ms:.2f} | — |",
                f"| Concurrent `GET /v1/metrics/profitability` (10 async workers, live CH) | "
                f"{tier_b.api_concurrent_read_p50_ms:.2f} | "
                f"{tier_b.api_concurrent_read_p95_ms:.2f} | "
                f"{tier_b.api_concurrent_read_req_per_sec:,.1f} req/s |",
                f"| Concurrent `POST /v1/agent/ask` (10 async workers, live CH) | "
                f"{tier_b.api_concurrent_ask_p50_ms:.2f} | "
                f"{tier_b.api_concurrent_ask_p95_ms:.2f} | "
                f"{tier_b.api_concurrent_ask_req_per_sec:,.1f} req/s |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "| Tier B Live-DB Metric | Status on This Host |",
                "|---|---|",
                "| ClickHouse feature read + decode (50k entities) | "
                "`not_run_on_host` (`127.0.0.1:8123` not listening) |",
                "| Policy compute inside E2E pipeline (50k entities) | "
                "`not_run_on_host` (see Tier A for isolated compute p50/p95) |",
                "| ClickHouse `bid_decision_log` batch insert (50k rows) | "
                "`not_run_on_host` (`127.0.0.1:8123` not listening) |",
                "| Synchronous `POST /v1/bidding/run` E2E (50k entities) | "
                "`not_run_on_host` (`127.0.0.1:5432` / `8123` not listening) |",
                "| Concurrent `GET /v1/metrics/profitability` + `POST /v1/agent/ask` (live DB) | "
                "`not_run_on_host` (lock-isolation & parallel Decimal consistency verified in "
                "`tests/integration/test_phase11_production_validation.py`) |",
                "",
                "Run live Tier B storage & API benchmarks once "
                "PostgreSQL 16 + ClickHouse are running:",
                "",
                "```bash",
                "docker compose up -d",
                "uv run adquant migrate",
                "uv run adquant seed --profile full --seed 42",
                "uv run python scripts/benchmark.py --tier-b-only "
                "--warmup 2 --repeats 10 --write-md BENCHMARKS.md",
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## Honest Reporting Notes",
            "",
            "- **Strict Two-Tier Separation:** Tier A reports pure `float64` NumPy + lookup-table "
            "policy compute throughput across full entity-hour workloads (`50,000` single-hour, "
            "`1,440,000` decisions/policy 30d `demo`, `36,000,000` 30d `full`, `108,000,000` 90d "
            "`full`). In-memory SHA-256 hashing is never conflated with ClickHouse network I/O.",
            "- **Percentile Discipline:** All reported p50 (median), p95, and max timings discard "
            "2 warm-up iterations and aggregate across 10 measured repetitions.",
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
    parser = argparse.ArgumentParser(description="Run reproducible two-tier adquant benchmarks.")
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
        help="Tier A workload tiers to execute.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Warm-up iterations discarded before measuring (default 2).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=10,
        help="Measured repetitions per workload tier (default 10).",
    )
    parser.add_argument(
        "--cache-state",
        choices=["cold", "warm"],
        default="warm",
        help="Documented cache state label.",
    )
    parser.add_argument(
        "--tier-b-only",
        action="store_true",
        help=(
            "Skip Tier A compute runs and refresh Tier B "
            "(preserving existing Tier A table if --write-md exists)."
        ),
    )
    parser.add_argument(
        "--write-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown report (e.g. BENCHMARKS.md).",
    )
    args: Any = parser.parse_args(argv)

    existing_tier_a: str | None = None
    if args.tier_b_only and args.write_md is not None and args.write_md.exists():
        existing_tier_a = _extract_tier_a_block(args.write_md.read_text(encoding="utf-8"))

    results: list[WorkloadResult] = []
    if not args.tier_b_only:
        for tier in args.tiers:
            if tier == "one_hour_full_50k":
                res = _benchmark_one_hour_full_50k(
                    cache_state=args.cache_state,
                    warmup=args.warmup,
                    repetitions=args.repeats,
                )
            elif tier == "replay_30d_demo_1_44m":
                res = _benchmark_vectorized_replay(
                    tier=tier,
                    profile_name="demo",
                    eval_days=30,
                    cache_state=args.cache_state,
                    warmup=args.warmup,
                    repetitions=args.repeats,
                )
            elif tier == "replay_30d_full_36m":
                res = _benchmark_vectorized_replay(
                    tier=tier,
                    profile_name="full",
                    eval_days=30,
                    cache_state=args.cache_state,
                    warmup=args.warmup,
                    repetitions=args.repeats,
                )
            else:
                res = _benchmark_vectorized_replay(
                    tier=tier,
                    profile_name="full",
                    eval_days=90,
                    cache_state=args.cache_state,
                    warmup=args.warmup,
                    repetitions=args.repeats,
                )
            results.append(res)
            print(
                f"[tier-a] tier={res.tier} p50={res.total_p50_ms:,.2f}ms "
                f"p95={res.total_p95_ms:,.2f}ms max={res.total_max_ms:,.2f}ms "
                f"throughput={res.decisions_per_sec:,.1f} dec/s "
                f"peak_rss={res.peak_rss_mb:,.2f} MiB",
                flush=True,
            )

    tier_b = run_async(
        _measure_tier_b(warmup=args.warmup, repetitions=args.repeats, settings=get_settings())
    )
    print(
        f"[tier-b] {tier_b.status_label} "
        f"loopback_prof_p50={tier_b.loopback_prof_p50_ms}ms "
        f"loopback_ask_p50={tier_b.loopback_ask_p50_ms}ms",
        flush=True,
    )

    cmd = (
        "uv run python scripts/benchmark.py "
        + ("--tier-b-only " if args.tier_b_only else f"--tiers {' '.join(args.tiers)} ")
        + f"--warmup {args.warmup} --repeats {args.repeats} "
        f"--cache-state {args.cache_state} --write-md BENCHMARKS.md"
    )
    md = render_markdown(
        results,
        tier_b,
        command_used=cmd,
        existing_tier_a_block=existing_tier_a,
    )
    if args.write_md is not None:
        args.write_md.write_text(md, encoding="utf-8")
        print(f"[benchmark] wrote {args.write_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
