from __future__ import annotations

import base64
import csv
import io
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from openpyxl import Workbook, load_workbook
from pydantic import SecretStr

from adquant.agent.investigator import investigate_question
from adquant.agent.models import AgentAskRequest, ProviderName
from adquant.agent.providers import DEFAULT_PROVIDER_MODEL, PROVIDER_MODELS, verify_provider_key
from adquant.api.main import create_app
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    CampaignHourlyFinancialRow,
    CampaignHourlySpendRow,
    CampaignRecord,
    EntityUniverseArrays,
    EntityUniverseRow,
    HourlyTelemetryArrays,
    HourlyTelemetryRow,
    OperationalSnapshotArrays,
    OperationalSnapshotRow,
    PolicyRecord,
    ReplayReportRow,
    RunRecord,
    SkuRecord,
    SnapshotRecord,
    compute_decision_checksum,
    compute_telemetry_checksum,
    ensure_utc,
)
from adquant.db.models import (
    PolicyConfig as DbPolicyConfig,
)
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.bulksheet_exporter import BULKSHEET_COLUMNS
from adquant.mcp.server import create_mcp_server
from adquant.simulator.generator import generate_in_memory_snapshot
from adquant.simulator.profiles import get_profile


class _Phase12PgRepo:
    def __init__(self) -> None:
        self.skus: dict[str, SkuRecord] = {}
        self.campaigns: dict[UUID, CampaignRecord] = {}
        self.snapshots: dict[UUID, SnapshotRecord] = {}
        self.runs: dict[UUID, RunRecord] = {}
        v1 = DbPolicyConfig(prior_strength=20, target_profit_factor=0.8)
        v2 = DbPolicyConfig(prior_strength=40, target_profit_factor=0.7)
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Default",
                config=v1,
                config_digest=v1.digest(),
                is_active=True,
            ),
            "v2": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000002"),
                version="v2",
                name="Candidate",
                config=v2,
                config_digest=v2.digest(),
                is_active=True,
            ),
        }

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def register_policy(
        self,
        *,
        policy_id: UUID,
        version: str,
        name: str,
        config: DbPolicyConfig,
        is_active: bool = True,
    ) -> PolicyRecord:
        existing = self.policies.get(version)
        if existing is not None:
            return existing
        rec = PolicyRecord(
            policy_id=policy_id,
            version=version,
            name=name,
            config=config,
            config_digest=config.digest(),
            is_active=is_active,
        )
        self.policies[version] = rec
        return rec

    async def get_policy(self, version: str) -> PolicyRecord:
        if version not in self.policies:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Policy '{version}' not found")
        return self.policies[version]

    async def upsert_skus(self, skus: Sequence[SkuRecord]) -> None:
        for s in skus:
            self.skus[s.sku_id] = s

    async def upsert_campaigns(self, campaigns: Sequence[CampaignRecord]) -> None:
        for c in campaigns:
            self.campaigns[c.campaign_id] = c

    async def find_snapshot(self, snapshot_id: UUID) -> SnapshotRecord | None:
        return self.snapshots.get(snapshot_id)

    async def delete_snapshot(self, snapshot_id: UUID) -> None:
        self.snapshots.pop(snapshot_id, None)

    async def create_snapshot(self, snapshot: SnapshotRecord) -> SnapshotRecord:
        self.snapshots[snapshot.snapshot_id] = snapshot
        return snapshot

    async def seal_snapshot(
        self,
        *,
        snapshot_id: UUID,
        entity_count: int,
        telemetry_row_count: int,
        checksum: str,
        manifest_json: dict[str, Any] | None = None,
    ) -> SnapshotRecord:
        upd = self.snapshots[snapshot_id].model_copy(
            update={
                "status": "sealed",
                "entity_count": entity_count,
                "telemetry_row_count": telemetry_row_count,
                "checksum": checksum,
                "manifest_json": manifest_json or {},
            }
        )
        self.snapshots[snapshot_id] = upd
        return upd

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        snap = self.snapshots.get(snapshot_id)
        if snap is None or snap.status != "sealed":
            raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, f"Snapshot '{snapshot_id}' unsealed")
        return snap

    async def get_latest_sealed_snapshot(self) -> SnapshotRecord:
        for s in reversed(list(self.snapshots.values())):
            if s.status == "sealed":
                return s
        raise AdquantError(ErrorCode.SNAPSHOT_INCOMPLETE, "No sealed snapshot")

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        return await self.verify_snapshot_sealed(snapshot_id)

    async def list_snapshots(self, *, limit: int = 50) -> list[SnapshotRecord]:
        return list(reversed(list(self.snapshots.values())))[:limit]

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
    ) -> tuple[RunRecord, bool]:
        rec = RunRecord(
            run_id=run_id,
            parent_run_id=parent_run_id,
            run_type=run_type,  # type: ignore[arg-type]
            status="running",
            policy_version=policy_version,
            snapshot_id=snapshot_id,
            start_ts=ensure_utc(start_ts),
            end_ts=ensure_utc(end_ts),
            random_seed=random_seed,
            idempotency_key=idempotency_key,
            request_payload_hash=request_payload_hash,
            reproducibility_manifest=reproducibility_manifest or {},
        )
        self.runs[run_id] = rec
        return rec, False

    async def complete_run(
        self,
        *,
        run_id: UUID,
        expected_row_count: int,
        actual_row_count: int,
        output_checksum: str,
    ) -> RunRecord:
        upd = self.runs[run_id].model_copy(
            update={
                "status": "completed",
                "expected_row_count": expected_row_count,
                "actual_row_count": actual_row_count,
                "output_checksum": output_checksum,
            }
        )
        self.runs[run_id] = upd
        return upd

    async def fail_run(self, *, run_id: UUID, error_message: str) -> RunRecord:
        upd = self.runs[run_id].model_copy(
            update={"status": "failed", "error_message": error_message}
        )
        self.runs[run_id] = upd
        return upd

    async def get_run(self, run_id: UUID) -> RunRecord:
        if run_id not in self.runs:
            raise AdquantError(ErrorCode.NOT_FOUND, f"Run '{run_id}' not found")
        return self.runs[run_id]

    async def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        return list(reversed(list(self.runs.values())))[:limit]


class _Phase12ChRepo:
    def __init__(self) -> None:
        self.eu_rows: dict[UUID, list[EntityUniverseRow]] = {}
        self.op_rows: dict[UUID, list[OperationalSnapshotRow]] = {}
        self.tel_rows: dict[UUID, list[HourlyTelemetryRow]] = {}
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}
        self.replay_reports: dict[UUID, ReplayReportRow] = {}

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def ping_and_check_migrations(self) -> bool:
        return True

    async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
        self.eu_rows.pop(snapshot_id, None)
        self.op_rows.pop(snapshot_id, None)
        self.tel_rows.pop(snapshot_id, None)

    async def insert_entity_universe(
        self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.eu_rows[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="eu")

    async def insert_operational_snapshots(
        self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.op_rows[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="op")

    async def insert_hourly_telemetry(
        self, snapshot_id: UUID, rows: Sequence[HourlyTelemetryRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.tel_rows[snapshot_id] = r
        return BatchVerificationResult(
            expected_rows=len(r),
            verified_rows=len(r),
            checksum=compute_telemetry_checksum(r),
        )

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        rows = sorted(
            self.eu_rows.get(snapshot_id, []),
            key=lambda e: (str(e.campaign_id), e.search_term),
        )
        return EntityUniverseArrays(
            campaign_ids=[e.campaign_id for e in rows],
            search_terms=[e.search_term for e in rows],
            sku_ids=[e.sku_id for e in rows],
            cluster_ids=[e.cluster_id for e in rows],
            is_thin_data=np.array([e.is_thin_data for e in rows], dtype=bool),
            initial_bid_cents=np.array([e.initial_bid_cents for e in rows], dtype=np.float64),
        )

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        keep = [
            t for t in self.tel_rows.get(snapshot_id, []) if s_utc <= ensure_utc(t.hour_ts) < e_utc
        ]
        return HourlyTelemetryArrays(
            hour_ts=[t.hour_ts for t in keep],
            campaign_ids=[t.campaign_id for t in keep],
            search_terms=[t.search_term for t in keep],
            sku_ids=[t.sku_id for t in keep],
            cluster_ids=[t.cluster_id for t in keep],
            impressions=np.array([t.impressions for t in keep], dtype=np.uint32),
            clicks=np.array([t.clicks for t in keep], dtype=np.uint32),
            orders=np.array([t.orders for t in keep], dtype=np.uint32),
            spend_cents=np.array([t.spend_cents for t in keep], dtype=np.uint64),
            revenue_cents=np.array([t.revenue_cents for t in keep], dtype=np.uint64),
        )

    async def read_operational_snapshots_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> OperationalSnapshotArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        keep = [
            o
            for o in self.op_rows.get(snapshot_id, [])
            if s_utc <= ensure_utc(o.effective_hour_ts) < e_utc
        ]
        return OperationalSnapshotArrays(
            sku_ids=[o.sku_id for o in keep],
            campaign_ids=[o.campaign_id for o in keep],
            effective_hour_ts=[o.effective_hour_ts for o in keep],
            price_cents=np.array([o.price_cents for o in keep], dtype=np.int64),
            cogs_cents=np.array([o.cogs_cents for o in keep], dtype=np.int64),
            fulfillment_fee_cents=np.array(
                [o.fulfillment_fee_cents for o in keep], dtype=np.int64
            ),
            margin_fraction=np.array([o.margin_fraction for o in keep], dtype=np.float64),
            inventory_units=np.array([o.inventory_units for o in keep], dtype=np.uint64),
            avg_daily_sales=np.array([o.avg_daily_sales for o in keep], dtype=np.float64),
            daily_budget_cents=np.array([o.daily_budget_cents for o in keep], dtype=np.uint64),
            campaign_statuses=[o.campaign_status for o in keep],
        )

    async def read_operational_snapshots_at_hour(
        self, snapshot_id: UUID, decision_hour: datetime
    ) -> OperationalSnapshotArrays:
        return await self.read_operational_snapshots_arrays(
            snapshot_id, decision_hour, decision_hour + timedelta(hours=1)
        )

    async def read_prior_run_bids(
        self, run_id: UUID, decision_hour: datetime
    ) -> dict[tuple[UUID, str], float]:
        _ = (run_id, decision_hour)
        return {}

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.decisions[run_id] = r
        return BatchVerificationResult(
            expected_rows=len(r), verified_rows=len(r), checksum=compute_decision_checksum(r)
        )

    async def read_bid_decisions(self, run_id: UUID) -> list[BidDecisionRow]:
        return list(self.decisions.get(run_id, []))

    async def insert_replay_report(self, report: ReplayReportRow) -> None:
        self.replay_reports[report.comparison_run_id] = report

    async def read_replay_report(self, comparison_run_id: UUID) -> ReplayReportRow | None:
        return self.replay_reports.get(comparison_run_id)

    async def campaign_exists_in_snapshot(self, snapshot_id: UUID, campaign_id: UUID) -> bool:
        return campaign_id in {e.campaign_id for e in self.eu_rows.get(snapshot_id, [])}

    async def read_campaign_hourly_financials(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlyFinancialRow]:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        margin = 0.40
        for op in self.op_rows.get(snapshot_id, []):
            if op.campaign_id == campaign_id:
                margin = float(op.margin_fraction)
                break
        agg: dict[tuple[datetime, str], list[int]] = {}
        for t in self.tel_rows.get(snapshot_id, []):
            hr = ensure_utc(t.hour_ts)
            if t.campaign_id == campaign_id and s_utc <= hr < e_utc:
                acc = agg.setdefault((hr, t.sku_id), [0, 0, 0, 0, 0])
                acc[0] += int(t.impressions)
                acc[1] += int(t.clicks)
                acc[2] += int(t.orders)
                acc[3] += int(t.spend_cents)
                acc[4] += int(t.revenue_cents)
        return [
            CampaignHourlyFinancialRow(
                hour_ts=hr,
                sku_id=sku,
                impressions=v[0],
                clicks=v[1],
                orders=v[2],
                spend_cents=v[3],
                revenue_cents=v[4],
                historical_margin_fraction=margin,
            )
            for (hr, sku), v in sorted(agg.items())
        ]

    async def read_campaign_hourly_spend_and_clicks(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> list[CampaignHourlySpendRow]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return []

    async def read_campaign_hourly_decision_reasons(
        self, snapshot_id: UUID, campaign_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> dict[datetime, list[str]]:
        _ = (snapshot_id, campaign_id, start_ts, end_ts)
        return {}

    async def query_bid_decisions_for_attribution(self, **kwargs: Any) -> list[BidDecisionRow]:
        _ = kwargs
        return []


def _seed_pg_ch_tiny() -> tuple[SnapshotRecord, _Phase12PgRepo, _Phase12ChRepo, UUID]:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    profile = get_profile("tiny")
    pg = _Phase12PgRepo()
    ch = _Phase12ChRepo()
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=profile.warmup_start_ts,
        eval_start_ts=profile.eval_start_ts,
        eval_end_ts=profile.eval_end_ts,
        attribution_cutoff_ts=profile.eval_end_ts,
        entity_count=len(artifacts.plan.entity_rows),
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    pg.snapshots[snap.snapshot_id] = snap
    ch.eu_rows[snap.snapshot_id] = list(artifacts.plan.entity_rows)
    ch.op_rows[snap.snapshot_id] = list(artifacts.operational_rows)
    ch.tel_rows[snap.snapshot_id] = list(artifacts.telemetry_rows)
    cid = artifacts.plan.entity_rows[0].campaign_id
    return snap, pg, ch, cid


def _build_provider_mock_transport(
    *,
    provider: ProviderName,
    campaign_id: str,
    snapshot_id: str,
    mode: str = "valid_tool_flow",
) -> httpx.MockTransport:
    """Return a deterministic MockTransport simulating Gemini, OpenAI, Claude, or Grok."""
    turn = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        req_body = json.loads(request.content.decode("utf-8"))

        if mode == "unauthorized_probe":
            return httpx.Response(
                401,
                request=request,
                json={"error": {"message": f"Invalid secret key for request {request.headers!r}"}},
            )

        if turn == 1:
            args = {
                "campaign_id": campaign_id,
                "start_date": "2026-06-01",
                "end_date": "2026-06-07",
                "snapshot_id": snapshot_id,
            }
            if provider == "gemini":
                assert "x-goog-api-key" in request.headers
                assert "key=" not in str(request.url)
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "name": "get_campaign_profitability",
                                                "args": args,
                                            }
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            if provider == "anthropic":
                assert "x-api-key" in request.headers
                assert "tools" in req_body
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "get_campaign_profitability",
                                "input": args,
                            }
                        ]
                    },
                )
            # OpenAI and Grok share OpenAI-compatible chat completions structure.
            assert request.headers.get("authorization", "").startswith("Bearer ")
            if provider == "grok":
                assert str(request.url) == "https://api.x.ai/v1/chat/completions"
            else:
                assert str(request.url) == "https://api.openai.com/v1/chat/completions"
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_campaign_profitability",
                                            "arguments": json.dumps(args),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        # Turn 2: produce final text (either clean citation, ungrounded $, or hallucinated TACOS)
        if mode == "hallucinated_dollar":
            final_text = f"Campaign {campaign_id} generated $999999.99 net profit."
        elif mode == "hallucinated_tacos":
            final_text = f"Campaign {campaign_id} has TACOS = 18.4% based on store sales."
        else:
            final_text = (
                f"Profitability verified for campaign {campaign_id}. "
                "TACOS is unavailable (tacos_status=unavailable)."
            )

        if provider == "gemini":
            return httpx.Response(
                200,
                request=request,
                json={
                    "candidates": [{"content": {"role": "model", "parts": [{"text": final_text}]}}]
                },
            )
        if provider == "anthropic":
            return httpx.Response(
                200,
                request=request,
                json={"content": [{"type": "text", "text": final_text}]},
            )
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"role": "assistant", "content": final_text}}]},
        )

    return httpx.MockTransport(_handler)


@pytest.mark.parametrize(
    ("provider", "model", "secret_val"),
    [
        ("gemini", "gemini-2.5-flash", "AIzaSyPhase12SecretKeyValue9999"),
        ("openai", "gpt-4.1", "sk-proj-phase12secretvalue8888"),
        ("anthropic", "claude-sonnet-4-5", "sk-ant-phase12secretvalue7777"),
        ("grok", "grok-3-mini", "xai-phase12secretvalue6666"),
    ],
)
@pytest.mark.asyncio
async def test_byok_multi_provider_tool_calling_and_grounding_gate(
    provider: ProviderName,
    model: str,
    secret_val: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert model in PROVIDER_MODELS[provider]
    snap, pg, ch, cid = _seed_pg_ch_tiny()
    caplog.set_level(logging.DEBUG)

    # 1. Valid multi-turn MCP tool execution
    ok_transport = _build_provider_mock_transport(
        provider=provider,
        campaign_id=str(cid),
        snapshot_id=str(snap.snapshot_id),
        mode="valid_tool_flow",
    )
    res_ok = await investigate_question(
        AgentAskRequest(
            question="What is campaign profitability?",
            campaign_id=str(cid),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(snap.snapshot_id),
            llm_provider=provider,
            llm_model=model,
            llm_api_key=SecretStr(secret_val),
        ),
        settings=Settings(mode="local"),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        http_transport=ok_transport,
    )
    assert res_ok.execution_mode == "llm"
    assert res_ok.provider == provider
    assert res_ok.model == model
    assert res_ok.grounding_gate_triggered is False
    assert [t.tool_name for t in res_ok.tool_traces] == ["get_campaign_profitability"]

    # 2. Ungrounded dollar figure is caught and replaced by deterministic MCP summary
    bad_dollar_transport = _build_provider_mock_transport(
        provider=provider,
        campaign_id=str(cid),
        snapshot_id=str(snap.snapshot_id),
        mode="hallucinated_dollar",
    )
    res_dollar = await investigate_question(
        AgentAskRequest(
            question="What is campaign profitability?",
            campaign_id=str(cid),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(snap.snapshot_id),
            llm_provider=provider,
            llm_model=model,
            llm_api_key=SecretStr(secret_val),
        ),
        settings=Settings(mode="local"),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        http_transport=bad_dollar_transport,
    )
    assert res_dollar.grounding_gate_triggered is True
    assert "$999999.99" not in res_dollar.answer
    assert "grounding_gate_replaced_ungrounded_llm_output" in res_dollar.refusal_or_limitation_flags

    # 3. Hallucinated TACOS figure is caught and replaced across all 4 providers
    bad_tacos_transport = _build_provider_mock_transport(
        provider=provider,
        campaign_id=str(cid),
        snapshot_id=str(snap.snapshot_id),
        mode="hallucinated_tacos",
    )
    res_tacos = await investigate_question(
        AgentAskRequest(
            question="What is campaign profitability?",
            campaign_id=str(cid),
            start_date="2026-06-01",
            end_date="2026-06-07",
            snapshot_id=str(snap.snapshot_id),
            llm_provider=provider,
            llm_model=model,
            llm_api_key=SecretStr(secret_val),
        ),
        settings=Settings(mode="local"),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        http_transport=bad_tacos_transport,
    )
    assert res_tacos.grounding_gate_triggered is True
    assert "18.4%" not in res_tacos.answer
    assert "grounding_gate_replaced_ungrounded_llm_output" in res_tacos.refusal_or_limitation_flags

    # 4. Probe rejection sanitizes secret and never echoes raw key in payload or logs
    err_transport = _build_provider_mock_transport(
        provider=provider,
        campaign_id=str(cid),
        snapshot_id=str(snap.snapshot_id),
        mode="unauthorized_probe",
    )
    probe_bad = await verify_provider_key(
        provider=provider,
        model=model,
        api_key=secret_val,
        transport=err_transport,
    )
    assert probe_bad.valid is False
    assert probe_bad.error_code == ErrorCode.UNAUTHORIZED.value
    assert secret_val not in probe_bad.model_dump_json()
    assert secret_val not in caplog.text
    assert not pg.runs


@pytest.mark.asyncio
async def test_verify_key_endpoint_deterministic_headers_and_key_hygiene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pg = _Phase12PgRepo()
    ch = _Phase12ChRepo()
    snap, pg, ch, cid = _seed_pg_ch_tiny()
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]

    # Mock outbound httpx.AsyncClient.post to avoid network I/O during REST verify-key & header ask
    captured_headers: dict[str, str] = {}
    turn = 0

    async def _fake_post(_self: Any, url: str, **kwargs: Any) -> httpx.Response:
        nonlocal turn
        turn += 1
        hdrs = dict(kwargs.get("headers") or {})
        captured_headers.update({k.lower(): v for k, v in hdrs.items()})
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=req,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                f"Checked profitability for {cid}. tacos_status=unavailable."
                            ),
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    with TestClient(app) as client:
        # 1. Offline deterministic mode needs zero key
        r_det = client.post(
            "/v1/agent/verify-key",
            json={"provider": "deterministic", "model": "deterministic-v1"},
        )
        assert r_det.status_code == 200
        d_det = r_det.json()
        assert d_det["valid"] is True
        assert d_det["execution_mode"] == "deterministic_planner"
        assert set(d_det["providers_catalog"]) >= {"gemini", "openai", "anthropic", "grok"}

        # 2. Invalid model pairing returns structured 422 INVALID_INPUT
        r_bad_model = client.post(
            "/v1/agent/verify-key",
            json={"provider": "grok", "model": "gpt-4.1", "api_key": "xai-testsecret999"},
        )
        assert r_bad_model.status_code == 422
        assert r_bad_model.json()["error"]["code"] == "INVALID_INPUT"
        assert "xai-testsecret999" not in r_bad_model.text

        # 3. Valid Grok 1-token probe succeeds and never echoes key
        r_grok = client.post(
            "/v1/agent/verify-key",
            json={
                "provider": "grok",
                "model": DEFAULT_PROVIDER_MODEL["grok"],
                "api_key": "xai-headersecret123",
            },
        )
        assert r_grok.status_code == 200
        assert r_grok.json()["valid"] is True
        assert "xai-headersecret123" not in r_grok.text

        # 4. Per-request headers X-LLM-Provider / X-LLM-Model / X-LLM-API-Key flow to adapter
        r_ask = client.post(
            "/v1/agent/ask",
            headers={
                "X-LLM-Provider": "grok",
                "X-LLM-Model": "grok-3",
                "X-LLM-API-Key": "xai-perrequestsecret456",
            },
            json={
                "question": "What is campaign profitability?",
                "campaign_id": str(cid),
                "snapshot_id": str(snap.snapshot_id),
            },
        )
        assert r_ask.status_code == 200
        ask_body = r_ask.json()
        assert ask_body["provider"] == "grok"
        assert ask_body["model"] == "grok-3"
        assert "xai-perrequestsecret456" not in r_ask.text
        assert captured_headers.get("authorization") == "Bearer xai-perrequestsecret456"
        assert not pg.runs


def _csv_bytes_to_xlsx(csv_bytes: bytes, title: str) -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = title
    for row in csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))):
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_two_stage_chat_upload_mcp_inspect_and_confirm_run() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    report_bytes = (repo_root / "examples" / "amazon_search_term_report.csv").read_bytes()
    econ_bytes = (repo_root / "examples" / "sku_unit_economics.csv").read_bytes()
    report_xlsx = _csv_bytes_to_xlsx(report_bytes, "Sponsored Products Search Term")

    pg = _Phase12PgRepo()
    ch = _Phase12ChRepo()

    # 1. Verify read-only MCP tool `inspect_uploaded_report` directly
    mcp_srv = create_mcp_server(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]
    async with Client(mcp_srv) as mcp_client:
        tools = {t.name for t in await mcp_client.list_tools()}
        assert "inspect_uploaded_report" in tools
        inspect_res = await mcp_client.call_tool(
            "inspect_uploaded_report",
            {
                "report_b64": base64.b64encode(report_xlsx).decode("ascii"),
                "report_filename": "seller_report.xlsx",
            },
        )
        payload = json.loads(inspect_res.content[0].text)
        assert payload["detected_format"] == "xlsx"
        assert payload["needs_economics_confirmation"] is True
        assert payload["ready_to_execute"] is False
        assert payload["distinct_campaigns"] == 4
        assert float(payload["proposed_defaults"]["default_price"]) > 0
        # Zero DB writes happened during MCP inspection
        assert len(pg.snapshots) == 0
        assert len(pg.runs) == 0

    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]
    with TestClient(app) as client:
        # 2. Web UI renders Phase 12 BYOK Onboarding Gate + DeepSeek-style Chat Workspace
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "sessionStorage" in r_ui.text
        assert "Continue in Offline Deterministic Mode" in r_ui.text
        assert "Confirm &amp; Run Engine" in r_ui.text

        # 3. Stage 1: POST /v1/ingest/inspect without economics returns confirmation card
        r_insp_no_econ = client.post(
            "/v1/ingest/inspect",
            files={"report_file": ("seller_report.xlsx", report_xlsx, "application/octet-stream")},
        )
        assert r_insp_no_econ.status_code == 200
        insp_body = r_insp_no_econ.json()
        assert insp_body["detected_format"] == "xlsx"
        assert insp_body["needs_economics_confirmation"] is True
        assert insp_body["ready_to_execute"] is False
        assert len(pg.snapshots) == 0

        # 4. Stage 1 with aligned economics returns ready_to_execute=True
        r_insp_with_econ = client.post(
            "/v1/ingest/inspect",
            files={
                "report_file": ("amazon_search_term_report.csv", report_bytes, "text/csv"),
                "economics_file": ("sku_unit_economics.csv", econ_bytes, "text/csv"),
            },
        )
        assert r_insp_with_econ.status_code == 200
        assert r_insp_with_econ.json()["ready_to_execute"] is True
        assert r_insp_with_econ.json()["economics_aligned"] is True
        assert len(pg.snapshots) == 0

        # 5. Stage 2: POST /v1/ingest/confirm-and-run seals + runs v1 vs v2 + returns bulksheet URLs
        r_confirm = client.post(
            "/v1/ingest/confirm-and-run",
            files={"report_file": ("seller_report.xlsx", report_xlsx, "application/octet-stream")},
            data={
                "snapshot_name": "chat-confirmed-xlsx",
                "default_price": "59.99",
                "default_margin_pct": "42.5",
                "default_inventory_units": "2",  # intentionally trigger emergency throttle
                "default_daily_budget": "150.00",
            },
        )
        assert r_confirm.status_code == 200
        conf = r_confirm.json()
        assert conf["snapshot"]["status"] == "sealed"
        assert conf["dry_run"]["projection_status"] == "unavailable"
        impact = conf["dry_run"]["observational_guardrail_impact"]
        assert impact["emergency_inventory_entity_hours"] > 0

        # 6. Download both .csv and .xlsx bulksheets from returned URLs
        r_csv = client.get(conf["bulksheet_csv_url"])
        assert r_csv.status_code == 200
        csv_rows = list(csv.DictReader(io.StringIO(r_csv.text)))
        assert tuple(csv_rows[0].keys()) == BULKSHEET_COLUMNS
        assert len(csv_rows) == conf["snapshot"]["entity_count"]

        r_xlsx = client.get(conf["bulksheet_xlsx_url"])
        assert r_xlsx.status_code == 200
        wb = load_workbook(io.BytesIO(r_xlsx.content))
        ws = wb.active
        assert ws is not None
        assert ws.max_row == 1 + len(csv_rows)
        wb.close()
