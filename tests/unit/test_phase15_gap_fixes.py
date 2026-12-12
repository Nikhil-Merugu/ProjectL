from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from pydantic import SecretStr

from adquant.agent.investigator import (
    _verify_and_extract_answer_citations,
    investigate_question,
)
from adquant.agent.models import AgentAskRequest, ToolInvocationTrace
from adquant.agent.providers import build_gemini_request, parse_openai_compat_response
from adquant.agent.schema_mapper import _extract_json_object_text
from adquant.api.main import create_app
from adquant.config import Settings
from adquant.db.local_session import LocalSessionStore, clear_local_session_cache
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.tabular_reader import parse_date_value
from adquant.mcp.server import create_mcp_server


def _assert_no_disallowed_gemini_schema_keys(node: Any) -> None:
    if isinstance(node, dict):
        disallowed = (
            "anyOf",
            "oneOf",
            "allOf",
            "default",
            "$defs",
            "$ref",
            "additionalProperties",
        )
        for forbidden in disallowed:
            assert forbidden not in node, (
                f"Gemini schema contains forbidden key {forbidden!r}: {node}"
            )
        for val in node.values():
            _assert_no_disallowed_gemini_schema_keys(val)
    elif isinstance(node, list):
        for item in node:
            _assert_no_disallowed_gemini_schema_keys(item)


@pytest.mark.asyncio
async def test_gemini_tool_schema_strips_anyof_and_defaults() -> None:
    cfg = Settings(mode="local", storage_backend="session", session_file=":memory:")
    mcp_srv = create_mcp_server(cfg)
    async with Client(mcp_srv) as client:
        tools = await client.list_tools()

    _url, _hdrs, body = build_gemini_request(
        model="gemini-2.5-flash",
        api_key="AIzaDummyTestKey123456",
        contents=[{"role": "user", "parts": [{"text": "hello"}]}],
        mcp_tools=tools,
    )
    decls = body["tools"][0]["functionDeclarations"]
    assert len(decls) == 7
    for decl in decls:
        _assert_no_disallowed_gemini_schema_keys(decl["parameters"])
    prof_decl = next(d for d in decls if d["name"] == "get_campaign_profitability")
    assert prof_decl["parameters"]["properties"]["start_date"]["nullable"] is True
    assert prof_decl["parameters"]["properties"]["start_date"]["type"] == "string"


def test_deterministic_mode_resolves_snapshot_dates_and_replaces_snapshot_cleanly(
    tmp_path: Path,
) -> None:
    clear_local_session_cache()
    sess_file = tmp_path / "gap_session.json"
    cfg = Settings(
        mode="local",
        storage_backend="session",
        session_file=str(sess_file),
    )

    with TestClient(create_app(cfg)) as client:
        # 1. Run confirm-and-run twice with bundled examples (tests LocalSession cascade delete)
        r1 = client.post(
            "/v1/ingest/confirm-and-run",
            json={"use_bundled_examples": True, "snapshot_name": "gap-test", "replace": True},
        )
        assert r1.status_code == 200
        r2 = client.post(
            "/v1/ingest/confirm-and-run",
            json={"use_bundled_examples": True, "snapshot_name": "gap-test", "replace": True},
        )
        assert r2.status_code == 200
        data = r2.json()
        snap_id = data["snapshot"]["snapshot_id"]
        cid = next(iter(data["snapshot"]["campaign_names"].keys()))

        # 2. Ask profitability in deterministic mode WITHOUT start_date / end_date
        r_prof = client.post(
            "/v1/agent/ask",
            json={
                "question": "What is campaign profitability and ACOS?",
                "campaign_id": cid,
                "snapshot_id": snap_id,
                "llm_provider": "deterministic",
            },
        )
        assert r_prof.status_code == 200
        prof_body = r_prof.json()
        assert prof_body["error_code"] is None
        assert [t["tool_name"] for t in prof_body["tool_traces"]] == ["get_campaign_profitability"]
        assert prof_body["tool_traces"][0]["status"] == "ok"
        assert "defaulted_to_snapshot_time_window" in prof_body["refusal_or_limitation_flags"]

        # 3. Ask spend anomalies in deterministic mode WITHOUT start_date / end_date
        r_anom = client.post(
            "/v1/agent/ask",
            json={
                "question": "Why did spend spike on this campaign?",
                "campaign_id": cid,
                "snapshot_id": snap_id,
                "llm_provider": "deterministic",
            },
        )
        assert r_anom.status_code == 200
        anom_body = r_anom.json()
        assert anom_body["error_code"] is None
        assert [t["tool_name"] for t in anom_body["tool_traces"]] == ["detect_spend_anomalies"]
        assert anom_body["tool_traces"][0]["status"] == "ok"

        # 4. Dates written inline in question are extracted and honored
        r_inline_dates = client.post(
            "/v1/agent/ask",
            json={
                "question": "What is profit between 2026-05-05 and 2026-05-10?",
                "campaign_id": cid,
                "snapshot_id": snap_id,
                "llm_provider": "deterministic",
            },
        )
        assert r_inline_dates.status_code == 200
        args = r_inline_dates.json()["tool_traces"][0]["arguments"]
        assert args["start_date"] == "2026-05-05"
        assert args["end_date"] == "2026-05-10"

        # 5. Multi-intent: profitability + anomalies together runs both tools
        r_both = client.post(
            "/v1/agent/ask",
            json={
                "question": "What is campaign profit and are there any spend anomalies?",
                "campaign_id": cid,
                "snapshot_id": snap_id,
                "llm_provider": "deterministic",
            },
        )
        assert r_both.status_code == 200
        tools_used = [t["tool_name"] for t in r_both.json()["tool_traces"]]
        assert "detect_spend_anomalies" in tools_used
        assert "get_campaign_profitability" in tools_used

        # 6. Load Demo includes campaign_names in manifest_json for UI dropdowns
        r_demo = client.post("/v1/ingest/demo")
        assert r_demo.status_code == 200
        snaps = client.get("/v1/snapshots").json()
        demo_snap = next(s for s in snaps if s["snapshot_id"] == r_demo.json()["snapshot_id"])
        assert len(demo_snap["manifest_json"].get("campaign_names", {})) > 0

        # 7. Invalid multipart numeric field returns 422 INVALID_INPUT instead of 503
        r_bad_num = client.post(
            "/v1/ingest/upload",
            data={"use_bundled_examples": "true", "default_price": "not-a-number"},
            files={"report_file": ("r.csv", b"a,b\n1,2\n", "text/csv")},
        )
        assert r_bad_num.status_code == 422
        assert r_bad_num.json()["error"]["code"] == "INVALID_INPUT"


def test_grounding_gate_blocks_cents_confusion_and_allows_rounded_pcts() -> None:
    traces = [
        ToolInvocationTrace(
            step_index=0,
            tool_name="get_campaign_profitability",
            status="ok",
            raw_payload={"spend_cents": 945, "acos": "0.184231"},
            duration_ms=1.0,
        ),
        ToolInvocationTrace(
            step_index=1,
            tool_name="compare_policy_dry_run",
            status="ok",
            raw_payload={
                "observational_guardrail_impact": {"mean_bid_change_pct": -4.1234},
            },
            duration_ms=1.0,
        ),
    ]
    # $945.00 is raw cents confused as dollars -> must fail grounding
    ok_bad, _, _ = _verify_and_extract_answer_citations("Spend was $945.00.", traces)
    assert ok_bad is False

    # $9.45 + rounded 18.42% + rounded -4.12% -> must pass grounding
    ok_good, dollars, _ = _verify_and_extract_answer_citations(
        "Spend was $9.45 with ACOS 18.42% and mean bid shift -4.12%.", traces
    )
    assert ok_good is True
    assert dollars == ["$9.45"]


@pytest.mark.asyncio
async def test_unauthorized_llm_key_does_not_silently_fallback_to_deterministic() -> None:
    def _unauth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, request=request, json={"error": {"message": "Invalid API key"}})

    with pytest.raises(AdquantError) as exc:
        await investigate_question(
            AgentAskRequest(
                question="What is campaign profitability?",
                llm_provider="openai",
                llm_model="gpt-4.1",
                llm_api_key=SecretStr("sk-invalid-test-key"),
            ),
            settings=Settings(mode="local", storage_backend="session", session_file=":memory:"),
            http_transport=httpx.MockTransport(_unauth_handler),
        )
    assert exc.value.code == ErrorCode.UNAUTHORIZED


def test_parse_openai_malformed_tool_args_and_schema_mapper_prose_json() -> None:
    with pytest.raises(AdquantError) as exc:
        parse_openai_compat_response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "foo", "arguments": "{bad-json"}}
                            ],
                        }
                    }
                ]
            }
        )
    assert exc.value.code == ErrorCode.DEPENDENCY_UNAVAILABLE

    extracted = _extract_json_object_text(
        'Here is the mapping:\n```json\n{"detected_language": "de"}\n```\nDone.'
    )
    assert json.loads(extracted) == {"detected_language": "de"}


def test_tabular_date_formats_and_lazy_local_session_load(tmp_path: Path) -> None:
    assert parse_date_value("15/05/2026", field_name="Date", row_num=2).isoformat() == "2026-05-15"
    assert parse_date_value("20260515", field_name="Date", row_num=2).isoformat() == "2026-05-15"
    assert parse_date_value("46157", field_name="Date", row_num=2).isoformat() == "2026-05-15"

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{not-valid-json", encoding="utf-8")
    store = LocalSessionStore(session_path=corrupt_file)
    # Lazy load: __init__ does not read from disk
    assert store._loaded is False
    # Calling ensure_loaded recovers cleanly from corrupt JSON instead of crashing startup
    store.ensure_loaded()
    assert store._loaded is True
    assert store.snapshots == {}


def test_frontend_safe_json_and_audit_drawer_fields() -> None:
    static_dir = Path(__file__).resolve().parents[2] / "src" / "adquant" / "api" / "static"
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")

    assert "async function parseJsonResponse" in app_js
    for unsafe_call in ("resp.json()", "res.json()", "pRes.json()", "aRes.json()"):
        assert unsafe_call not in app_js

    for field in (
        "prior_alpha0",
        "prior_beta0",
        "inventory_before_cents",
        "inventory_after_cents",
        "budget_before_cents",
        "budget_after_cents",
        "delta_before_cents",
        "delta_after_cents",
        "bounds_before_cents",
        "bounds_after_cents",
    ):
        assert field in index_html
