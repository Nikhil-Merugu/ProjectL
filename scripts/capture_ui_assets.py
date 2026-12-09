from __future__ import annotations

import asyncio
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from tests.unit.test_phase11_productization import _FakeChRepo, _FakePgRepo

from adquant.api.main import create_app
from adquant.config import Settings


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _svg_open() -> list[str]:
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="360" '
        'viewBox="0 0 880 360" role="img">',
        '  <rect width="880" height="360" rx="14" fill="#0f172a" '
        'stroke="#334155" stroke-width="1.5"/>',
        '  <rect width="880" height="44" rx="14" fill="#1e293b"/>',
        '  <circle cx="24" cy="22" r="6" fill="#ef4444"/>',
        '  <circle cx="44" cy="22" r="6" fill="#f59e0b"/>',
        '  <circle cx="64" cy="22" r="6" fill="#10b981"/>',
    ]


def _rect(x: int, y: int, w: int, h: int, fill: str, stroke: str, rx: int = 8) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}"/>'
    )


def _txt(
    x: int,
    y: int,
    body: str,
    *,
    fill: str = "#e2e8f0",
    font: str = "monospace",
    size: int = 12,
    bold: bool = False,
) -> str:
    w_attr = ' font-weight="bold"' if bold else ""
    return (
        f'  <text x="{x}" y="{y}" fill="{fill}" '
        f'font-family="{font}" font-size="{size}"{w_attr}>{body}</text>'
    )


def _kpi_card(
    x: int,
    w: int,
    label: str,
    value: object,
    *,
    val_color: str = "#f8fafc",
    stroke: str = "#334155",
) -> list[str]:
    return [
        _rect(x, 66, w, 74, "#020617", stroke),
        _txt(x + 16, 92, label, fill="#94a3b8", font="sans-serif", size=12),
        _txt(x + 16, 122, _esc(value), fill=val_color, size=24, bold=True),
    ]


def _render_csv_upload_svg(ingest: dict[str, object]) -> str:
    sid = _esc(str(ingest["snapshot_id"])[:24] + "...")
    chk = _esc(str(ingest["checksum"])[:28] + "...")
    lines = _svg_open()
    lines.append(
        _txt(
            90,
            27,
            "adquant UI — 1. Dataset &amp; CSV Uploader (Bundled 34-Day Coffee Roaster)",
            size=14,
            bold=True,
        )
    )
    lines.extend(_kpi_card(28, 190, "SKUs", ingest["sku_count"]))
    lines.extend(_kpi_card(234, 190, "Campaigns", ingest["campaign_count"]))
    lines.extend(
        _kpi_card(440, 190, "Entities Sealed", ingest["entity_count"], val_color="#34d399")
    )
    lines.extend(
        _kpi_card(
            646,
            206,
            "Thin-Data (&lt;10 clicks)",
            ingest["thin_entity_count"],
            val_color="#fbbf24",
        )
    )
    lines.append(_rect(28, 160, 824, 174, "#020617", "#1e293b"))
    lines.append(_txt(44, 190, f"snapshot_id : {sid}", size=13))
    lines.append(
        _txt(
            44,
            216,
            f"eval_window : {_esc(ingest['eval_start_ts'])} .. {_esc(ingest['eval_end_ts'])}",
            fill="#38bdf8",
            size=13,
        )
    )
    tel_cnt = ingest["telemetry_row_count"]
    lines.append(_txt(44, 242, f"telemetry   : {tel_cnt} sparse UTC hour rows", size=13))
    lines.append(_txt(44, 268, f"checksum    : {chk}", fill="#34d399", size=13))
    lines.append(_rect(44, 288, 190, 30, "#10b981", "#10b981", rx=6))
    lines.append(
        _txt(62, 308, "Status: SEALED Ready", fill="#ffffff", font="sans-serif", bold=True)
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _render_policy_diff_svg(dry: dict[str, object]) -> str:
    impact = dry.get("observational_guardrail_impact") or {}
    if not isinstance(impact, dict):
        impact = {}
    em_spend = float(impact.get("emergency_inventory_observed_spend_cents", 0)) / 100.0
    zc_spend = float(impact.get("zero_conv_high_click_observed_spend_cents", 0)) / 100.0
    summary = dry.get("bid_delta_summary") or {}
    if not isinstance(summary, dict):
        summary = {}
    mean_d = float(summary.get("mean_delta_cents", 0.0))
    cand_hist = dry.get("candidate_reason_histogram") or {}
    if not isinstance(cand_hist, dict):
        cand_hist = {}

    lines = _svg_open()
    lines.append(
        _txt(
            90,
            27,
            "adquant UI — 3. Policy Replay Comparison (v1 Baseline vs v2 Candidate)",
            size=14,
            bold=True,
        )
    )
    lines.append(_rect(28, 60, 824, 32, "#451a03", "#f59e0b", rx=6))
    lines.append(
        _txt(
            42,
            81,
            "projection_status: unavailable — Observational replay has no counterfactual model",
            fill="#fde68a",
        )
    )
    lines.append(_rect(28, 106, 260, 78, "#020617", "#334155"))
    lines.append(_txt(44, 130, "Changed Decisions / Mean Delta", fill="#94a3b8", font="sans-serif"))
    lines.append(
        _txt(
            44,
            164,
            f"{dry['changed_decision_count']} / {dry['decision_count']} ({mean_d:+.1f}c)",
            fill="#f8fafc",
            size=19,
            bold=True,
        )
    )
    lines.append(_rect(304, 106, 268, 78, "#020617", "#f43f5e"))
    lines.append(
        _txt(320, 130, "Emergency Inventory (&lt;3d) Spend", fill="#fda4af", font="sans-serif")
    )
    lines.append(_txt(320, 164, f"${em_spend:,.2f}", fill="#fb7185", size=22, bold=True))
    lines.append(_rect(588, 106, 264, 78, "#020617", "#10b981"))
    lines.append(
        _txt(604, 130, "Lowered 0-Conv (&ge;10 Clicks) Spend", fill="#6ee7b7", font="sans-serif")
    )
    lines.append(_txt(604, 164, f"${zc_spend:,.2f}", fill="#34d399", size=22, bold=True))
    lines.append(_rect(28, 200, 824, 136, "#020617", "#1e293b"))
    lines.append(
        _txt(
            44,
            226,
            "Candidate (v2) Guardrail Histogram:",
            fill="#cbd5e1",
            font="sans-serif",
            size=13,
            bold=True,
        )
    )
    y = 252
    for idx, (reason, count) in enumerate(sorted(cand_hist.items())[:4]):
        bar_w = max(12, min(420, int(count) * 2))
        lines.append(_txt(44, y + idx * 22, _esc(reason), fill="#94a3b8"))
        lines.append(_rect(270, y + idx * 22 - 11, bar_w, 12, "#6366f1", "#6366f1", rx=3))
        lines.append(_txt(280 + bar_w, y + idx * 22, str(count)))
    lines.append("</svg>")
    return "\n".join(lines)


def _render_guardrail_trace_svg(decisions: list[dict[str, object]]) -> str:
    row = next(
        (d for d in decisions if d.get("primary_reason") == "INVENTORY_THROTTLE"),
        decisions[0],
    )
    inv_b = float(str(row["inventory_before_cents"])) / 100.0
    inv_a = float(str(row["inventory_after_cents"])) / 100.0
    bud_b = float(str(row["budget_before_cents"])) / 100.0
    bud_a = float(str(row["budget_after_cents"])) / 100.0
    del_b = float(str(row["delta_before_cents"])) / 100.0
    del_a = float(str(row["delta_after_cents"])) / 100.0
    prev_d = float(str(row["previous_bid_cents"])) / 100.0
    fin = int(str(row["final_bid_cents"])) / 100.0
    raw_bypass = row.get("bypassed_constraints") or []
    bypass = _esc(
        ",".join(str(x) for x in raw_bypass)
        if isinstance(raw_bypass, list) and raw_bypass
        else "NONE"
    )

    lines = _svg_open()
    lines.append(
        _txt(
            90,
            27,
            "adquant UI — 2. Guardrail Stage Inspector &amp; Bulksheet Export",
            size=14,
            bold=True,
        )
    )
    lines.append(
        _txt(
            28,
            76,
            f"{_esc(row['search_term'])} ({_esc(row['sku_id'])})",
            fill="#f8fafc",
            size=15,
            bold=True,
        )
    )
    reason_line = (
        f"primary_reason={_esc(row['primary_reason'])} | "
        f"bypassed={bypass} | prior={_esc(row['prior_source'])}"
    )
    lines.append(_txt(28, 100, reason_line, fill="#94a3b8"))
    stages = [
        (28, "1. Inventory Stage", f"${inv_b:.2f} -&gt; ${inv_a:.2f}", "#f43f5e", "#fda4af"),
        (238, "2. Budget Breaker", f"${bud_b:.2f} -&gt; ${bud_a:.2f}", "#334155", "#94a3b8"),
        (448, "3. Delta Cap (Bypassed)", f"${del_b:.2f} -&gt; ${del_a:.2f}", "#f59e0b", "#fde68a"),
        (658, "4. Final Rounded Bid", f"${fin:.2f}", "#10b981", "#6ee7b7"),
    ]
    for sx, slabel, sval, sstroke, stext in stages:
        lines.append(_rect(sx, 120, 194, 90, "#020617", sstroke))
        lines.append(_txt(sx + 14, 145, slabel, fill=stext, font="sans-serif"))
        val_fill = "#34d399" if sstroke == "#10b981" else "#f8fafc"
        lines.append(_txt(sx + 14, 182, sval, fill=val_fill, size=17, bold=True))

    lines.append(_rect(28, 232, 824, 98, "#020617", "#1e293b"))
    lines.append(_txt(44, 260, "Seller Central Bulksheet CSV Row:", fill="#cbd5e1"))
    bulk_row = (
        f"Sponsored Products,Customer Search Term,Update,SP - Espresso Grinder Pro,"
        f"{_esc(row['search_term'])},${prev_d:.2f},${fin:.2f},{_esc(row['primary_reason'])}"
    )
    lines.append(_txt(44, 286, bulk_row[:102], fill="#38bdf8"))
    lines.append("</svg>")
    return "\n".join(lines)


def _render_ask_clara_svg(agent_resp: dict[str, object]) -> str:
    tools = agent_resp.get("tool_traces") or []
    tool_label = ", ".join(
        f"#{t.get('step_index')} {t.get('tool_name')}[{t.get('status')}]"
        for t in tools
        if isinstance(t, dict)
    )
    ans_lines = str(agent_resp.get("answer") or "").splitlines()[:7]

    lines = _svg_open()
    lines.append(
        _txt(90, 27, "adquant UI — 4. Ask Clara (Read-Only MCP Provenance)", size=14, bold=True)
    )
    lines.append(_rect(28, 60, 824, 44, "#1e1b4b", "#6366f1"))
    lines.append(
        _txt(
            44,
            87,
            f"Prompt: {_esc(agent_resp['question'])}",
            fill="#e0e7ff",
            font="sans-serif",
            size=13,
        )
    )
    lines.append(_rect(28, 116, 824, 32, "#064e3b", "#10b981", rx=6))
    lines.append(
        _txt(
            44,
            137,
            f"MCP Provenance: provider={_esc(agent_resp['provider'])} | tools={_esc(tool_label)}",
            fill="#a7f3d0",
        )
    )
    lines.append(_rect(28, 160, 824, 174, "#020617", "#334155"))
    for idx, line in enumerate(ans_lines):
        lines.append(_txt(44, 186 + idx * 21, _esc(line[:102]), size=11))
    lines.append("</svg>")
    return "\n".join(lines)


async def _generate_assets() -> None:
    pg = _FakePgRepo()
    ch = _FakeChRepo()
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]

    with TestClient(app) as client:
        ingest = client.post("/v1/ingest/csv", json={"use_examples": True}).json()
        dry = client.post(
            "/v1/dry-run",
            json={
                "baseline_policy_version": "v1",
                "candidate_policy_version": "v2",
                "snapshot_id": ingest["snapshot_id"],
                "random_seed": 42,
            },
        ).json()
        decisions = client.get(f'/v1/runs/{dry["candidate_run_id"]}/decisions').json()["items"]
        agent_resp = client.post(
            "/v1/agent/ask",
            json={
                "question": "Compare policy v1 and v2 dry-run impact and guardrails",
                "baseline_run_id": dry["baseline_run_id"],
                "candidate_run_id": dry["candidate_run_id"],
            },
        ).json()

    out_dir = Path(__file__).resolve().parents[1] / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "csv_upload.svg").write_text(_render_csv_upload_svg(ingest), encoding="utf-8")
    (out_dir / "policy_diff.svg").write_text(_render_policy_diff_svg(dry), encoding="utf-8")
    (out_dir / "guardrail_trace.svg").write_text(
        _render_guardrail_trace_svg(decisions), encoding="utf-8"
    )
    (out_dir / "ask_clara.svg").write_text(
        _render_ask_clara_svg(agent_resp), encoding="utf-8"
    )
    print(f"[assets] wrote 4 SVG snapshots into {out_dir}")


if __name__ == "__main__":
    asyncio.run(_generate_assets())
