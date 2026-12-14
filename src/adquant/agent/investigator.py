from __future__ import annotations

import json
import re
import time
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
from fastmcp import Client
from fastmcp.exceptions import ToolError

from adquant.agent.models import AgentAskRequest, AgentAskResponse, ToolInvocationTrace
from adquant.agent.providers import (
    LlmProviderName,
    ToolResultMessage,
    append_tool_results,
    init_conversation,
    invoke_provider_turn,
    resolve_provider_from_hint,
    sanitize_secret_text,
    validate_provider_model,
)
from adquant.bidding.models import ReasonCode
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import SnapshotRecord, ensure_utc
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.mcp.server import create_mcp_server
from adquant.metrics.validators import MAX_ANALYTICS_WINDOW_DAYS, AccessContext

MAX_AGENT_STEPS = 5

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ISO_HOUR_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_COMPARE_KW_RE = re.compile(r"\b(compare|dry[- ]?run|diff|policy|v1|v2)\b")
_QUOTED_RE = re.compile(r'["\']([^"\']{2,120})["\']')
_SKU_RE = re.compile(r"\bSKU[-_A-Z0-9]+\b", re.IGNORECASE)
_DOLLAR_RE = re.compile(r"(-?)\$(\d[\d,]*(?:\.\d+)?)")
_PCT_RE = re.compile(r"(-?\d+(?:\.\d+)?)%")
_KNOWN_REASON_CODES = {rc.value for rc in ReasonCode}
_REASON_TOKEN_RE = re.compile(r"\b(" + "|".join(sorted(_KNOWN_REASON_CODES)) + r")\b")


def _fmt_usd(cents: Any) -> str | None:
    if cents is None:
        return None
    try:
        dec = Decimal(str(cents))
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    dollars = (dec / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if dollars < 0:
        return f"-${abs(dollars):.2f}"
    return f"${dollars:.2f}"


def _extract_tool_json(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    return {}


async def _call_mcp_tool(
    client: Client[Any],
    step_index: int,
    tool_name: str,
    arguments: dict[str, Any],
) -> ToolInvocationTrace:
    clean_args = {k: v for k, v in arguments.items() if v is not None}
    t0 = time.perf_counter()
    try:
        res = await client.call_tool(tool_name, clean_args)
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        payload = _extract_tool_json(res)
        return ToolInvocationTrace(
            step_index=step_index,
            tool_name=tool_name,
            arguments=clean_args,
            status="ok",
            raw_payload=payload,
            duration_ms=dur,
        )
    except ToolError as exc:
        dur = round((time.perf_counter() - t0) * 1000.0, 3)
        raw_text = str(exc)
        err_payload: dict[str, Any] = {}
        err_code: str | None = None
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                err_payload = parsed
                err_code = str(parsed["error"].get("code") or "") or None
        except json.JSONDecodeError:
            err_payload = {"error": {"code": "TOOL_ERROR", "message": raw_text}}
            err_code = "TOOL_ERROR"
        return ToolInvocationTrace(
            step_index=step_index,
            tool_name=tool_name,
            arguments=clean_args,
            status="error",
            error_code=err_code,
            raw_payload=err_payload,
            duration_ms=dur,
        )


def _extract_entities_from_question(req: AgentAskRequest) -> dict[str, Any]:
    uuids = _UUID_RE.findall(req.question)
    hours = _ISO_HOUR_RE.findall(req.question)
    q_without_hours = _ISO_HOUR_RE.sub(" ", req.question)
    dates = _ISO_DATE_RE.findall(q_without_hours)
    quoted = _QUOTED_RE.findall(req.question)
    skus = _SKU_RE.findall(req.question)

    campaign_id = req.campaign_id
    baseline_run_id = req.baseline_run_id
    candidate_run_id = req.candidate_run_id
    run_id = req.run_id

    q_low = req.question.lower()
    is_compare_q = bool(_COMPARE_KW_RE.search(q_low))
    if is_compare_q and len(uuids) >= 3:
        if campaign_id is None:
            campaign_id = uuids[0]
        if baseline_run_id is None and candidate_run_id is None:
            baseline_run_id = uuids[1]
            candidate_run_id = uuids[2]
    elif is_compare_q and len(uuids) >= 2:
        if baseline_run_id is None and candidate_run_id is None:
            baseline_run_id = uuids[0]
            candidate_run_id = uuids[1]
    elif campaign_id is None and uuids and not is_compare_q:
        campaign_id = uuids[0]

    start_date = req.start_date
    end_date = req.end_date
    if (
        start_date is None
        and end_date is None
        and req.start_ts is None
        and req.end_ts is None
        and dates
    ):
        if len(dates) >= 2:
            start_date = dates[0]
            end_date = dates[1]
        else:
            start_date = dates[0]
            end_date = dates[0]

    return {
        "campaign_id": campaign_id,
        "sku_id": req.sku_id or (skus[0] if skus else None),
        "search_term": req.search_term or (quoted[0] if quoted else None),
        "decision_hour": req.decision_hour or (hours[0] if hours else None),
        "run_id": run_id,
        "baseline_run_id": baseline_run_id,
        "candidate_run_id": candidate_run_id,
        "snapshot_id": req.snapshot_id,
        "start_date": start_date,
        "end_date": end_date,
        "start_ts": req.start_ts,
        "end_ts": req.end_ts,
        "threshold_sigma": req.threshold_sigma,
    }


async def _resolve_snapshot_context_defaults(
    cfg: Settings,
    request: AgentAskRequest,
    *,
    pg_repo: PostgresRepository | None,
    ch_repo: ClickHouseRepository | None,
    access_context: AccessContext | None,
) -> dict[str, Any]:
    """Read-only lookup of sealed snapshot bounds and authorized campaign names."""
    pg, _ch, owns_pg, _owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)
    if owns_pg:
        await pg.open()
    try:
        snap: SnapshotRecord | None = None
        if request.snapshot_id:
            try:
                snap = await pg.verify_snapshot_sealed(UUID(request.snapshot_id))
            except Exception:
                snap = None
        else:
            try:
                parsed_def = UUID(cfg.default_snapshot_id)
            except ValueError:
                parsed_def = None
            if parsed_def is not None:
                try:
                    snap = await pg.verify_snapshot_sealed(parsed_def)
                except Exception:
                    snap = None
            if snap is None:
                try:
                    snap = await pg.get_latest_sealed_snapshot()
                except Exception:
                    snap = None

        if snap is None:
            return {}

        full_start = ensure_utc(snap.warmup_start_ts)
        full_end = ensure_utc(snap.eval_end_ts)
        bounded_start = max(full_start, full_end - timedelta(days=MAX_ANALYTICS_WINDOW_DAYS))
        raw_names = snap.manifest_json.get("campaign_names")
        campaigns: dict[str, str] = {}
        if isinstance(raw_names, dict):
            allowed = access_context.allowed_campaign_ids if access_context else None
            for k, v in raw_names.items():
                if allowed is not None:
                    try:
                        if UUID(str(k)) not in allowed:
                            continue
                    except ValueError:
                        continue
                campaigns[str(k)] = str(v)

        return {
            "snapshot_id": str(snap.snapshot_id),
            "default_start_ts": bounded_start.isoformat(),
            "default_end_ts": full_end.isoformat(),
            "eval_start_ts": ensure_utc(snap.eval_start_ts).isoformat(),
            "eval_end_ts": full_end.isoformat(),
            "available_campaigns": campaigns,
        }
    finally:
        if owns_pg:
            await pg.close()


def _format_profitability_summary(data: dict[str, Any]) -> str:
    spend_usd = _fmt_usd(data.get("spend_cents"))
    rev_usd = _fmt_usd(data.get("revenue_cents"))
    prof_usd = _fmt_usd(data.get("contribution_profit_cents"))
    eff_cpc = data.get("effective_cpc_cents")
    eff_cpc_fmt = f"{eff_cpc} cents" if eff_cpc is not None else "None (undefined)"
    acos_fmt = str(data.get("acos")) if data.get("acos") is not None else "None (undefined)"
    roas_fmt = str(data.get("roas")) if data.get("roas") is not None else "None (undefined)"

    parts = [
        f"Campaign profitability (campaign_id={data.get('campaign_id')}, "
        f"snapshot_id={data.get('snapshot_id')}, "
        f"interval={data.get('start_ts')}..{data.get('end_ts')}):",
        f"- spend_cents={data.get('spend_cents')} ({spend_usd}), "
        f"revenue_cents={data.get('revenue_cents')} ({rev_usd}), "
        f"contribution_profit_cents={data.get('contribution_profit_cents')} ({prof_usd})",
        f"- clicks={data.get('clicks')}, orders={data.get('orders')}, "
        f"impressions={data.get('impressions')}",
        f"- acos={acos_fmt}, roas={roas_fmt}, effective_cpc_cents={eff_cpc_fmt}",
        f"- undefined_metrics={data.get('undefined_metrics', [])}",
        f"- tacos_status={data.get('tacos_status')} ({data.get('tacos_reason')})",
    ]
    return "\n".join(parts)


def _format_anomaly_summary(data: dict[str, Any]) -> str:
    anomalies = data.get("anomalies") or []
    lines = [
        f"Spend anomaly scan (campaign_id={data.get('campaign_id')}, "
        f"evaluated_hours={data.get('evaluated_hours')}, "
        f"threshold_sigma={data.get('threshold_sigma')}):"
    ]
    if not anomalies:
        lines.append("- No positive anomalies exceeded threshold_sigma.")
    else:
        for item in anomalies[:5]:
            reasons = ",".join(item.get("audit_context_reasons") or []) or "NONE"
            obs = item.get("observed_value")
            obs_extra = (
                f" ({_fmt_usd(obs)})"
                if item.get("metric") == "spend_cents" and _fmt_usd(obs)
                else ""
            )
            lines.append(
                f"- hour_ts={item.get('hour_ts')} metric={item.get('metric')} "
                f"observed_value={obs}{obs_extra} "
                f"reference_mean={item.get('reference_mean')} "
                f"z_score={item.get('z_score')} "
                f"audit_context_reasons={reasons}"
            )
    lines.append(f"- note={data.get('context_disclaimer')}")
    return "\n".join(lines)


def _format_bid_explanation_summary(data: dict[str, Any]) -> str:
    reasons = ",".join(data.get("triggered_reasons") or [])
    bypassed = ",".join(data.get("bypassed_constraints") or []) or "NONE"
    prev_usd = _fmt_usd(data.get("previous_bid_cents"))
    raw_usd = _fmt_usd(data.get("raw_bid_cents"))
    fin_usd = _fmt_usd(data.get("final_bid_cents"))
    return "\n".join(
        [
            f"Bid decision trace (run_id={data.get('run_id')}, "
            f"decision_hour={data.get('decision_hour')}, "
            f"policy_version={data.get('policy_version')}):",
            f"- entity: campaign_id={data.get('campaign_id')}, sku_id={data.get('sku_id')}, "
            f"search_term={data.get('search_term')}",
            f"- posterior: trailing_clicks={data.get('trailing_clicks')}, "
            f"trailing_orders={data.get('trailing_orders')}, "
            f"selected_cvr={data.get('selected_cvr')}, "
            f"prior_fallback_source={data.get('prior_fallback_source')}",
            f"- bids: previous_bid_cents={data.get('previous_bid_cents')} ({prev_usd}), "
            f"raw_bid_cents={data.get('raw_bid_cents')} ({raw_usd}), "
            f"pre_round_bid_cents={data.get('pre_round_bid_cents')}, "
            f"final_bid_cents={data.get('final_bid_cents')} ({fin_usd}), "
            f"bid_delta_cents={data.get('bid_delta_cents')}",
            f"- guardrails: primary_reason={data.get('primary_reason')}, "
            f"triggered_reasons={reasons}, bypassed_constraints={bypassed}",
        ]
    )


def _format_comparison_summary(data: dict[str, Any]) -> str:
    summary = data.get("bid_delta_summary") or {}
    lines = [
        f"Policy dry-run comparison ({data.get('baseline_policy_version')} vs "
        f"{data.get('candidate_policy_version')}, snapshot_id={data.get('snapshot_id')}):",
        f"- baseline_run_id={data.get('baseline_run_id')}, "
        f"candidate_run_id={data.get('candidate_run_id')}",
        f"- decision_count={data.get('decision_count')}, "
        f"changed_decision_count={data.get('changed_decision_count')}",
        f"- mean_delta_cents={summary.get('mean_delta_cents')}, "
        f"median_delta_cents={summary.get('median_delta_cents')}, "
        f"p95_delta_cents={summary.get('p95_delta_cents')}, "
        f"max_abs_delta_cents={summary.get('max_abs_delta_cents')}",
        f"- baseline_reason_histogram="
        f"{json.dumps(data.get('baseline_reason_histogram', {}), sort_keys=True)}",
        f"- candidate_reason_histogram="
        f"{json.dumps(data.get('candidate_reason_histogram', {}), sort_keys=True)}",
    ]
    impact = data.get("observational_guardrail_impact")
    if isinstance(impact, dict):
        emerg_hrs = impact.get("emergency_inventory_entity_hours")
        emerg_spend = impact.get("emergency_inventory_observed_spend_cents")
        zc_hrs = impact.get("zero_conv_high_click_lowered_entity_hours")
        zc_spend = impact.get("zero_conv_high_click_observed_spend_cents")
        lines.append(
            f"- observational_guardrail_impact: "
            f"emergency_inventory_entity_hours={emerg_hrs}, "
            f"emergency_inventory_observed_spend_cents={emerg_spend} ({_fmt_usd(emerg_spend)}), "
            f"zero_conv_high_click_lowered_entity_hours={zc_hrs}, "
            f"zero_conv_high_click_observed_spend_cents={zc_spend} ({_fmt_usd(zc_spend)})"
        )
    top_divs = data.get("top_divergences") or []
    for div in top_divs[:3]:
        lines.append(
            f"- divergence: search_term={div.get('search_term')} "
            f"decision_hour={div.get('decision_hour')} "
            f"baseline_final_bid_cents={div.get('baseline_final_bid_cents')} "
            f"candidate_final_bid_cents={div.get('candidate_final_bid_cents')} "
            f"bid_delta_cents={div.get('bid_delta_cents')} "
            f"candidate_reason_code={div.get('candidate_reason_code')}"
        )
    lines.append(
        f"- projection_status={data.get('projection_status')} ({data.get('projection_reason')})"
    )
    return "\n".join(lines)


def _format_tool_error(trace: ToolInvocationTrace) -> tuple[str, str | None, str]:
    err = trace.raw_payload.get("error") or {}
    code = str(err.get("code") or trace.error_code or "TOOL_ERROR")
    msg = str(err.get("message") or "Tool execution failed")
    details = err.get("details") or {}
    if code == ErrorCode.AMBIGUOUS_ATTRIBUTION.value:
        candidates = details.get("candidate_campaign_ids")
        extra = f" Candidate campaign_id values: {candidates}." if candidates else ""
        text = (
            f"Refused with {code}: {msg}.{extra} "
            "Please provide an explicit campaign_id or run_id to disambiguate."
        )
        return text, code, text
    if code == ErrorCode.UNAUTHORIZED.value:
        text = f"Refused with {code}: {msg}."
        return text, code, text
    text = f"Tool {trace.tool_name} returned {code}: {msg}"
    return text, code, text


def _format_calibration_summary(payload: dict[str, Any]) -> str:
    models = payload.get("models") or []
    imps = payload.get("improvements_vs_naive") or []
    by_name = {m.get("model_name"): m for m in models}
    naive = by_name.get("naive_empirical", {})
    hb1 = by_name.get("hierarchical_bayes_v1", {})
    hb2 = by_name.get("hierarchical_bayes_v2", {})

    n_thin = naive.get("thin_data", {})
    v1_thin = hb1.get("thin_data", {})
    v2_thin = hb2.get("thin_data", {})
    v1_all = hb1.get("all_entities", {})
    n_all = naive.get("all_entities", {})

    imp_by_name = {i.get("model_name"): i for i in imps}
    v1_imp = imp_by_name.get("hierarchical_bayes_v1", {})
    v2_imp = imp_by_name.get("hierarchical_bayes_v2", {})

    lines = [
        f"Out-of-Sample CVR Holdout Calibration (snapshot={payload.get('snapshot_id')}, "
        f"split={payload.get('split_ratio')}, "
        f"evaluated_entities={payload.get('evaluated_entity_count')}, "
        f"thin_entities={payload.get('thin_entity_count')}, "
        f"holdout_clicks={payload.get('total_holdout_clicks')}):",
        f"- Naive Empirical (orders/clicks): Thin Brier={n_thin.get('brier_score', 0.0):.6f}, "
        f"Thin Log-Loss={n_thin.get('log_loss', 0.0):.6f}, "
        f"All Brier={n_all.get('brier_score', 0.0):.6f}, "
        f"All Log-Loss={n_all.get('log_loss', 0.0):.6f}.",
        f"- Hierarchical Bayes v1 (M=20): Thin Brier={v1_thin.get('brier_score', 0.0):.6f} "
        f"(reduction {v1_imp.get('thin_brier_reduction_pct', 0.0)}% vs. naive), "
        f"Thin Log-Loss={v1_thin.get('log_loss', 0.0):.6f} "
        f"(reduction {v1_imp.get('thin_log_loss_reduction_pct', 0.0)}% vs. naive), "
        f"All Brier={v1_all.get('brier_score', 0.0):.6f}, "
        f"All ECE={v1_all.get('ece', 0.0):.6f}.",
        f"- Hierarchical Bayes v2 (M=40): Thin Brier={v2_thin.get('brier_score', 0.0):.6f} "
        f"(reduction {v2_imp.get('thin_brier_reduction_pct', 0.0)}% vs. naive), "
        f"Thin Log-Loss={v2_thin.get('log_loss', 0.0):.6f} "
        f"(reduction {v2_imp.get('thin_log_loss_reduction_pct', 0.0)}% vs. naive).",
    ]
    return "\n".join(lines)


def _format_traces_section_list(traces: list[ToolInvocationTrace]) -> str:
    sections: list[str] = []
    for tr in traces:
        if tr.status == "error":
            err_txt, _c, _l = _format_tool_error(tr)
            sections.append(err_txt)
        elif tr.tool_name == "get_campaign_profitability":
            sections.append(_format_profitability_summary(tr.raw_payload))
        elif tr.tool_name == "explain_bid_change":
            sections.append(_format_bid_explanation_summary(tr.raw_payload))
        elif tr.tool_name == "detect_spend_anomalies":
            sections.append(_format_anomaly_summary(tr.raw_payload))
        elif tr.tool_name == "compare_policy_dry_run":
            sections.append(_format_comparison_summary(tr.raw_payload))
        elif tr.tool_name == "evaluate_cvr_calibration":
            sections.append(_format_calibration_summary(tr.raw_payload))
    return "\n\n".join(sections)


def _collect_citations_and_allowed_sets(
    traces: list[ToolInvocationTrace],
) -> tuple[list[str], list[str], list[str], list[str], set[Decimal], set[str]]:
    entities: list[str] = []
    reason_codes: list[str] = []
    decision_ids: list[str] = []
    allowed_dollars: set[Decimal] = set()
    allowed_pcts: set[str] = set()
    cited_currency: list[str] = []

    def _add_unique(target: list[str], val: object) -> None:
        if val is None:
            return
        s = str(val).strip()
        if s and s not in target:
            target.append(s)

    def _walk(obj: Any, parent_key: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                k_str = str(k)
                if k_str in {
                    "primary_reason",
                    "baseline_reason_code",
                    "candidate_reason_code",
                }:
                    _add_unique(reason_codes, v)
                elif k_str in {
                    "triggered_reasons",
                    "audit_context_reasons",
                } and isinstance(v, list):
                    for item in v:
                        _add_unique(reason_codes, item)
                elif k_str in {
                    "baseline_reason_histogram",
                    "candidate_reason_histogram",
                    "baseline_triggered_histogram",
                    "candidate_triggered_histogram",
                } and isinstance(v, dict):
                    for r_key in v:
                        _add_unique(reason_codes, r_key)
                elif k_str in {"campaign_id", "sku_id", "search_term"}:
                    _add_unique(entities, v)
                elif k_str in {
                    "run_id",
                    "baseline_run_id",
                    "candidate_run_id",
                    "comparison_run_id",
                }:
                    _add_unique(decision_ids, v)
                elif k_str.endswith("_cents") or k_str in {
                    "inventory_before_cents",
                    "inventory_after_cents",
                    "budget_before_cents",
                    "budget_after_cents",
                    "delta_before_cents",
                    "delta_after_cents",
                    "bounds_before_cents",
                    "bounds_after_cents",
                }:
                    if v is not None and isinstance(v, (int, float, str)):
                        try:
                            dec = Decimal(str(v))
                            if dec.is_finite():
                                d2 = (dec / Decimal("100")).quantize(
                                    Decimal("0.01"), rounding=ROUND_HALF_UP
                                )
                                allowed_dollars.add(d2)
                        except InvalidOperation:
                            pass
                elif k_str in {"observed_value", "reference_mean"} and obj.get("metric") in {
                    "spend_cents",
                    "effective_cpc_cents",
                }:
                    if v is not None:
                        try:
                            dec = Decimal(str(v))
                            if dec.is_finite():
                                allowed_dollars.add(
                                    (dec / Decimal("100")).quantize(
                                        Decimal("0.01"), rounding=ROUND_HALF_UP
                                    )
                                )
                        except InvalidOperation:
                            pass
                elif (
                    k_str
                    in {
                        "acos",
                        "margin_fraction",
                        "selected_cvr",
                        "cluster_cvr",
                        "posterior_mean",
                        "mean_predicted_cvr",
                        "mean_realized_cvr",
                        "target_profit_factor",
                    }
                    and v is not None
                ):
                    try:
                        pct_dec = Decimal(str(v)) * Decimal("100")
                        if pct_dec.is_finite():
                            allowed_pcts.add(
                                f"{pct_dec.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"
                            )
                            allowed_pcts.add(
                                f"{pct_dec.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}"
                            )
                            norm = pct_dec.normalize()
                            allowed_pcts.add(format(norm, "f"))
                    except InvalidOperation:
                        pass
                elif k_str.endswith("_pct") and v is not None:
                    allowed_pcts.add(str(v))
                    try:
                        dec_p = Decimal(str(v))
                        if dec_p.is_finite():
                            allowed_pcts.add(
                                f"{dec_p.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"
                            )
                            allowed_pcts.add(
                                f"{dec_p.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}"
                            )
                    except InvalidOperation:
                        pass
                elif k_str == "split_ratio" and v is not None:
                    try:
                        sr = Decimal(str(v)) * Decimal("100")
                        if sr.is_finite():
                            comp = Decimal("100") - sr
                            for val in (sr, comp):
                                allowed_pcts.add(f"{val.quantize(Decimal('0.01'))}")
                                allowed_pcts.add(f"{val.quantize(Decimal('0.1'))}")
                                allowed_pcts.add(format(val.normalize(), "f"))
                    except InvalidOperation:
                        pass
                _walk(v, k_str)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, parent_key)

    for tr in traces:
        _walk(tr.raw_payload)

    return entities, reason_codes, decision_ids, cited_currency, allowed_dollars, allowed_pcts


def _verify_and_extract_answer_citations(
    answer: str,
    traces: list[ToolInvocationTrace],
) -> tuple[bool, list[str], list[str]]:
    """Verify every dollar amount, percentage, and reason code in answer exists in tool_traces."""
    _, trace_reasons, _, _, allowed_dollars, allowed_pcts = _collect_citations_and_allowed_sets(
        traces
    )
    allowed_reason_set = set(trace_reasons)

    found_dollars: list[str] = []
    for sign, digits in _DOLLAR_RE.findall(answer):
        cleaned = f"{sign}{digits.replace(',', '')}"
        try:
            dec = Decimal(cleaned).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        except InvalidOperation:
            return False, [], []
        if dec not in allowed_dollars:
            return False, [], []
        formatted = f"-${abs(dec):.2f}" if dec < 0 else f"${dec:.2f}"
        if formatted not in found_dollars:
            found_dollars.append(formatted)

    for pct_raw in _PCT_RE.findall(answer):
        try:
            p_norm = str(Decimal(pct_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        except InvalidOperation:
            return False, [], []
        if pct_raw not in allowed_pcts and p_norm not in allowed_pcts:
            return False, [], []

    found_reasons: list[str] = []
    for r_code in _REASON_TOKEN_RE.findall(answer):
        if r_code not in allowed_reason_set:
            return False, [], []
        if r_code not in found_reasons:
            found_reasons.append(r_code)

    # Reject hallucinated numeric TACOS claims unless the sentence clearly states unavailability.
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer):
        s_low = sentence.lower()
        if (
            re.search(r"\btacos\b", s_low)
            and re.search(r"\d", s_low)
            and not any(
                marker in s_low
                for marker in ("unavailable", "not available", "cannot", "no total store")
            )
        ):
            return False, [], []

    return True, found_dollars, found_reasons


def _build_response(
    *,
    request: AgentAskRequest,
    answer: str,
    execution_mode: Literal["llm", "deterministic_planner"],
    provider: str,
    tool_traces: list[ToolInvocationTrace],
    limitations: list[str],
    error_code: str | None,
    model: str | None = None,
    grounding_gate_triggered: bool = False,
) -> AgentAskResponse:
    entities, trace_reasons, decision_ids, _, _, _ = _collect_citations_and_allowed_sets(
        tool_traces
    )
    ok, cited_dollars, answer_reasons = _verify_and_extract_answer_citations(answer, tool_traces)
    final_answer = answer
    gate_fired = grounding_gate_triggered
    final_flags = list(dict.fromkeys(limitations))

    if not ok:
        gate_fired = True
        final_flags.append("grounding_gate_replaced_ungrounded_llm_output")
        final_answer = _format_traces_section_list(tool_traces) or (
            "No grounded MCP tool output available to answer safely."
        )
        _, cited_dollars, answer_reasons = _verify_and_extract_answer_citations(
            final_answer, tool_traces
        )

    all_reasons = list(dict.fromkeys([*answer_reasons, *trace_reasons]))
    return AgentAskResponse(
        question=request.question,
        answer=final_answer,
        execution_mode=execution_mode,
        provider=provider,
        model=model,
        tool_traces=tool_traces,
        cited_entities=entities,
        cited_reason_codes=all_reasons,
        cited_currency_amounts=cited_dollars,
        cited_decision_ids=decision_ids,
        refusal_or_limitation_flags=final_flags,
        grounding_gate_triggered=gate_fired,
        error_code=error_code,
        request_id=str(uuid4()),
    )


def _resolve_time_window_args(
    ctx: dict[str, Any],
    snapshot_defaults: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Return explicit time-window args, or fall back to sealed snapshot bounds."""
    if any(ctx.get(k) is not None for k in ("start_date", "end_date", "start_ts", "end_ts")):
        return (
            {
                "start_date": ctx.get("start_date"),
                "end_date": ctx.get("end_date"),
                "start_ts": ctx.get("start_ts"),
                "end_ts": ctx.get("end_ts"),
            },
            False,
        )
    if snapshot_defaults.get("default_start_ts") and snapshot_defaults.get("default_end_ts"):
        return (
            {
                "start_date": None,
                "end_date": None,
                "start_ts": snapshot_defaults["default_start_ts"],
                "end_ts": snapshot_defaults["default_end_ts"],
            },
            True,
        )
    return {}, False


def _format_available_campaigns_hint(snapshot_defaults: dict[str, Any]) -> str:
    camps = snapshot_defaults.get("available_campaigns") or {}
    if not camps:
        return ""
    items = [f"{name} ({cid})" for cid, name in list(camps.items())[:8]]
    return " Available campaigns: " + ", ".join(items) + "."


async def _run_deterministic_planner(
    client: Client[Any],
    request: AgentAskRequest,
    *,
    snapshot_defaults: dict[str, Any] | None = None,
) -> AgentAskResponse:
    snap_def = snapshot_defaults or {}
    ctx = _extract_entities_from_question(request)
    if ctx["snapshot_id"] is None and snap_def.get("snapshot_id"):
        ctx["snapshot_id"] = snap_def["snapshot_id"]
    q_low = request.question.lower()

    asks_tacos = "tacos" in q_low or "total store" in q_low
    asks_projection = any(
        kw in q_low
        for kw in (
            "projected profit",
            "projected spend",
            "forecast profit",
            "counterfactual",
            "predict revenue",
            "predicted profit",
        )
    )
    asks_calibration = any(
        kw in q_low
        for kw in (
            "calibrat",
            "holdout",
            "brier",
            "log-loss",
            "log loss",
            "orders/clicks",
            "orders / clicks",
            "beat raw",
            "cvr accuracy",
            "reliability bin",
            "out-of-sample",
            "out of sample",
        )
    )
    asks_anomaly = any(
        kw in q_low for kw in ("anomaly", "anomalies", "spike", "z-score", "z score")
    )
    asks_explain = any(
        kw in q_low
        for kw in (
            "explain",
            "why did bid",
            "why did the bid",
            "bid change",
            "bid drop",
            "bid cut",
            "bid increase",
            "why was the bid",
            "guardrail trace",
            "guardrail trigger",
        )
    ) or (ctx["sku_id"] is not None and ctx["search_term"] is not None and not asks_anomaly)
    asks_compare = bool(
        re.search(r"\b(compare|dry[- ]?run|diff|v1|v2)\b", q_low)
        or ("policy" in q_low and not asks_explain)
        or (ctx["baseline_run_id"] is not None and ctx["candidate_run_id"] is not None)
    )
    asks_profit = any(
        kw in q_low
        for kw in ("profit", "acos", "roas", "cpc", "spend", "revenue", "margin", "tacos")
    )
    asks_explicit_profit_with_anomaly = any(
        kw in q_low for kw in ("profit", "acos", "roas", "revenue", "margin", "tacos")
    )

    traces: list[ToolInvocationTrace] = []
    sections: list[str] = []
    limitations: list[str] = []
    error_code: str | None = None

    def _next_step() -> int:
        return len(traces)

    # Auto-resolve single-campaign snapshots for campaign-level tools (never for explain_bid).
    effective_campaign_id = ctx["campaign_id"]
    avail_camps = snap_def.get("available_campaigns") or {}
    if effective_campaign_id is None and len(avail_camps) == 1:
        effective_campaign_id = next(iter(avail_camps))

    window_args, used_default_window = _resolve_time_window_args(ctx, snap_def)

    # 0. Out-of-sample CVR calibration & holdout evaluation
    if asks_calibration:
        cal_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "evaluate_cvr_calibration",
            {
                "snapshot_id": ctx["snapshot_id"],
                "split_ratio": 0.7,
                "thin_click_threshold": 10,
            },
        )
        traces.append(cal_tr)
        if cal_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(cal_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_calibration_summary(cal_tr.raw_payload))

    # 1. Anomaly + optional profitability / bid-explanation / dry-run chain
    elif asks_anomaly:
        if effective_campaign_id is None:
            msg = (
                "Cannot investigate spend anomalies without an explicit campaign_id. "
                "Please specify campaign_id so detect_spend_anomalies can inspect that campaign."
                + _format_available_campaigns_hint(snap_def)
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["missing_campaign_id"],
                error_code=None,
            )
        if not window_args:
            msg = (
                "No sealed snapshot or time window is available to evaluate spend anomalies. "
                "Please upload or seed a dataset first."
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["missing_snapshot_or_window"],
                error_code=None,
            )
        anom_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "detect_spend_anomalies",
            {
                "campaign_id": effective_campaign_id,
                **window_args,
                "threshold_sigma": ctx["threshold_sigma"],
                "snapshot_id": ctx["snapshot_id"],
            },
        )
        traces.append(anom_tr)
        if anom_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(anom_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_anomaly_summary(anom_tr.raw_payload))
            if used_default_window:
                limitations.append("defaulted_to_snapshot_time_window")
            anomalies = anom_tr.raw_payload.get("anomalies") or []
            if (
                len(traces) < MAX_AGENT_STEPS
                and anomalies
                and ctx["sku_id"] is not None
                and ctx["search_term"] is not None
            ):
                target_hour = ctx["decision_hour"] or anomalies[0].get("hour_ts")
                exp_tr = await _call_mcp_tool(
                    client,
                    _next_step(),
                    "explain_bid_change",
                    {
                        "sku_id": ctx["sku_id"],
                        "search_term": ctx["search_term"],
                        "decision_hour": target_hour,
                        "campaign_id": effective_campaign_id,
                        "run_id": ctx["run_id"] or ctx["candidate_run_id"],
                    },
                )
                traces.append(exp_tr)
                if exp_tr.status == "error":
                    err_txt, error_code, lim = _format_tool_error(exp_tr)
                    sections.append(err_txt)
                    limitations.append(lim)
                else:
                    sections.append(_format_bid_explanation_summary(exp_tr.raw_payload))

        if (
            asks_explicit_profit_with_anomaly
            and not any(kw in q_low for kw in ("why did spend spike", "spend spike"))
            and len(traces) < MAX_AGENT_STEPS
        ):
            prof_tr = await _call_mcp_tool(
                client,
                _next_step(),
                "get_campaign_profitability",
                {
                    "campaign_id": effective_campaign_id,
                    **window_args,
                    "snapshot_id": ctx["snapshot_id"],
                },
            )
            traces.append(prof_tr)
            if prof_tr.status == "error":
                err_txt, error_code, lim = _format_tool_error(prof_tr)
                sections.append(err_txt)
                limitations.append(lim)
            else:
                sections.append(_format_profitability_summary(prof_tr.raw_payload))

        if (
            len(traces) < MAX_AGENT_STEPS
            and ctx["baseline_run_id"] is not None
            and ctx["candidate_run_id"] is not None
        ):
            cmp_tr = await _call_mcp_tool(
                client,
                _next_step(),
                "compare_policy_dry_run",
                {
                    "baseline_run_id": ctx["baseline_run_id"],
                    "candidate_run_id": ctx["candidate_run_id"],
                },
            )
            traces.append(cmp_tr)
            if cmp_tr.status == "error":
                err_txt, error_code, lim = _format_tool_error(cmp_tr)
                sections.append(err_txt)
                limitations.append(lim)
            else:
                sections.append(_format_comparison_summary(cmp_tr.raw_payload))
                limitations.append(
                    f"projection_status={cmp_tr.raw_payload.get('projection_status')}"
                )

    # 2. Multi-step profitability + policy dry-run comparison workflow
    elif asks_profit and asks_compare and (
        effective_campaign_id is not None
        and ctx["baseline_run_id"] is not None
        and ctx["candidate_run_id"] is not None
    ):
        if not window_args:
            msg = (
                "No sealed snapshot or time window is available to evaluate campaign "
                "profitability. Please upload or seed a dataset first."
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["missing_snapshot_or_window"],
                error_code=None,
            )
        prof_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "get_campaign_profitability",
            {
                "campaign_id": effective_campaign_id,
                **window_args,
                "snapshot_id": ctx["snapshot_id"],
            },
        )
        traces.append(prof_tr)
        if prof_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(prof_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_profitability_summary(prof_tr.raw_payload))
            if used_default_window:
                limitations.append("defaulted_to_snapshot_time_window")

        cmp_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "compare_policy_dry_run",
            {
                "baseline_run_id": ctx["baseline_run_id"],
                "candidate_run_id": ctx["candidate_run_id"],
            },
        )
        traces.append(cmp_tr)
        if cmp_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(cmp_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_comparison_summary(cmp_tr.raw_payload))
            limitations.append(
                f"projection_status={cmp_tr.raw_payload.get('projection_status')}"
            )

    # 3. Direct bid explanation workflow
    elif asks_explain:
        if ctx["sku_id"] is None or ctx["search_term"] is None or ctx["decision_hour"] is None:
            msg = (
                "Cannot explain a bid decision without sku_id, literal search_term, "
                "and UTC decision_hour."
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["missing_attribution_keys"],
                error_code=None,
            )
        exp_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "explain_bid_change",
            {
                "sku_id": ctx["sku_id"],
                "search_term": ctx["search_term"],
                "decision_hour": ctx["decision_hour"],
                "campaign_id": ctx["campaign_id"],
                "run_id": ctx["run_id"],
            },
        )
        traces.append(exp_tr)
        if exp_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(exp_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_bid_explanation_summary(exp_tr.raw_payload))

    # 4. Policy comparison dry-run workflow
    elif asks_compare:
        if ctx["baseline_run_id"] is None or ctx["candidate_run_id"] is None:
            msg = (
                "Policy dry-run comparison requires both baseline_run_id and candidate_run_id. "
                "Note: projection_status=unavailable "
                "(observational replay has no counterfactual model)."
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["projection_status=unavailable"],
                error_code=None,
            )
        cmp_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "compare_policy_dry_run",
            {
                "baseline_run_id": ctx["baseline_run_id"],
                "candidate_run_id": ctx["candidate_run_id"],
            },
        )
        traces.append(cmp_tr)
        if cmp_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(cmp_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_comparison_summary(cmp_tr.raw_payload))
            limitations.append(
                f"projection_status={cmp_tr.raw_payload.get('projection_status')}: "
                f"{cmp_tr.raw_payload.get('projection_reason')}"
            )

    # 5. Campaign profitability / TACOS inquiry
    elif asks_profit:
        if effective_campaign_id is None:
            if asks_tacos:
                msg = (
                    "TACOS is unavailable (tacos_status=unavailable: total store revenue source "
                    "is unavailable in this release). For ad-attributed ACOS/ROAS, please specify "
                    "an explicit campaign_id."
                    + _format_available_campaigns_hint(snap_def)
                )
                return _build_response(
                    request=request,
                    answer=msg,
                    execution_mode="deterministic_planner",
                    provider="deterministic_planner",
                    tool_traces=[],
                    limitations=["tacos_status=unavailable"],
                    error_code=None,
                )
            msg = (
                "Cannot compute campaign profitability without an explicit campaign_id. "
                "Please specify which campaign_id to inspect."
                + _format_available_campaigns_hint(snap_def)
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["missing_campaign_id"],
                error_code=None,
            )
        if not window_args:
            msg = (
                "No sealed snapshot or time window is available to evaluate campaign "
                "profitability. Please upload or seed a dataset first."
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["missing_snapshot_or_window"],
                error_code=None,
            )
        prof_tr = await _call_mcp_tool(
            client,
            _next_step(),
            "get_campaign_profitability",
            {
                "campaign_id": effective_campaign_id,
                **window_args,
                "snapshot_id": ctx["snapshot_id"],
            },
        )
        traces.append(prof_tr)
        if prof_tr.status == "error":
            err_txt, error_code, lim = _format_tool_error(prof_tr)
            sections.append(err_txt)
            limitations.append(lim)
        else:
            sections.append(_format_profitability_summary(prof_tr.raw_payload))
            if used_default_window:
                limitations.append("defaulted_to_snapshot_time_window")
            if asks_tacos:
                limitations.append(
                    f"tacos_status={prof_tr.raw_payload.get('tacos_status')}: "
                    f"{prof_tr.raw_payload.get('tacos_reason')}"
                )
    else:
        if asks_projection:
            msg = (
                "Counterfactual spend/profit projection is unavailable "
                "(projection_status=unavailable: observational replay has no counterfactual "
                "outcome model). Supply baseline_run_id and candidate_run_id to compare "
                "guardrail actions factually."
            )
            return _build_response(
                request=request,
                answer=msg,
                execution_mode="deterministic_planner",
                provider="deterministic_planner",
                tool_traces=[],
                limitations=["projection_status=unavailable"],
                error_code=None,
            )
        snap_note = ""
        if snap_def.get("snapshot_id"):
            snap_note = (
                f" Active snapshot: {snap_def['snapshot_id']} "
                f"(window {snap_def.get('default_start_ts')} .. {snap_def.get('default_end_ts')})."
                + _format_available_campaigns_hint(snap_def)
            )
        msg = (
            "Please ask about campaign profitability (with campaign_id), spend anomalies "
            "(with campaign_id), a bid decision trace (with sku_id, search_term, decision_hour), "
            "CVR holdout calibration, or a policy dry-run comparison "
            "(with baseline_run_id and candidate_run_id)."
            + snap_note
        )
        return _build_response(
            request=request,
            answer=msg,
            execution_mode="deterministic_planner",
            provider="deterministic_planner",
            tool_traces=[],
            limitations=["ambiguous_or_unsupported_query"],
            error_code=None,
        )

    if asks_projection and all(t.tool_name != "compare_policy_dry_run" for t in traces):
        lim = (
            "Counterfactual profit/revenue projection is unavailable "
            "(projection_status=unavailable)."
        )
        sections.append(lim)
        limitations.append(lim)

    return _build_response(
        request=request,
        answer="\n\n".join(sections),
        execution_mode="deterministic_planner",
        provider="deterministic_planner",
        tool_traces=traces,
        limitations=limitations,
        error_code=error_code,
    )


def _clean_context_dict(
    req: AgentAskRequest,
    snapshot_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    skip = {"question", "llm_api_key", "llm_provider", "llm_model"}
    ctx = {k: v for k, v in req.model_dump().items() if k not in skip and v is not None}
    if snapshot_defaults:
        if "snapshot_id" not in ctx and snapshot_defaults.get("snapshot_id"):
            ctx["snapshot_id"] = snapshot_defaults["snapshot_id"]
        if (
            not any(k in ctx for k in ("start_date", "end_date", "start_ts", "end_ts"))
            and snapshot_defaults.get("default_start_ts")
            and snapshot_defaults.get("default_end_ts")
        ):
            ctx["default_time_window"] = {
                "start_ts": snapshot_defaults["default_start_ts"],
                "end_ts": snapshot_defaults["default_end_ts"],
            }
        if snapshot_defaults.get("available_campaigns"):
            ctx["available_campaigns"] = snapshot_defaults["available_campaigns"]
    return ctx


async def _run_provider_loop(
    client: Client[Any],
    request: AgentAskRequest,
    *,
    provider: LlmProviderName,
    api_key: str,
    model: str,
    snapshot_defaults: dict[str, Any] | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> AgentAskResponse:
    mcp_tools = await client.list_tools()
    user_payload = {
        "question": request.question,
        "context": _clean_context_dict(request, snapshot_defaults),
    }
    history = init_conversation(provider, user_payload)
    traces: list[ToolInvocationTrace] = []
    last_error_code: str | None = None

    async with httpx.AsyncClient(timeout=30.0, transport=http_transport) as http:
        for _ in range(MAX_AGENT_STEPS):
            turn = await invoke_provider_turn(
                http=http,
                provider=provider,
                model=model,
                api_key=api_key,
                history=history,
                mcp_tools=mcp_tools,
            )
            if not turn.tool_calls:
                return _build_response(
                    request=request,
                    answer=sanitize_secret_text(turn.text, api_key),
                    execution_mode="llm",
                    provider=provider,
                    model=model,
                    tool_traces=traces,
                    limitations=[],
                    error_code=last_error_code,
                )

            results: list[ToolResultMessage] = []
            truncated = False
            for tc in turn.tool_calls:
                if len(traces) >= MAX_AGENT_STEPS:
                    truncated = True
                    break
                prov = await _call_mcp_tool(client, len(traces), tc.name, tc.arguments)
                traces.append(prov)
                if prov.error_code:
                    last_error_code = prov.error_code
                results.append(
                    ToolResultMessage(call_id=tc.call_id, name=tc.name, payload=prov.raw_payload)
                )
            if truncated:
                break
            append_tool_results(provider, history, turn.assistant_message, results)

    return _build_response(
        request=request,
        answer=_format_traces_section_list(traces),
        execution_mode="llm",
        provider=provider,
        model=model,
        tool_traces=traces,
        limitations=["max_steps_reached"],
        error_code=last_error_code,
    )


async def investigate_question(
    request: AgentAskRequest,
    *,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context: AccessContext | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> AgentAskResponse:
    """Investigate an analytics question strictly through the read-only FastMCP server."""
    cfg = settings or get_settings()
    snapshot_defaults = await _resolve_snapshot_context_defaults(
        cfg,
        request,
        pg_repo=pg_repo,
        ch_repo=ch_repo,
        access_context=access_context,
    )
    mcp_server = create_mcp_server(
        cfg,
        pg_repo=pg_repo,
        ch_repo=ch_repo,
        access_context=access_context,
    )

    api_key = ""
    if request.llm_provider != "deterministic":
        if request.llm_api_key is not None:
            api_key = request.llm_api_key.get_secret_value().strip()
        elif cfg.llm_api_key is not None:
            api_key = cfg.llm_api_key.get_secret_value().strip()

    async with Client(mcp_server) as client:
        if not api_key or request.llm_provider == "deterministic":
            return await _run_deterministic_planner(
                client,
                request,
                snapshot_defaults=snapshot_defaults,
            )

        provider = resolve_provider_from_hint(
            requested_provider=request.llm_provider,
            settings_provider=cfg.llm_provider,
            api_key=api_key,
        )
        raw_model = request.llm_model or cfg.llm_model
        model = validate_provider_model(provider, raw_model)
        try:
            return await _run_provider_loop(
                client,
                request,
                provider=provider,
                api_key=api_key,
                model=model,
                snapshot_defaults=snapshot_defaults,
                http_transport=http_transport,
            )
        except AdquantError as exc:
            if exc.code == ErrorCode.UNAUTHORIZED:
                raise
            sanitized_err = sanitize_secret_text(exc.message, api_key)
            fallback = await _run_deterministic_planner(
                client,
                request,
                snapshot_defaults=snapshot_defaults,
            )
            flags = list(
                dict.fromkeys(
                    [
                        *fallback.refusal_or_limitation_flags,
                        f"provider_fallback:{provider}:{sanitized_err}",
                    ]
                )
            )
            return fallback.model_copy(update={"refusal_or_limitation_flags": flags})
        except Exception as exc:
            sanitized_err = sanitize_secret_text(str(exc), api_key)
            fallback = await _run_deterministic_planner(
                client,
                request,
                snapshot_defaults=snapshot_defaults,
            )
            flags = list(
                dict.fromkeys(
                    [
                        *fallback.refusal_or_limitation_flags,
                        f"provider_fallback:{provider}:{sanitized_err}",
                    ]
                )
            )
            return fallback.model_copy(update={"refusal_or_limitation_flags": flags})


# Backward-compatible alias
ask_investigator = investigate_question
