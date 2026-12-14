from __future__ import annotations

import base64
import hmac
import json
import logging
import sys
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Any, Literal
from uuid import uuid4

import uvicorn
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from adquant.bidding.calibration import evaluate_cvr_calibration
from adquant.bidding.dry_run import compare_existing_dry_runs
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.csv_importer import inspect_uploaded_report
from adquant.metrics.anomalies import DEFAULT_ANOMALY_THRESHOLD_SIGMA, detect_spend_anomalies
from adquant.metrics.attribution import explain_bid
from adquant.metrics.semantic_layer import get_campaign_profitability
from adquant.metrics.validators import AccessContext, validate_uuid


def _parse_optional_date(value: str | None, *, field_name: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid ISO-8601 calendar date for {field_name}: {value!r}",
            details={"field": field_name, "value": value},
        ) from exc


def _parse_optional_datetime(value: str | None, *, field_name: str) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid ISO-8601 timestamp for {field_name}: {value!r}",
            details={"field": field_name, "value": value},
        ) from exc


def _raise_structured_tool_error(exc: Exception) -> None:
    rid = str(uuid4())
    if isinstance(exc, AdquantError):
        payload = exc.to_payload(rid)
    else:
        payload = AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "Analytics dependency unavailable",
            retryable=True,
        ).to_payload(rid)
    raise ToolError(json.dumps(payload, sort_keys=True))


class _RemoteBearerAuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any, *, expected_token: str) -> None:
        super().__init__(app)
        self._expected_token = expected_token

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        auth_header = request.headers.get("authorization", "")
        token: str | None = None
        if auth_header:
            parts = auth_header.split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                token = parts[1].strip()
        if token is None:
            alt = request.headers.get("x-adquant-token")
            if alt and alt.strip():
                token = alt.strip()

        if not token or not hmac.compare_digest(token, self._expected_token):
            err = AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Missing or invalid authentication token",
                details={"auth_stage": "authentication"},
            )
            return JSONResponse(status_code=401, content=err.to_payload(str(uuid4())))

        return await call_next(request)


def create_mcp_server(
    settings: Settings | None = None,
    *,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context: AccessContext | None = None,
) -> FastMCP:
    """Create strict read-only FastMCP server exposing analytics and inspection tools."""
    cfg = settings or get_settings()
    ctx = access_context or AccessContext.local_unrestricted()

    mcp = FastMCP(
        name="adquant",
        instructions=(
            "Read-only advertising analytics, bid attribution, anomaly detection, "
            "policy replay comparison, and non-mutating report inspection server. "
            "No mutation or raw-SQL tools exist."
        ),
    )

    @mcp.tool(name="get_campaign_profitability")
    async def tool_get_campaign_profitability(
        campaign_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
        start_ts: str | None = None,
        end_ts: str | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute Decimal campaign profitability (ACOS, ROAS, CPC, contribution profit)."""
        try:
            res = await get_campaign_profitability(
                campaign_id=campaign_id,
                start_date=_parse_optional_date(start_date, field_name="start_date"),
                end_date=_parse_optional_date(end_date, field_name="end_date"),
                start_ts=_parse_optional_datetime(start_ts, field_name="start_ts"),
                end_ts=_parse_optional_datetime(end_ts, field_name="end_ts"),
                snapshot_id=snapshot_id,
                access_context=ctx,
                settings=cfg,
                pg_repo=pg_repo,
                ch_repo=ch_repo,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    @mcp.tool(name="explain_bid_change")
    async def tool_explain_bid_change(
        sku_id: str,
        search_term: str,
        decision_hour: str,
        campaign_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Reconstruct a stored bid decision trace; refuses ambiguous multi-match lookups."""
        try:
            res = await explain_bid(
                sku_id=sku_id,
                search_term=search_term,
                decision_hour=decision_hour,
                campaign_id=campaign_id,
                run_id=run_id,
                access_context=ctx,
                settings=cfg,
                ch_repo=ch_repo,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    @mcp.tool(name="detect_spend_anomalies")
    async def tool_detect_spend_anomalies(
        campaign_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
        start_ts: str | None = None,
        end_ts: str | None = None,
        threshold_sigma: float = DEFAULT_ANOMALY_THRESHOLD_SIGMA,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Detect positive spend and effective CPC anomalies over 14-day same-hour baselines."""
        try:
            res = await detect_spend_anomalies(
                campaign_id=campaign_id,
                start_date=_parse_optional_date(start_date, field_name="start_date"),
                end_date=_parse_optional_date(end_date, field_name="end_date"),
                start_ts=_parse_optional_datetime(start_ts, field_name="start_ts"),
                end_ts=_parse_optional_datetime(end_ts, field_name="end_ts"),
                threshold_sigma=threshold_sigma,
                snapshot_id=snapshot_id,
                access_context=ctx,
                settings=cfg,
                pg_repo=pg_repo,
                ch_repo=ch_repo,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    @mcp.tool(name="compare_policy_dry_run")
    async def tool_compare_policy_dry_run(
        baseline_run_id: str,
        candidate_run_id: str,
    ) -> dict[str, Any]:
        """Compare two completed, compatible dry-run policy executions."""
        try:
            b_uuid = validate_uuid(baseline_run_id, field_name="baseline_run_id")
            c_uuid = validate_uuid(candidate_run_id, field_name="candidate_run_id")
            ctx.authorize_run(b_uuid)
            ctx.authorize_run(c_uuid)
            res = await compare_existing_dry_runs(
                b_uuid,
                c_uuid,
                settings=cfg,
                pg_repo=pg_repo,
                ch_repo=ch_repo,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    @mcp.tool(name="evaluate_cvr_calibration")
    async def tool_evaluate_cvr_calibration(
        snapshot_id: str | None = None,
        split_ratio: float = 0.7,
        thin_click_threshold: int = 10,
    ) -> dict[str, Any]:
        """Run chronological out-of-sample CVR holdout evaluation vs. naive orders/clicks."""
        try:
            snap_uuid = (
                validate_uuid(snapshot_id, field_name="snapshot_id")
                if snapshot_id is not None and snapshot_id.strip()
                else None
            )
            res = await evaluate_cvr_calibration(
                snapshot_id=snap_uuid,
                split_ratio=split_ratio,
                thin_click_threshold=thin_click_threshold,
                settings=cfg,
                pg_repo=pg_repo,
                ch_repo=ch_repo,
                access_context=ctx,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    @mcp.tool(name="inspect_uploaded_report")
    async def tool_inspect_uploaded_report(
        report_csv: str | None = None,
        report_b64: str | None = None,
        report_filename: str = "amazon_search_term_report.csv",
        economics_csv: str | None = None,
        economics_b64: str | None = None,
        economics_filename: str = "sku_unit_economics.csv",
    ) -> dict[str, Any]:
        """Inspect an uploaded .csv/.xlsx Search Term Report without writing to databases."""
        try:
            if report_b64 is not None:
                try:
                    rep_bytes = base64.b64decode(report_b64, validate=True)
                except Exception as exc:
                    raise AdquantError(
                        ErrorCode.INVALID_INPUT, f"Invalid base64 report payload: {exc}"
                    ) from exc
            elif report_csv is not None:
                rep_bytes = report_csv.encode("utf-8")
            else:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    "Supply either report_csv or report_b64 for inspection.",
                )

            econ_bytes: bytes | None = None
            if economics_b64 is not None:
                try:
                    econ_bytes = base64.b64decode(economics_b64, validate=True)
                except Exception as exc:
                    raise AdquantError(
                        ErrorCode.INVALID_INPUT, f"Invalid base64 economics payload: {exc}"
                    ) from exc
            elif economics_csv is not None:
                econ_bytes = economics_csv.encode("utf-8")

            res = inspect_uploaded_report(
                report_bytes=rep_bytes,
                report_filename=report_filename,
                economics_bytes=econ_bytes,
                economics_filename=economics_filename,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    @mcp.tool(name="propose_spreadsheet_schema")
    async def tool_propose_spreadsheet_schema(
        report_csv: str | None = None,
        report_b64: str | None = None,
        report_filename: str = "amazon_search_term_report.csv",
    ) -> dict[str, Any]:
        """Inspect non-standard headers + 3 sample rows and propose a canonical column mapping."""
        try:
            if report_b64 is not None:
                try:
                    rep_bytes = base64.b64decode(report_b64, validate=True)
                except Exception as exc:
                    raise AdquantError(
                        ErrorCode.INVALID_INPUT, f"Invalid base64 report payload: {exc}"
                    ) from exc
            elif report_csv is not None:
                rep_bytes = report_csv.encode("utf-8")
            else:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    "Supply either report_csv or report_b64 for schema proposal.",
                )

            from adquant.agent.schema_mapper import propose_column_mapping

            res = await propose_column_mapping(
                report_bytes=rep_bytes,
                report_filename=report_filename,
                settings=cfg,
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            _raise_structured_tool_error(exc)
            raise AssertionError("unreachable") from exc

    return mcp


def create_mcp_http_app(
    settings: Settings | None = None,
    *,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context: AccessContext | None = None,
) -> Any:
    """Create Streamable HTTP ASGI application with remote auth enforcement when mode='remote'."""
    cfg = settings or get_settings()
    server = create_mcp_server(
        cfg, pg_repo=pg_repo, ch_repo=ch_repo, access_context=access_context
    )
    middleware: list[Middleware] = []
    if cfg.mode == "remote":
        expected = (
            cfg.remote_auth_token.get_secret_value()
            if cfg.remote_auth_token is not None
            else ""
        )
        middleware.append(Middleware(_RemoteBearerAuthMiddleware, expected_token=expected))
    return server.http_app(transport="http", middleware=middleware or None)


def _configure_stderr_logging() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def run_mcp_server(
    transport: Literal["stdio", "http"] = "stdio",
    settings: Settings | None = None,
) -> None:
    cfg = settings or get_settings()
    _configure_stderr_logging()
    if transport == "stdio":
        server = create_mcp_server(cfg)
        server.run(transport="stdio", show_banner=False)
    else:
        http_app = create_mcp_http_app(cfg)
        uvicorn.run(http_app, host=cfg.mcp_host, port=cfg.mcp_port, log_level="warning")
