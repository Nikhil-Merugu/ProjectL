from __future__ import annotations

import hmac
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from adquant.agent.investigator import investigate_question
from adquant.agent.models import (
    AgentAskRequest,
    AgentAskResponse,
    VerifyKeyRequest,
    VerifyKeyResponse,
)
from adquant.agent.providers import (
    DEFAULT_PROVIDER_MODEL,
    get_providers_catalog,
    verify_provider_key,
)
from adquant.agent.schema_mapper import propose_column_mapping
from adquant.api.ingest_helpers import (
    extract_tabular_request_inputs as _extract_tabular_request_inputs,
)
from adquant.bidding.calibration import evaluate_cvr_calibration
from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.engine import BiddingRunRequest, BiddingRunResult, run_bidding
from adquant.bidding.models import CalibrationReport, DryRunDiffReport, DryRunRequest
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import ensure_utc
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.bulksheet_exporter import export_run_bulksheet_bytes
from adquant.ingest.csv_importer import (
    CANONICAL_REPORT_FIELDS,
    REQUIRED_CANONICAL_REPORT_FIELDS,
    extract_tabular_preview,
    import_tabular_snapshot,
    inspect_uploaded_report,
    resolve_exact_report_column_map,
)
from adquant.ingest.models import (
    ColumnFieldProposal,
    ConfirmAndRunResult,
    DefaultEconomicsParams,
    ProposedColumnMapping,
    ReportInspectionResult,
    SnapshotSealSummary,
)
from adquant.metrics.anomalies import DEFAULT_ANOMALY_THRESHOLD_SIGMA, detect_spend_anomalies
from adquant.metrics.attribution import explain_bid
from adquant.metrics.models import (
    BidExplanationResult,
    ProfitabilityResult,
    SpendAnomalyResult,
)
from adquant.metrics.semantic_layer import get_campaign_profitability
from adquant.metrics.validators import AccessContext, validate_uuid
from adquant.simulator.generator import seed_dataset

logger = logging.getLogger(__name__)

_DEPENDENCY_ERR_MODULES = (
    "psycopg",
    "clickhouse_connect",
    "httpx",
    "httpcore",
    "urllib3",
    "anyio",
    "ssl",
    "socket",
)
_MOCK_OUTAGE_MARKERS = (
    "postgresql://",
    "clickhouse://",
    "connection dropped",
    "dependency unavailable",
)


def _status_for_error(exc: AdquantError) -> int:
    if exc.code == ErrorCode.INVALID_INPUT:
        return status.HTTP_422_UNPROCESSABLE_CONTENT
    if exc.code == ErrorCode.UNAUTHORIZED:
        if exc.details.get("auth_stage") == "authentication":
            return status.HTTP_401_UNAUTHORIZED
        return status.HTTP_403_FORBIDDEN
    if exc.code == ErrorCode.NOT_FOUND:
        return status.HTTP_404_NOT_FOUND
    if exc.code in {
        ErrorCode.AMBIGUOUS_ATTRIBUTION,
        ErrorCode.INCOMPATIBLE_RUNS,
        ErrorCode.EXECUTION_CONFLICT,
        ErrorCode.SNAPSHOT_INCOMPLETE,
    }:
        return status.HTTP_409_CONFLICT
    if exc.code == ErrorCode.INTERNAL_ERROR:
        return status.HTTP_500_INTERNAL_SERVER_ERROR
    return status.HTTP_503_SERVICE_UNAVAILABLE


def _is_dependency_exception(exc: Exception) -> bool:
    if isinstance(exc, (OSError, TimeoutError, ConnectionError)):
        return True
    if type(exc).__module__.startswith(_DEPENDENCY_ERR_MODULES):
        return True
    if isinstance(exc, RuntimeError):
        msg_lower = str(exc).lower()
        return any(marker in msg_lower for marker in _MOCK_OUTAGE_MARKERS)
    return False


def _classify_unexpected_error(exc: Exception) -> tuple[int, AdquantError]:
    if isinstance(exc, ValidationError):
        safe_errors: list[dict[str, Any]] = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            AdquantError(
                ErrorCode.INVALID_INPUT,
                "Request validation failed",
                details={"errors": safe_errors},
                retryable=False,
            ),
        )
    if _is_dependency_exception(exc):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "Service dependency unavailable",
                retryable=True,
            ),
        )
    logger.exception("Unhandled internal error", exc_info=exc)
    return (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        AdquantError(
            ErrorCode.INTERNAL_ERROR,
            "Internal server error",
            retryable=False,
        ),
    )


def _request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    header_id = request.headers.get("x-request-id")
    rid = header_id.strip() if header_id and header_id.strip() else str(uuid4())
    request.state.request_id = rid
    return rid


def _extract_bearer_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization")
    if auth_header:
        parts = auth_header.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    alt = request.headers.get("x-adquant-token")
    if alt and alt.strip():
        return alt.strip()
    return None


async def get_access_context(request: Request) -> AccessContext:
    cfg: Settings = request.app.state.settings
    if cfg.mode == "remote":
        expected = (
            cfg.remote_auth_token.get_secret_value()
            if cfg.remote_auth_token is not None
            else ""
        )
        provided = _extract_bearer_token(request)
        if not provided or not hmac.compare_digest(provided, expected):
            raise AdquantError(
                ErrorCode.UNAUTHORIZED,
                "Missing or invalid authentication token",
                details={"auth_stage": "authentication"},
            )
    override: AccessContext | None = getattr(request.app.state, "access_context_override", None)
    if override is not None:
        return override
    return AccessContext.local_unrestricted()


def _enforce_not_synthetic_demo_only(cfg: Settings, action: str) -> None:
    if cfg.demo_synthetic_only:
        raise AdquantError(
            ErrorCode.UNAUTHORIZED,
            f"{action} is disabled when ADQUANT_DEMO_SYNTHETIC_ONLY=true. "
            "Use /v1/ingest/demo for synthetic demo data, or configure "
            "ADQUANT_MODE=remote with a strong ADQUANT_REMOTE_AUTH_TOKEN.",
            details={"auth_stage": "authorization", "demo_synthetic_only": True},
        )


def create_app(
    settings: Settings | None = None,
    *,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context_override: AccessContext | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    if cfg.mode == "local" and not cfg.demo_synthetic_only and (
        os.environ.get("VERCEL") or cfg.api_host in {"0.0.0.0", "::"}
    ):
        logging.getLogger("adquant.api").warning(
            "adquant is running on a non-loopback/hosted interface with ADQUANT_MODE=local "
            "(unrestricted access). For public URLs, set ADQUANT_MODE=remote with a strong "
            "ADQUANT_REMOTE_AUTH_TOKEN, or set ADQUANT_DEMO_SYNTHETIC_ONLY=true."
        )
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)
    storage_backend = (
        "local_session" if bool(getattr(pg, "is_local_session", False)) else "database"
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if owns_pg:
            await pg.open()
        if owns_ch:
            ch.open()
        app_instance.state.settings = cfg
        app_instance.state.pg_repo = pg
        app_instance.state.ch_repo = ch
        app_instance.state.storage_backend = storage_backend
        try:
            yield
        finally:
            if owns_ch:
                ch.close()
            if owns_pg:
                await pg.close()

    fastapi_app = FastAPI(
        title="adquant",
        version="0.1.0",
        description="Deterministic algorithmic bidding and auditable analytics API.",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = cfg
    fastapi_app.state.pg_repo = pg
    fastapi_app.state.ch_repo = ch
    fastapi_app.state.storage_backend = storage_backend
    fastapi_app.state.access_context_override = access_context_override

    @fastapi_app.middleware("http")
    async def sanitize_unhandled_exceptions(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        try:
            return await call_next(request)
        except AdquantError as exc:
            return JSONResponse(
                status_code=_status_for_error(exc),
                content=exc.to_payload(_request_id(request)),
            )
        except Exception as exc:
            code_status, err_obj = _classify_unexpected_error(exc)
            return JSONResponse(
                status_code=code_status,
                content=err_obj.to_payload(_request_id(request)),
            )

    @fastapi_app.exception_handler(AdquantError)
    async def handle_adquant_error(request: Request, exc: AdquantError) -> JSONResponse:
        rid = _request_id(request)
        return JSONResponse(
            status_code=_status_for_error(exc),
            content=exc.to_payload(rid),
        )

    @fastapi_app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        rid = _request_id(request)
        safe_errors: list[dict[str, Any]] = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        err_obj = AdquantError(
            ErrorCode.INVALID_INPUT,
            "Request validation failed",
            details={"errors": safe_errors},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=err_obj.to_payload(rid),
        )

    @fastapi_app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        rid = _request_id(request)
        code_status, err_obj = _classify_unexpected_error(exc)
        return JSONResponse(
            status_code=code_status,
            content=err_obj.to_payload(rid),
        )

    @fastapi_app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @fastapi_app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        try:
            pg_ok = await pg.ping_and_check_migrations()
        except Exception:
            pg_ok = False
        try:
            ch_ok = await ch.ping_and_check_migrations()
        except Exception:
            ch_ok = False
        if pg_ok and ch_ok:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "ready",
                    "mode": cfg.mode,
                    "auth_required": cfg.mode == "remote",
                    "demo_synthetic_only": cfg.demo_synthetic_only,
                    "storage_backend": storage_backend,
                    "postgres": "session" if storage_backend == "local_session" else "ready",
                    "clickhouse": "session" if storage_backend == "local_session" else "ready",
                },
            )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
                "storage_backend": storage_backend,
                "postgres": "ready" if pg_ok else "unavailable",
                "clickhouse": "ready" if ch_ok else "unavailable",
            },
        )

    @fastapi_app.post("/v1/bidding/run", response_model=BiddingRunResult)
    async def post_bidding_run(
        payload: BiddingRunRequest,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> BiddingRunResult:
        return await run_bidding(payload, settings=cfg, pg_repo=pg, ch_repo=ch)

    @fastapi_app.post("/v1/dry-run", response_model=DryRunDiffReport)
    async def post_dry_run(
        payload: DryRunRequest,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> DryRunDiffReport:
        return await run_dry_run(payload, settings=cfg, pg_repo=pg, ch_repo=ch)

    @fastapi_app.get("/v1/metrics/profitability", response_model=ProfitabilityResult)
    async def get_profitability_endpoint(
        campaign_id: Annotated[str, Query(description="Target campaign UUID.")],
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        start_ts: Annotated[
            datetime | None, Query(description="UTC interval start (inclusive).")
        ] = None,
        end_ts: Annotated[
            datetime | None, Query(description="UTC interval end (exclusive).")
        ] = None,
        start_date: Annotated[
            date | None, Query(description="Inclusive start calendar date.")
        ] = None,
        end_date: Annotated[
            date | None, Query(description="Inclusive end calendar date.")
        ] = None,
        snapshot_id: Annotated[
            str | None, Query(description="Optional sealed snapshot UUID.")
        ] = None,
    ) -> ProfitabilityResult:
        return await get_campaign_profitability(
            campaign_id=campaign_id,
            start_ts=start_ts,
            end_ts=end_ts,
            start_date=start_date,
            end_date=end_date,
            snapshot_id=snapshot_id,
            access_context=ctx,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
        )

    @fastapi_app.get("/v1/attribution/explain", response_model=BidExplanationResult)
    async def get_explain_bid_endpoint(
        sku_id: Annotated[str, Query(description="SKU identifier.")],
        search_term: Annotated[str, Query(description="Literal case-sensitive search term.")],
        decision_hour: Annotated[datetime, Query(description="UTC decision hour.")],
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        campaign_id: Annotated[str | None, Query(description="Optional campaign UUID.")] = None,
        run_id: Annotated[str | None, Query(description="Optional run UUID.")] = None,
    ) -> BidExplanationResult:
        return await explain_bid(
            sku_id=sku_id,
            search_term=search_term,
            decision_hour=decision_hour,
            campaign_id=campaign_id,
            run_id=run_id,
            access_context=ctx,
            settings=cfg,
            ch_repo=ch,
        )

    @fastapi_app.get("/v1/metrics/anomalies", response_model=SpendAnomalyResult)
    async def get_anomalies_endpoint(
        campaign_id: Annotated[str, Query(description="Target campaign UUID.")],
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        start_ts: Annotated[
            datetime | None, Query(description="UTC interval start (inclusive).")
        ] = None,
        end_ts: Annotated[
            datetime | None, Query(description="UTC interval end (exclusive).")
        ] = None,
        start_date: Annotated[
            date | None, Query(description="Inclusive start calendar date.")
        ] = None,
        end_date: Annotated[
            date | None, Query(description="Inclusive end calendar date.")
        ] = None,
        threshold_sigma: Annotated[
            float, Query(description="Positive z-score threshold (default 2.5).")
        ] = DEFAULT_ANOMALY_THRESHOLD_SIGMA,
        snapshot_id: Annotated[
            str | None, Query(description="Optional sealed snapshot UUID.")
        ] = None,
    ) -> SpendAnomalyResult:
        return await detect_spend_anomalies(
            campaign_id=campaign_id,
            start_ts=start_ts,
            end_ts=end_ts,
            start_date=start_date,
            end_date=end_date,
            threshold_sigma=threshold_sigma,
            snapshot_id=snapshot_id,
            access_context=ctx,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
        )

    @fastapi_app.get("/v1/metrics/calibration", response_model=CalibrationReport)
    async def get_cvr_calibration_endpoint(
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        snapshot_id: Annotated[
            str | None, Query(description="Optional sealed snapshot UUID.")
        ] = None,
        split_ratio: Annotated[
            float,
            Query(ge=0.1, le=0.9, description="Chronological train split ratio (default 0.7)."),
        ] = 0.7,
        thin_click_threshold: Annotated[
            int,
            Query(ge=1, description="Training-click cutoff for thin-data stratum (default 10)."),
        ] = 10,
    ) -> CalibrationReport:
        snap_uuid = (
            validate_uuid(snapshot_id, field_name="snapshot_id")
            if snapshot_id is not None
            else None
        )
        if snap_uuid is not None:
            ctx.authorize_snapshot(snap_uuid)
        return await evaluate_cvr_calibration(
            snapshot_id=snap_uuid,
            split_ratio=split_ratio,
            thin_click_threshold=thin_click_threshold,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
            access_context=ctx,
        )

    @fastapi_app.get("/v1/dry-run/compare", response_model=DryRunDiffReport)
    async def get_compare_dry_run_endpoint(
        baseline_run_id: Annotated[str, Query(description="Completed baseline dry-run UUID.")],
        candidate_run_id: Annotated[str, Query(description="Completed candidate dry-run UUID.")],
        ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> DryRunDiffReport:
        b_id = validate_uuid(baseline_run_id, field_name="baseline_run_id")
        c_id = validate_uuid(candidate_run_id, field_name="candidate_run_id")
        ctx.authorize_run(b_id)
        ctx.authorize_run(c_id)
        return await compare_existing_dry_runs(
            b_id, c_id, settings=cfg, pg_repo=pg, ch_repo=ch
        )

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def dashboard_index() -> HTMLResponse:
        html_path = Path(__file__).resolve().parent / "static" / "index.html"
        if not html_path.is_file():
            raise AdquantError(ErrorCode.NOT_FOUND, "Dashboard UI asset not found")
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @fastapi_app.get("/static/app.js")
    async def dashboard_app_js() -> Response:
        js_path = Path(__file__).resolve().parent / "static" / "app.js"
        if not js_path.is_file():
            raise AdquantError(ErrorCode.NOT_FOUND, "Dashboard script asset not found")
        return Response(
            content=js_path.read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
        )

    async def _handle_tabular_ingest(request: Request) -> SnapshotSealSummary:
        _enforce_not_synthetic_demo_only(cfg, "Custom report ingestion")
        (
            rep_bytes,
            rep_name,
            econ_bytes,
            econ_name,
            payload,
            default_econ,
            snap_name,
        ) = await _extract_tabular_request_inputs(
            request, max_upload_bytes=cfg.max_upload_bytes
        )

        return await import_tabular_snapshot(
            report_bytes=rep_bytes,
            report_filename=rep_name,
            economics_bytes=econ_bytes,
            economics_filename=econ_name,
            default_economics=default_econ,
            snapshot_name=snap_name,
            replace=payload.replace,
            root_seed=payload.random_seed,
            column_mapping=payload.column_mapping,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
        )

    @fastapi_app.post("/v1/ingest/inspect", response_model=ReportInspectionResult)
    async def post_ingest_inspect_endpoint(
        request: Request,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> ReportInspectionResult:
        _enforce_not_synthetic_demo_only(cfg, "Custom report inspection")
        (
            rep_bytes,
            rep_name,
            econ_bytes,
            econ_name,
            payload,
            _default_econ,
            _snap_name,
        ) = await _extract_tabular_request_inputs(
            request, max_upload_bytes=cfg.max_upload_bytes
        )

        if payload.column_mapping:
            return inspect_uploaded_report(
                report_bytes=rep_bytes,
                report_filename=rep_name,
                economics_bytes=econ_bytes,
                economics_filename=econ_name,
                column_mapping=payload.column_mapping,
            )

        preview = extract_tabular_preview(rep_name, rep_bytes, max_rows=3)
        mapping_mode = (request.headers.get("x-mapping-mode") or "").strip().lower()
        if mapping_mode == "manual":
            exact_map = resolve_exact_report_column_map(preview.headers)
            manual_mappings: dict[str, ColumnFieldProposal] = {}
            for field_name in CANONICAL_REPORT_FIELDS:
                matched_col = exact_map.get(field_name)
                manual_mappings[field_name] = ColumnFieldProposal(
                    source_column=matched_col,
                    confidence=1.0 if matched_col else 0.0,
                    detected_language="en",
                    rationale=(
                        f"Exact header match '{matched_col}'."
                        if matched_col
                        else "Select the matching column from your file."
                    ),
                )
            unmapped_req = [
                f for f in REQUIRED_CANONICAL_REPORT_FIELDS if not exact_map.get(f)
            ]
            manual_proposal = ProposedColumnMapping(
                mapping_status=(
                    "exact_match" if not unmapped_req else "needs_mapping_proposal"
                ),
                detected_format=preview.detected_format,
                filename=rep_name,
                detected_language="en",
                mapper_mode="manual",
                headers=preview.headers,
                sample_rows=preview.sample_rows,
                mappings=manual_mappings,
                simple_mapping=dict(exact_map),
                unmapped_required_fields=unmapped_req,
                validation_warnings=[],
                sample_invariants_valid=True,
            )
            has_econ = bool(econ_bytes is not None and econ_bytes.strip())
            if not unmapped_req:
                base_res = inspect_uploaded_report(
                    report_bytes=rep_bytes,
                    report_filename=rep_name,
                    economics_bytes=econ_bytes,
                    economics_filename=econ_name,
                    column_mapping=exact_map,
                )
                return base_res.model_copy(
                    update={
                        "ready_to_execute": False,
                        "needs_column_mapping_confirmation": True,
                        "proposed_column_mapping": manual_proposal,
                        "proposed_defaults_note": (
                            "Manual column mapping mode — review or adjust any column "
                            "mapping and unit-economics defaults before running."
                        ),
                    }
                )
            return ReportInspectionResult(
                detected_format=preview.detected_format,
                report_filename=rep_name,
                row_count=preview.total_rows_sampled_from,
                start_date="1970-01-01",
                end_date="1970-01-01",
                distinct_campaigns=0,
                campaign_names=[],
                distinct_search_terms=0,
                distinct_entities=0,
                distinct_skus=0,
                thin_data_entities=0,
                thin_data_ratio=0.0,
                total_impressions=0,
                total_clicks=0,
                total_orders=0,
                total_spend_cents=0,
                total_revenue_cents=0,
                has_economics_file=has_econ,
                economics_format=None,
                economics_aligned=False,
                ready_to_execute=False,
                needs_economics_confirmation=not has_econ,
                needs_column_mapping_confirmation=True,
                proposed_column_mapping=manual_proposal,
                proposed_defaults=DefaultEconomicsParams(),
                proposed_defaults_note=(
                    "Manual column mapping selected — map the required fields below "
                    "and confirm unit economics before running (zero database writes performed)."
                ),
                warnings=[],
            )

        if preview.mapping_status == "exact_match":
            return inspect_uploaded_report(
                report_bytes=rep_bytes,
                report_filename=rep_name,
                economics_bytes=econ_bytes,
                economics_filename=econ_name,
            )

        hdr_provider = (request.headers.get("x-llm-provider") or "").strip().lower() or None
        hdr_model = (request.headers.get("x-llm-model") or "").strip() or None
        hdr_key = (request.headers.get("x-llm-api-key") or "").strip() or None
        proposal = await propose_column_mapping(
            report_bytes=rep_bytes,
            report_filename=rep_name,
            llm_provider=hdr_provider,
            llm_model=hdr_model,
            llm_api_key=hdr_key,
            settings=cfg,
        )

        if not proposal.unmapped_required_fields and proposal.sample_invariants_valid:
            try:
                base_res = inspect_uploaded_report(
                    report_bytes=rep_bytes,
                    report_filename=rep_name,
                    economics_bytes=econ_bytes,
                    economics_filename=econ_name,
                    column_mapping=proposal.simple_mapping,
                )
                merged_warnings = list(
                    dict.fromkeys([*proposal.validation_warnings, *base_res.warnings])
                )
                return base_res.model_copy(
                    update={
                        "ready_to_execute": False,
                        "needs_column_mapping_confirmation": True,
                        "proposed_column_mapping": proposal,
                        "warnings": merged_warnings,
                        "proposed_defaults_note": (
                            f"Non-standard headers ({proposal.detected_language.upper()}); "
                            "review column mapping & unit-economics defaults before running."
                        ),
                    }
                )
            except AdquantError as exc:
                proposal = proposal.model_copy(
                    update={
                        "sample_invariants_valid": False,
                        "validation_warnings": list(
                            dict.fromkeys([*proposal.validation_warnings, exc.message])
                        ),
                    }
                )

        has_econ = bool(econ_bytes is not None and econ_bytes.strip())
        return ReportInspectionResult(
            detected_format=preview.detected_format,
            report_filename=rep_name,
            row_count=preview.total_rows_sampled_from,
            start_date="1970-01-01",
            end_date="1970-01-01",
            distinct_campaigns=0,
            campaign_names=[],
            distinct_search_terms=0,
            distinct_entities=0,
            distinct_skus=0,
            thin_data_entities=0,
            thin_data_ratio=0.0,
            total_impressions=0,
            total_clicks=0,
            total_orders=0,
            total_spend_cents=0,
            total_revenue_cents=0,
            has_economics_file=has_econ,
            economics_format=None,
            economics_aligned=False,
            ready_to_execute=False,
            needs_economics_confirmation=not has_econ,
            needs_column_mapping_confirmation=True,
            proposed_column_mapping=proposal,
            proposed_defaults=DefaultEconomicsParams(),
            proposed_defaults_note=(
                "Manual column mapping adjustment required before sealing snapshot "
                "(zero database writes performed)."
            ),
            warnings=proposal.validation_warnings,
        )

    @fastapi_app.post("/v1/ingest/confirm-and-run", response_model=ConfirmAndRunResult)
    async def post_ingest_confirm_and_run_endpoint(
        request: Request,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> ConfirmAndRunResult:
        _enforce_not_synthetic_demo_only(cfg, "Custom report ingestion")
        (
            rep_bytes,
            rep_name,
            econ_bytes,
            econ_name,
            payload,
            default_econ,
            snap_name,
        ) = await _extract_tabular_request_inputs(
            request, max_upload_bytes=cfg.max_upload_bytes
        )
        await pg.get_policy(payload.baseline_policy_version)
        await pg.get_policy(payload.candidate_policy_version)
        sealed = await import_tabular_snapshot(
            report_bytes=rep_bytes,
            report_filename=rep_name,
            economics_bytes=econ_bytes,
            economics_filename=econ_name,
            default_economics=default_econ,
            snapshot_name=snap_name,
            replace=payload.replace,
            root_seed=payload.random_seed,
            column_mapping=payload.column_mapping,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
        )
        dry_run = await run_dry_run(
            DryRunRequest(
                baseline_policy_version=payload.baseline_policy_version,
                candidate_policy_version=payload.candidate_policy_version,
                snapshot_id=sealed.snapshot_id,
                random_seed=payload.random_seed,
            ),
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
        )
        cand_id = dry_run.candidate_run_id
        return ConfirmAndRunResult(
            snapshot=sealed,
            dry_run=dry_run,
            bulksheet_csv_url=f"/v1/runs/{cand_id}/export-bulksheet?format=csv",
            bulksheet_xlsx_url=f"/v1/runs/{cand_id}/export-bulksheet?format=xlsx",
        )

    @fastapi_app.post("/v1/ingest/upload", response_model=SnapshotSealSummary)
    async def post_ingest_upload_endpoint(
        request: Request,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> SnapshotSealSummary:
        return await _handle_tabular_ingest(request)

    @fastapi_app.post("/v1/ingest/csv", response_model=SnapshotSealSummary)
    async def post_ingest_csv_endpoint(
        request: Request,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> SnapshotSealSummary:
        return await _handle_tabular_ingest(request)

    @fastapi_app.post("/v1/ingest/demo")
    async def post_ingest_demo_endpoint(
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> dict[str, Any]:
        res = await seed_dataset(
            cfg,
            profile_name="demo",
            root_seed=42,
            replace=True,
            pg_repo=pg,
            ch_repo=ch,
        )
        return {
            "snapshot_id": str(res.snapshot_id),
            "profile": res.profile,
            "entity_count": res.entity_count,
            "thin_entity_count": res.thin_entity_count,
            "telemetry_row_count": res.telemetry_row_count,
            "eval_start_ts": res.eval_start_ts,
            "eval_end_ts": res.eval_end_ts,
            "checksum": res.checksum,
        }

    @fastapi_app.get("/v1/snapshots")
    async def get_snapshots_endpoint(
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[dict[str, Any]]:
        snaps = await pg.list_snapshots(limit=limit)
        scoped = [s for s in snaps if ctx.snapshot_in_scope(s)]
        return [s.model_dump(mode="json") for s in scoped]

    @fastapi_app.get("/v1/runs")
    async def get_runs_endpoint(
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
    ) -> list[dict[str, Any]]:
        runs = await pg.list_runs(limit=limit)
        if ctx.allowed_run_ids is not None:
            runs = [r for r in runs if r.run_id in ctx.allowed_run_ids]
        return [r.model_dump(mode="json") for r in runs]

    @fastapi_app.get("/v1/runs/{run_id}/decisions")
    async def get_run_decisions_endpoint(
        run_id: str,
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        primary_reason: Annotated[str | None, Query()] = None,
        campaign_id: Annotated[str | None, Query()] = None,
        search_term: Annotated[str | None, Query()] = None,
        decision_hour: Annotated[datetime | None, Query()] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=2000)] = 250,
    ) -> dict[str, Any]:
        run_uuid = validate_uuid(run_id, field_name="run_id")
        ctx.authorize_run(run_uuid)
        await pg.get_run(run_uuid)
        rows = await ch.read_bid_decisions(run_uuid)

        parsed_cid = (
            validate_uuid(campaign_id, field_name="campaign_id")
            if campaign_id is not None and campaign_id.strip()
            else None
        )
        filtered = rows
        if primary_reason is not None and primary_reason.strip():
            filtered = [r for r in filtered if r.primary_reason == primary_reason.strip()]
        if parsed_cid is not None:
            filtered = [r for r in filtered if r.campaign_id == parsed_cid]
        if search_term is not None and search_term.strip():
            needle = search_term.strip().lower()
            filtered = [r for r in filtered if needle in r.search_term.lower()]
        if decision_hour is not None:
            target_hour = ensure_utc(decision_hour)
            filtered = [r for r in filtered if ensure_utc(r.decision_hour) == target_hour]

        page = filtered[offset : offset + limit]
        return {
            "run_id": str(run_uuid),
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "items": [r.model_dump(mode="json") for r in page],
        }

    @fastapi_app.get("/v1/runs/{run_id}/export-bulksheet")
    async def get_export_bulksheet_endpoint(
        run_id: str,
        ctx: Annotated[AccessContext, Depends(get_access_context)],
        format: Annotated[Literal["csv", "xlsx"], Query()] = "csv",
        include_ineligible: Annotated[bool, Query()] = False,
    ) -> Response:
        run_uuid = validate_uuid(run_id, field_name="run_id")
        ctx.authorize_run(run_uuid)
        payload, _count = await export_run_bulksheet_bytes(
            run_uuid,
            output_format=format,
            include_ineligible=include_ineligible,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
        )
        if format == "xlsx":
            return Response(
                content=payload,
                media_type=(
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ),
                headers={
                    "Content-Disposition": (
                        f'attachment; filename="adquant_bulksheet_{run_uuid}.xlsx"'
                    )
                },
            )
        return Response(
            content=payload,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="adquant_bulksheet_{run_uuid}.csv"'
            },
        )

    @fastapi_app.get("/v1/agent/providers")
    async def get_agent_providers_endpoint() -> dict[str, Any]:
        return {
            "providers": get_providers_catalog(),
            "defaults": dict(DEFAULT_PROVIDER_MODEL),
        }

    @fastapi_app.post("/v1/agent/verify-key", response_model=VerifyKeyResponse)
    async def post_agent_verify_key_endpoint(
        body: VerifyKeyRequest,
        request: Request,
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> VerifyKeyResponse:
        header_key = request.headers.get("x-llm-api-key")
        api_key = (
            body.api_key.get_secret_value()
            if body.api_key is not None
            else (header_key.strip() if header_key else None)
        )
        return await verify_provider_key(
            provider=body.provider,
            model=body.model,
            api_key=api_key,
        )

    @fastapi_app.post("/v1/agent/ask", response_model=AgentAskResponse)
    async def post_agent_ask_endpoint(
        body: AgentAskRequest,
        request: Request,
        ctx: Annotated[AccessContext, Depends(get_access_context)],
    ) -> AgentAskResponse:
        hdr_provider = (request.headers.get("x-llm-provider") or "").strip().lower()
        hdr_model = (request.headers.get("x-llm-model") or "").strip()
        hdr_key = (request.headers.get("x-llm-api-key") or "").strip()

        updates: dict[str, Any] = {}
        if body.llm_provider == "auto" and hdr_provider in {
            "gemini",
            "openai",
            "anthropic",
            "grok",
            "deterministic",
        }:
            updates["llm_provider"] = hdr_provider
        if body.llm_model is None and hdr_model:
            updates["llm_model"] = hdr_model
        if body.llm_api_key is None and hdr_key:
            from pydantic import SecretStr

            updates["llm_api_key"] = SecretStr(hdr_key)

        effective_req = body.model_copy(update=updates) if updates else body
        return await investigate_question(
            effective_req,
            settings=cfg,
            pg_repo=pg,
            ch_repo=ch,
            access_context=ctx,
        )

    return fastapi_app


app = create_app()
