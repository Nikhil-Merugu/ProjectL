from __future__ import annotations

import hmac
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from decimal import Decimal
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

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
from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.engine import BiddingRunRequest, BiddingRunResult, run_bidding
from adquant.bidding.models import DryRunDiffReport, DryRunRequest
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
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
    return status.HTTP_503_SERVICE_UNAVAILABLE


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


def create_app(
    settings: Settings | None = None,
    *,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
    access_context_override: AccessContext | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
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
        except Exception:
            err_obj = AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "Service dependency unavailable",
                retryable=True,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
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
        _ = exc
        rid = _request_id(request)
        err_obj = AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "Service dependency unavailable",
            retryable=True,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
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

    class TabularIngestPayload(BaseModel):
        model_config = ConfigDict(extra="forbid")

        search_term_csv: str | None = None
        sku_economics_csv: str | None = None
        report_filename: str = "amazon_search_term_report.csv"
        economics_filename: str = "sku_unit_economics.csv"
        snapshot_name: str | None = None
        replace: bool = True
        use_examples: bool = False
        use_bundled_examples: bool = False
        baseline_policy_version: str = "v1"
        candidate_policy_version: str = "v2"
        random_seed: int = 42
        default_price: Decimal | None = None
        default_margin_pct: Decimal | None = None
        default_inventory_units: int | None = None
        default_avg_daily_sales: Decimal | None = None
        default_daily_budget: Decimal | None = None
        default_initial_bid: Decimal | None = None
        column_mapping: dict[str, str] | None = None

    def _parse_multipart_upload(
        content_type: str, body: bytes
    ) -> tuple[bytes | None, str, bytes | None, str, TabularIngestPayload]:
        raw_msg = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
            + body
        )
        msg = BytesParser().parsebytes(raw_msg)
        if not msg.is_multipart():
            raise AdquantError(ErrorCode.INVALID_INPUT, "Malformed multipart/form-data payload")
        raw_parts: dict[str, tuple[bytes, str | None]] = {}
        subparts = msg.get_payload()
        if isinstance(subparts, list):
            for part in subparts:
                if not isinstance(part, Message):
                    continue
                name = part.get_param("name", header="content-disposition")
                fname = part.get_filename()
                part_payload = part.get_payload(decode=True)
                if isinstance(name, str) and isinstance(part_payload, bytes):
                    raw_parts[name] = (part_payload, fname)

        def _text_field(k: str) -> str | None:
            item = raw_parts.get(k)
            return item[0].decode("utf-8").strip() if item is not None else None

        rep_entry = raw_parts.get("report_file") or raw_parts.get("search_term_file")
        econ_entry = raw_parts.get("economics_file") or raw_parts.get("sku_economics_file")
        rep_bytes = rep_entry[0] if rep_entry is not None else None
        rep_name = (
            rep_entry[1]
            if rep_entry is not None and rep_entry[1]
            else "amazon_search_term_report.csv"
        )
        econ_bytes = econ_entry[0] if econ_entry is not None else None
        econ_name = (
            econ_entry[1]
            if econ_entry is not None and econ_entry[1]
            else "sku_unit_economics.csv"
        )

        raw_col_map = _text_field("column_mapping")
        parsed_col_map: dict[str, str] | None = None
        if raw_col_map:
            try:
                loaded_map = json.loads(raw_col_map)
                if not isinstance(loaded_map, dict):
                    raise ValueError("column_mapping must be a JSON object")
                parsed_col_map = {str(k): str(v) for k, v in loaded_map.items() if v}
            except Exception as exc:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid column_mapping JSON: {exc}",
                ) from exc

        meta = TabularIngestPayload(
            search_term_csv=_text_field("search_term_csv"),
            sku_economics_csv=_text_field("sku_economics_csv"),
            snapshot_name=_text_field("snapshot_name"),
            replace=((_text_field("replace") or "true").lower() != "false"),
            use_examples=((_text_field("use_examples") or "false").lower() == "true"),
            use_bundled_examples=(
                (_text_field("use_bundled_examples") or "false").lower() == "true"
            ),
            baseline_policy_version=_text_field("baseline_policy_version") or "v1",
            candidate_policy_version=_text_field("candidate_policy_version") or "v2",
            random_seed=int(v) if (v := _text_field("random_seed")) else 42,
            default_price=(
                Decimal(v) if (v := _text_field("default_price")) else None
            ),
            default_margin_pct=(
                Decimal(v) if (v := _text_field("default_margin_pct")) else None
            ),
            default_inventory_units=(
                int(v) if (v := _text_field("default_inventory_units")) else None
            ),
            default_avg_daily_sales=(
                Decimal(v) if (v := _text_field("default_avg_daily_sales")) else None
            ),
            default_daily_budget=(
                Decimal(v) if (v := _text_field("default_daily_budget")) else None
            ),
            default_initial_bid=(
                Decimal(v) if (v := _text_field("default_initial_bid")) else None
            ),
            column_mapping=parsed_col_map,
        )
        return rep_bytes, rep_name, econ_bytes, econ_name, meta

    def _resolve_example_bytes() -> tuple[bytes, bytes]:
        repo_root = Path(__file__).resolve().parents[3]
        ex_dir = repo_root / "examples"
        str_path = ex_dir / "amazon_search_term_report.csv"
        econ_path = ex_dir / "sku_unit_economics.csv"
        if not str_path.is_file() or not econ_path.is_file():
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                "Bundled example CSV files were not found under examples/",
            )
        return str_path.read_bytes(), econ_path.read_bytes()

    async def _extract_tabular_request_inputs(
        request: Request,
    ) -> tuple[
        bytes,
        str,
        bytes | None,
        str,
        TabularIngestPayload,
        DefaultEconomicsParams,
        str | None,
    ]:
        ctype = request.headers.get("content-type", "")
        raw_body = await request.body()
        rep_bytes: bytes | None = None
        rep_name = "amazon_search_term_report.csv"
        econ_bytes: bytes | None = None
        econ_name = "sku_unit_economics.csv"

        if "multipart/form-data" in ctype.lower():
            rep_bytes, rep_name, econ_bytes, econ_name, payload = _parse_multipart_upload(
                ctype, raw_body
            )
        else:
            try:
                payload = TabularIngestPayload.model_validate(json.loads(raw_body or b"{}"))
            except Exception as exc:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT, f"Invalid ingest payload: {exc}"
                ) from exc
            rep_name = payload.report_filename
            econ_name = payload.economics_filename
            if payload.search_term_csv is not None:
                rep_bytes = payload.search_term_csv.encode("utf-8")
            if payload.sku_economics_csv is not None:
                econ_bytes = payload.sku_economics_csv.encode("utf-8")

        if payload.use_examples or payload.use_bundled_examples:
            rep_bytes, econ_bytes = _resolve_example_bytes()
            rep_name = "amazon_search_term_report.csv"
            econ_name = "sku_unit_economics.csv"
            snap_name: str | None = payload.snapshot_name or "examples-34d"
        else:
            snap_name = payload.snapshot_name

        if rep_bytes is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Missing Search Term Report upload (report_file / search_term_file)",
            )

        defaults_kwargs: dict[str, Any] = {}
        if payload.default_price is not None:
            defaults_kwargs["default_price"] = payload.default_price
        if payload.default_margin_pct is not None:
            defaults_kwargs["default_margin_pct"] = payload.default_margin_pct
        if payload.default_inventory_units is not None:
            defaults_kwargs["default_inventory_units"] = payload.default_inventory_units
        if payload.default_avg_daily_sales is not None:
            defaults_kwargs["default_avg_daily_sales"] = payload.default_avg_daily_sales
        if payload.default_daily_budget is not None:
            defaults_kwargs["default_daily_budget"] = payload.default_daily_budget
        if payload.default_initial_bid is not None:
            defaults_kwargs["default_initial_bid"] = payload.default_initial_bid
        default_econ = DefaultEconomicsParams(**defaults_kwargs)
        return rep_bytes, rep_name, econ_bytes, econ_name, payload, default_econ, snap_name

    async def _handle_tabular_ingest(request: Request) -> SnapshotSealSummary:
        (
            rep_bytes,
            rep_name,
            econ_bytes,
            econ_name,
            payload,
            default_econ,
            snap_name,
        ) = await _extract_tabular_request_inputs(request)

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
        (
            rep_bytes,
            rep_name,
            econ_bytes,
            econ_name,
            payload,
            _default_econ,
            _snap_name,
        ) = await _extract_tabular_request_inputs(request)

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
        (
            rep_bytes,
            rep_name,
            econ_bytes,
            econ_name,
            payload,
            default_econ,
            snap_name,
        ) = await _extract_tabular_request_inputs(request)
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
        _ctx: Annotated[AccessContext, Depends(get_access_context)],
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[dict[str, Any]]:
        snaps = await pg.list_snapshots(limit=limit)
        return [s.model_dump(mode="json") for s in snaps]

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
