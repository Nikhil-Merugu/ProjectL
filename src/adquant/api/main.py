from __future__ import annotations

import hmac
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from adquant.bidding.dry_run import compare_existing_dry_runs, run_dry_run
from adquant.bidding.engine import BiddingRunRequest, BiddingRunResult, run_bidding
from adquant.bidding.models import DryRunDiffReport, DryRunRequest
from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.metrics.anomalies import DEFAULT_ANOMALY_THRESHOLD_SIGMA, detect_spend_anomalies
from adquant.metrics.attribution import explain_bid
from adquant.metrics.models import (
    BidExplanationResult,
    ProfitabilityResult,
    SpendAnomalyResult,
)
from adquant.metrics.semantic_layer import get_campaign_profitability
from adquant.metrics.validators import AccessContext, validate_uuid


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
    pg = pg_repo if pg_repo is not None else PostgresRepository(cfg)
    ch = ch_repo if ch_repo is not None else ClickHouseRepository(cfg)
    owns_pg = pg_repo is None
    owns_ch = ch_repo is None

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if owns_pg:
            await pg.open()
        if owns_ch:
            ch.open()
        app_instance.state.settings = cfg
        app_instance.state.pg_repo = pg
        app_instance.state.ch_repo = ch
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
                content={"status": "ready", "postgres": "ready", "clickhouse": "ready"},
            )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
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

    return fastapi_app


app = create_app()
