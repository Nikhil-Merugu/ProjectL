from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.postgres import PostgresRepository


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    pg_repo = PostgresRepository(cfg)
    ch_repo = ClickHouseRepository(cfg)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        await pg_repo.open()
        ch_repo.open()
        app_instance.state.settings = cfg
        app_instance.state.pg_repo = pg_repo
        app_instance.state.ch_repo = ch_repo
        try:
            yield
        finally:
            ch_repo.close()
            await pg_repo.close()

    fastapi_app = FastAPI(
        title="adquant",
        version="0.1.0",
        description="Deterministic algorithmic bidding and auditable analytics API.",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @fastapi_app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        pg_ok = await pg_repo.ping_and_check_migrations()
        ch_ok = await ch_repo.ping_and_check_migrations()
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

    return fastapi_app


app = create_app()
