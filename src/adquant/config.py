import asyncio
import selectors
import sys
from collections.abc import Coroutine
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ADQUANT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    mode: Literal["local", "remote"] = "local"
    demo_synthetic_only: bool = False
    storage_backend: Literal["auto", "database", "session"] = "auto"
    session_file: str | None = Field(default=".adquant_local_session.json")
    default_seed: int = Field(default=42, ge=0)
    default_snapshot_id: str = Field(default="demo-v1", min_length=1)

    # PostgreSQL (Control Plane: runtime app vs. administrative migrations)
    pg_dsn: SecretStr = Field(
        default=SecretStr("postgresql://adquant_app:adquant_app@127.0.0.1:5432/adquant")
    )
    pg_migrate_dsn: SecretStr = Field(
        default=SecretStr("postgresql://adquant_migrate:adquant_migrate@127.0.0.1:5432/adquant")
    )
    pg_pool_min_size: int = Field(default=1, ge=1, le=20)
    pg_pool_max_size: int = Field(default=5, ge=1, le=50)

    # ClickHouse (Analytics & Audit Plane: separate migrate, ingest, and read-only analytics users)
    ch_host: str = Field(default="127.0.0.1", min_length=1)
    ch_port: int = Field(default=8123, ge=1, le=65535)
    ch_database: str = Field(default="adquant", min_length=1)
    ch_user: str = Field(default="adquant_ch_ingest", min_length=1)
    ch_password: SecretStr = Field(default=SecretStr("adquant_ch_ingest"))
    ch_migrate_user: str = Field(default="adquant_ch_migrate", min_length=1)
    ch_migrate_password: SecretStr = Field(default=SecretStr("adquant_ch_migrate"))
    ch_ingest_user: str = Field(default="adquant_ch_ingest", min_length=1)
    ch_ingest_password: SecretStr = Field(default=SecretStr("adquant_ch_ingest"))
    ch_analytics_user: str = Field(default="adquant_ch_analytics_ro", min_length=1)
    ch_analytics_password: SecretStr = Field(default=SecretStr("adquant_ch_analytics_ro"))
    ch_query_timeout_sec: int = Field(default=30, ge=1, le=300)
    ch_max_memory_bytes: int = Field(default=2_147_483_648, ge=1_048_576)
    ch_batch_size: int = Field(default=50_000, ge=1, le=200_000)

    # API & MCP Transports
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    mcp_host: str = Field(default="127.0.0.1")
    mcp_port: int = Field(default=8001, ge=1, le=65535)
    remote_auth_token: SecretStr | None = None

    # Investigative AI Agent (optional; local deterministic planner used when unset)
    llm_api_key: SecretStr | None = None
    llm_provider: Literal["auto", "openai", "anthropic", "gemini", "grok"] = "auto"
    llm_model: str | None = None

    @model_validator(mode="after")
    def validate_mode_security(self) -> "Settings":
        if self.pg_pool_min_size > self.pg_pool_max_size:
            raise ValueError("pg_pool_min_size cannot exceed pg_pool_max_size")
        if self.mode == "remote" and (
            self.remote_auth_token is None
            or not self.remote_auth_token.get_secret_value().strip()
        ):
            raise ValueError("remote_auth_token is required when mode='remote'")
        return self


def run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine using SelectorEventLoop on Windows for psycopg compatibility."""
    if sys.platform == "win32":
        return asyncio.run(
            coro,
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    return asyncio.run(coro)


def resolve_project_dir(folder: str) -> Path:
    """Resolve top-level repo asset directories across editable and container installs."""
    resolved = Path(__file__).resolve()
    candidates: list[Path] = []
    if len(resolved.parents) > 2:
        candidates.append(resolved.parents[2] / folder)
    candidates.extend([Path.cwd() / folder, Path("/app") / folder])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
