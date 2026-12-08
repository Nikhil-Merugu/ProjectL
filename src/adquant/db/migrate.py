from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import clickhouse_connect
import psycopg

from adquant.config import Settings
from adquant.errors import AdquantError, ErrorCode


@dataclass(frozen=True, slots=True)
class MigrationFile:
    version: str
    path: Path
    checksum: str
    sql: str


@dataclass(frozen=True, slots=True)
class MigrationResult:
    target: Literal["postgres", "clickhouse"]
    applied: list[str]
    skipped: list[str]


def default_migrations_root() -> Path:
    return Path(__file__).resolve().parents[3] / "migrations"


def discover_migrations(directory: Path) -> list[MigrationFile]:
    if not directory.exists():
        return []
    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix == ".sql"),
        key=lambda p: p.name,
    )
    result: list[MigrationFile] = []
    for path in files:
        sql = path.read_text(encoding="utf-8")
        checksum = hashlib.sha256(sql.encode("utf-8")).hexdigest()
        result.append(MigrationFile(version=path.name, path=path, checksum=checksum, sql=sql))
    return result


def split_sql_statements(sql: str) -> list[str]:
    """Split a SQL script into individual statements, preserving comments, quotes, and $$ blocks."""
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    dollar_tag: str | None = None

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if dollar_tag is not None:
            if sql.startswith(dollar_tag, i):
                buf.append(dollar_tag)
                i += len(dollar_tag)
                dollar_tag = None
                continue
            buf.append(ch)
            i += 1
            continue

        if in_single:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue

        if in_double:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            buf.append(ch)
            buf.append(nxt)
            in_line_comment = True
            i += 2
            continue

        if ch == "/" and nxt == "*":
            buf.append(ch)
            buf.append(nxt)
            in_block_comment = True
            i += 2
            continue

        if ch == "'":
            buf.append(ch)
            in_single = True
            i += 1
            continue

        if ch == '"':
            buf.append(ch)
            in_double = True
            i += 1
            continue

        if ch == "$":
            end_tag = sql.find("$", i + 1)
            if end_tag != -1:
                candidate = sql[i : end_tag + 1]
                inner = candidate[1:-1]
                if inner == "" or inner.replace("_", "").isalnum():
                    dollar_tag = candidate
                    buf.append(candidate)
                    i = end_tag + 1
                    continue

        if ch == ";":
            stmt = "".join(buf).strip()
            if _has_executable_sql(stmt):
                statements.append(stmt)
            buf.clear()
            i += 1
            continue

        buf.append(ch)
        i += 1

    trailing = "".join(buf).strip()
    if _has_executable_sql(trailing):
        statements.append(trailing)
    return statements


def _has_executable_sql(stmt: str) -> bool:
    for line in stmt.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("--"):
            return True
    return False


def apply_postgres_migrations(
    settings: Settings,
    migrations_dir: Path | None = None,
) -> MigrationResult:
    pg_dir = migrations_dir or (default_migrations_root() / "postgres")
    migrations = discover_migrations(pg_dir)
    applied: list[str] = []
    skipped: list[str] = []

    try:
        with psycopg.connect(settings.pg_migrate_dsn.get_secret_value()) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version TEXT PRIMARY KEY,
                        checksum TEXT NOT NULL,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
            conn.commit()

            with conn.cursor() as cur:
                cur.execute("SELECT version, checksum FROM schema_migrations")
                existing = {row[0]: row[1] for row in cur.fetchall()}

            for mig in migrations:
                if mig.version in existing:
                    if existing[mig.version] != mig.checksum:
                        raise AdquantError(
                            ErrorCode.INVALID_INPUT,
                            f"PostgreSQL migration {mig.version} checksum mismatch; "
                            "create a new migration instead of modifying deployed SQL.",
                            details={"version": mig.version},
                        )
                    skipped.append(mig.version)
                    continue

                with conn.transaction(), conn.cursor() as cur:
                    for stmt in split_sql_statements(mig.sql):
                        cur.execute(stmt.encode("utf-8"))
                    cur.execute(
                        "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                        (mig.version, mig.checksum),
                    )
                applied.append(mig.version)
    except AdquantError:
        raise
    except psycopg.Error as exc:
        raise AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            f"PostgreSQL migration failed: {exc.__class__.__name__}",
            retryable=True,
        ) from exc

    return MigrationResult(target="postgres", applied=applied, skipped=skipped)


def apply_clickhouse_migrations(
    settings: Settings,
    migrations_dir: Path | None = None,
) -> MigrationResult:
    ch_dir = migrations_dir or (default_migrations_root() / "clickhouse")
    migrations = discover_migrations(ch_dir)
    applied: list[str] = []
    skipped: list[str] = []

    client = None
    try:
        client = clickhouse_connect.get_client(
            host=settings.ch_host,
            port=settings.ch_port,
            username=settings.ch_migrate_user,
            password=settings.ch_migrate_password.get_secret_value(),
            database=settings.ch_database,
            connect_timeout=settings.ch_query_timeout_sec,
            send_receive_timeout=settings.ch_query_timeout_sec,
        )
        client.command(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version String,
                checksum String,
                applied_at DateTime64(3, 'UTC')
            ) ENGINE = MergeTree
            ORDER BY (version)
            """
        )
        existing_res = client.query("SELECT version, checksum FROM schema_migrations")
        existing = {str(row[0]): str(row[1]) for row in existing_res.result_rows}

        for mig in migrations:
            if mig.version in existing:
                if existing[mig.version] != mig.checksum:
                    raise AdquantError(
                        ErrorCode.INVALID_INPUT,
                        f"ClickHouse migration {mig.version} checksum mismatch; "
                        "create a new migration instead of modifying deployed SQL.",
                        details={"version": mig.version},
                    )
                skipped.append(mig.version)
                continue

            for stmt in split_sql_statements(mig.sql):
                client.command(stmt)

            client.insert(
                "schema_migrations",
                [[mig.version, mig.checksum, datetime.now(UTC)]],
                column_names=["version", "checksum", "applied_at"],
            )
            applied.append(mig.version)
    except AdquantError:
        raise
    except Exception as exc:
        raise AdquantError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            f"ClickHouse migration failed: {exc.__class__.__name__}",
            retryable=True,
        ) from exc
    finally:
        if client is not None:
            client.close()

    return MigrationResult(target="clickhouse", applied=applied, skipped=skipped)


def apply_all_migrations(
    settings: Settings,
    migrations_root: Path | None = None,
) -> tuple[MigrationResult, MigrationResult]:
    root = migrations_root or default_migrations_root()
    pg_res = apply_postgres_migrations(settings, root / "postgres")
    ch_res = apply_clickhouse_migrations(settings, root / "clickhouse")
    return pg_res, ch_res
