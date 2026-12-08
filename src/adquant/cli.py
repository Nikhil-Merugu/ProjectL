import asyncio
from datetime import datetime
from typing import Annotated, Literal

import typer

from adquant.config import get_settings
from adquant.db.migrate import (
    apply_all_migrations,
    apply_clickhouse_migrations,
    apply_postgres_migrations,
)
from adquant.errors import AdquantError
from adquant.simulator.generator import seed_dataset

app = typer.Typer(
    name="adquant",
    help="Deterministic hourly bidding engine and auditable analytics CLI.",
    no_args_is_help=True,
)


@app.command()
def migrate(
    target: Annotated[
        Literal["all", "postgres", "clickhouse"],
        typer.Option("--target", help="Migration target: all, postgres, or clickhouse."),
    ] = "all",
) -> None:
    """Apply ordered SQL schema migrations idempotently."""
    settings = get_settings()
    try:
        if target == "all":
            pg_res, ch_res = apply_all_migrations(settings)
            results = [pg_res, ch_res]
        elif target == "postgres":
            results = [apply_postgres_migrations(settings)]
        else:
            results = [apply_clickhouse_migrations(settings)]
    except AdquantError as exc:
        typer.echo(f"Error [{exc.code.value}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc

    for res in results:
        typer.echo(
            f"[migrate] target={res.target} applied={res.applied} skipped={res.skipped}"
        )


@app.command()
def seed(
    profile: Literal["tiny", "demo", "full"] = typer.Option(
        "demo", "--profile", help="Dataset profile: tiny, demo, or full."
    ),
    random_seed: int = typer.Option(42, "--seed", help="Deterministic root seed."),
    replace: bool = typer.Option(
        False,
        "--replace",
        help="Replace an already-sealed snapshot in local mode.",
    ),
) -> None:
    """Generate and seal deterministic synthetic warehouse fixtures."""
    settings = get_settings()
    try:
        result = asyncio.run(
            seed_dataset(
                settings,
                profile_name=profile,
                root_seed=random_seed,
                replace=replace,
            )
        )
    except AdquantError as exc:
        typer.echo(f"Error [{exc.code.value}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"[seed] status=sealed snapshot_id={result.snapshot_id} profile={result.profile} "
        f"seed={result.root_seed}"
    )
    typer.echo(
        f"[seed] interval=[{result.warmup_start_ts}, {result.eval_end_ts}) "
        f"(eval_start={result.eval_start_ts})"
    )
    typer.echo(
        f"[seed] skus={result.sku_count} campaigns={result.campaign_count} "
        f"entities={result.entity_count} (thin={result.thin_entity_count}) "
        f"operational_rows={result.operational_row_count} "
        f"telemetry_rows={result.telemetry_row_count} shocks={result.shock_count}"
    )
    typer.echo(f"[seed] checksum={result.checksum}")


@app.command("run")
def run_bidding_cmd(
    decision_hour: Annotated[
        datetime,
        typer.Option("--hour", help="Target UTC decision hour (ISO-8601)."),
    ],
    policy_version: str = typer.Option("v1", "--policy", help="Registered policy version."),
    random_seed: int = typer.Option(42, "--seed", help="Deterministic root seed."),
) -> None:
    """Execute single-hour bid recommendations and persist audit records."""
    typer.echo(
        f"[run] hour={decision_hour.isoformat()} policy={policy_version} "
        f"seed={random_seed} (pending Phase 5)"
    )


@app.command("dry-run")
def dry_run_cmd(
    baseline: str = typer.Option("v1", "--baseline", help="Baseline policy version."),
    candidate: str = typer.Option("v2", "--candidate", help="Candidate policy version."),
    snapshot_id: str | None = typer.Option(
        None, "--snapshot", help="Frozen snapshot ID (defaults to active fixture snapshot)."
    ),
    random_seed: int = typer.Option(42, "--seed", help="Deterministic root seed."),
) -> None:
    """Replay baseline vs candidate policy on frozen historical telemetry."""
    settings = get_settings()
    resolved_snapshot = snapshot_id or settings.default_snapshot_id
    typer.echo(
        f"[dry-run] baseline={baseline} candidate={candidate} "
        f"snapshot={resolved_snapshot} seed={random_seed} (pending Phase 6)"
    )


@app.command()
def mcp(
    transport: Literal["stdio", "http"] = typer.Option(
        "stdio", "--transport", help="FastMCP transport: stdio or http."
    ),
) -> None:
    """Start the read-only FastMCP analytics server."""
    from adquant.mcp.server import run_mcp_server

    run_mcp_server(transport=transport)


if __name__ == "__main__":
    app()
