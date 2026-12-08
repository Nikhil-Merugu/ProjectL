import asyncio
import json
from datetime import UTC, date, datetime
from typing import Annotated, Literal
from uuid import UUID

import typer

from adquant.bidding.dry_run import run_dry_run
from adquant.bidding.engine import BiddingRunRequest, run_bidding
from adquant.bidding.models import DryRunRequest
from adquant.config import get_settings
from adquant.db.migrate import (
    apply_all_migrations,
    apply_clickhouse_migrations,
    apply_postgres_migrations,
)
from adquant.errors import AdquantError
from adquant.metrics.anomalies import DEFAULT_ANOMALY_THRESHOLD_SIGMA, detect_spend_anomalies
from adquant.metrics.attribution import explain_bid
from adquant.metrics.semantic_layer import get_campaign_profitability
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
    snapshot_id: str | None = typer.Option(
        None, "--snapshot", help="Sealed snapshot UUID (defaults to latest sealed snapshot)."
    ),
    idempotency_key: str | None = typer.Option(
        None, "--idempotency-key", help="Optional request deduplication key."
    ),
) -> None:
    """Execute single-hour bid recommendations and persist audit records."""
    settings = get_settings()
    hour_utc = (
        decision_hour if decision_hour.tzinfo is not None else decision_hour.replace(tzinfo=UTC)
    )
    parsed_snap: UUID | None = None
    if snapshot_id is not None:
        try:
            parsed_snap = UUID(snapshot_id)
        except ValueError as exc:
            typer.echo(f"Error [INVALID_INPUT]: Invalid snapshot UUID '{snapshot_id}'", err=True)
            raise typer.Exit(code=1) from exc

    try:
        req = BiddingRunRequest(
            decision_hour=hour_utc,
            policy_version=policy_version,
            snapshot_id=parsed_snap,
            random_seed=random_seed,
            idempotency_key=idempotency_key,
        )
        res = asyncio.run(run_bidding(req, settings=settings))
    except (AdquantError, ValueError) as exc:
        msg = (
            f"Error [{exc.code.value}]: {exc.message}"
            if isinstance(exc, AdquantError)
            else f"Error [INVALID_INPUT]: {exc}"
        )
        typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"[run] status={res.status} mode={res.execution_mode} run_id={res.run_id} "
        f"snapshot_id={res.snapshot_id} policy={res.policy_version}"
    )
    typer.echo(
        f"[run] hour={res.decision_hour.isoformat()} evaluated={res.entities_evaluated} "
        f"persisted={res.decisions_persisted} non_actionable={res.non_actionable_count} "
        f"idempotent_replay={res.idempotent_replay}"
    )
    typer.echo(f"[run] primary_reasons={res.primary_reason_histogram}")
    typer.echo(f"[run] checksum={res.decision_checksum}")


@app.command("dry-run")
def dry_run_cmd(
    baseline: str = typer.Option("v1", "--baseline", help="Baseline policy version."),
    candidate: str = typer.Option("v2", "--candidate", help="Candidate policy version."),
    start_ts: Annotated[
        datetime | None,
        typer.Option(
            "--start",
            help="Replay start UTC hour (ISO-8601; defaults to snapshot eval_start_ts).",
        ),
    ] = None,
    end_ts: Annotated[
        datetime | None,
        typer.Option(
            "--end",
            help="Replay end-exclusive UTC hour (ISO-8601; defaults to snapshot eval_end_ts).",
        ),
    ] = None,
    snapshot_id: str | None = typer.Option(
        None, "--snapshot", help="Sealed snapshot UUID (defaults to latest sealed snapshot)."
    ),
    random_seed: int = typer.Option(42, "--seed", help="Deterministic root seed."),
    idempotency_key: str | None = typer.Option(
        None, "--idempotency-key", help="Optional request deduplication key."
    ),
) -> None:
    """Replay baseline vs candidate policy on frozen historical telemetry."""
    settings = get_settings()
    parsed_snap: UUID | None = None
    if snapshot_id is not None:
        try:
            parsed_snap = UUID(snapshot_id)
        except ValueError as exc:
            typer.echo(f"Error [INVALID_INPUT]: Invalid snapshot UUID '{snapshot_id}'", err=True)
            raise typer.Exit(code=1) from exc

    start_utc = (
        (start_ts if start_ts.tzinfo is not None else start_ts.replace(tzinfo=UTC))
        if start_ts is not None
        else None
    )
    end_utc = (
        (end_ts if end_ts.tzinfo is not None else end_ts.replace(tzinfo=UTC))
        if end_ts is not None
        else None
    )

    try:
        req = DryRunRequest(
            baseline_policy_version=baseline,
            candidate_policy_version=candidate,
            start_ts=start_utc,
            end_ts=end_utc,
            snapshot_id=parsed_snap,
            random_seed=random_seed,
            idempotency_key=idempotency_key,
        )
        report = asyncio.run(run_dry_run(req, settings=settings))
    except (AdquantError, ValueError) as exc:
        msg = (
            f"Error [{exc.code.value}]: {exc.message}"
            if isinstance(exc, AdquantError)
            else f"Error [INVALID_INPUT]: {exc}"
        )
        typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"[dry-run] status={report.status} mode={report.replay_mode} "
        f"comparison_run_id={report.comparison_run_id}"
    )
    typer.echo(
        f"[dry-run] snapshot_id={report.snapshot_id} "
        f"interval=[{report.start_ts.isoformat()}, {report.end_ts.isoformat()})"
    )
    typer.echo(
        f"[dry-run] baseline={report.baseline_policy_version} "
        f"(run_id={report.baseline_run_id}) vs "
        f"candidate={report.candidate_policy_version} (run_id={report.candidate_run_id})"
    )
    typer.echo(
        f"[dry-run] entities={report.entity_count} decisions={report.decision_count} "
        f"changed={report.changed_decision_count}"
    )
    typer.echo(f"[dry-run] baseline_reasons={report.baseline_reason_histogram}")
    typer.echo(f"[dry-run] candidate_reasons={report.candidate_reason_histogram}")
    typer.echo(
        f"[dry-run] bid_delta_cents: mean={report.bid_delta_summary.mean_delta_cents} "
        f"median={report.bid_delta_summary.median_delta_cents} "
        f"p95={report.bid_delta_summary.p95_delta_cents} "
        f"max_abs={report.bid_delta_summary.max_abs_delta_cents}"
    )
    if report.top_divergences:
        typer.echo(f"[dry-run] top_divergences (showing {len(report.top_divergences)}):")
        for idx, item in enumerate(report.top_divergences[:5], start=1):
            typer.echo(
                f"  {idx}. {item.decision_hour.isoformat()} campaign={item.campaign_id} "
                f"term={item.search_term!r} baseline={item.baseline_final_bid_cents}c "
                f"candidate={item.candidate_final_bid_cents}c delta={item.bid_delta_cents:+d}c "
                f"({item.baseline_reason_code} -> {item.candidate_reason_code})"
            )
    else:
        typer.echo("[dry-run] top_divergences: none (zero divergence)")
    typer.echo(
        f"[dry-run] projection_status={report.projection_status} "
        f"reason={report.projection_reason!r}"
    )
    typer.echo(
        f"[dry-run] canonical_digest={report.canonical_digest} "
        f"total_ms={report.timings.total_ms}"
    )


@app.command()
def profitability(
    campaign_id: str = typer.Option(..., "--campaign-id", help="Target campaign UUID."),
    start_ts: Annotated[
        datetime | None,
        typer.Option("--start", help="UTC interval start (ISO-8601)."),
    ] = None,
    end_ts: Annotated[
        datetime | None,
        typer.Option("--end", help="UTC interval end-exclusive (ISO-8601)."),
    ] = None,
    start_date: str | None = typer.Option(
        None, "--start-date", help="Inclusive start date (YYYY-MM-DD)."
    ),
    end_date: str | None = typer.Option(
        None, "--end-date", help="Inclusive end date (YYYY-MM-DD)."
    ),
    snapshot_id: str | None = typer.Option(
        None, "--snapshot", help="Optional sealed snapshot UUID."
    ),
) -> None:
    """Inspect deterministic Decimal campaign profitability metrics."""
    settings = get_settings()
    try:
        s_date = date.fromisoformat(start_date) if start_date is not None else None
        e_date = date.fromisoformat(end_date) if end_date is not None else None
        s_utc = (
            (start_ts if start_ts.tzinfo is not None else start_ts.replace(tzinfo=UTC))
            if start_ts is not None
            else None
        )
        e_utc = (
            (end_ts if end_ts.tzinfo is not None else end_ts.replace(tzinfo=UTC))
            if end_ts is not None
            else None
        )
        res = asyncio.run(
            get_campaign_profitability(
                campaign_id=campaign_id,
                start_ts=s_utc,
                end_ts=e_utc,
                start_date=s_date,
                end_date=e_date,
                snapshot_id=snapshot_id,
                settings=settings,
            )
        )
    except (AdquantError, ValueError) as exc:
        msg = (
            f"Error [{exc.code.value}]: {exc.message}"
            if isinstance(exc, AdquantError)
            else f"Error [INVALID_INPUT]: {exc}"
        )
        typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))


@app.command("explain-bid")
def explain_bid_cmd(
    sku_id: str = typer.Option(..., "--sku", help="SKU identifier."),
    search_term: str = typer.Option(..., "--term", help="Literal case-sensitive search term."),
    decision_hour: Annotated[
        datetime,
        typer.Option("--hour", help="Target UTC decision hour (ISO-8601)."),
    ] = ...,  # type: ignore[assignment]
    campaign_id: str | None = typer.Option(
        None, "--campaign-id", help="Optional campaign UUID disambiguator."
    ),
    run_id: str | None = typer.Option(
        None, "--run-id", help="Optional run UUID disambiguator."
    ),
) -> None:
    """Reconstruct exact stored mathematical and guardrail trace for a bid decision."""
    settings = get_settings()
    hour_utc = (
        decision_hour if decision_hour.tzinfo is not None else decision_hour.replace(tzinfo=UTC)
    )
    try:
        res = asyncio.run(
            explain_bid(
                sku_id=sku_id,
                search_term=search_term,
                decision_hour=hour_utc,
                campaign_id=campaign_id,
                run_id=run_id,
                settings=settings,
            )
        )
    except (AdquantError, ValueError) as exc:
        msg = (
            f"Error [{exc.code.value}]: {exc.message}"
            if isinstance(exc, AdquantError)
            else f"Error [INVALID_INPUT]: {exc}"
        )
        typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))


@app.command()
def anomalies(
    campaign_id: str = typer.Option(..., "--campaign-id", help="Target campaign UUID."),
    start_ts: Annotated[
        datetime | None,
        typer.Option("--start", help="UTC interval start (ISO-8601)."),
    ] = None,
    end_ts: Annotated[
        datetime | None,
        typer.Option("--end", help="UTC interval end-exclusive (ISO-8601)."),
    ] = None,
    start_date: str | None = typer.Option(
        None, "--start-date", help="Inclusive start date (YYYY-MM-DD)."
    ),
    end_date: str | None = typer.Option(
        None, "--end-date", help="Inclusive end date (YYYY-MM-DD)."
    ),
    threshold_sigma: float = typer.Option(
        DEFAULT_ANOMALY_THRESHOLD_SIGMA,
        "--threshold",
        help="Positive z-score threshold (default 2.5).",
    ),
    snapshot_id: str | None = typer.Option(
        None, "--snapshot", help="Optional sealed snapshot UUID."
    ),
) -> None:
    """Detect positive spend and effective CPC anomalies against 14-day same-hour baselines."""
    settings = get_settings()
    try:
        s_date = date.fromisoformat(start_date) if start_date is not None else None
        e_date = date.fromisoformat(end_date) if end_date is not None else None
        s_utc = (
            (start_ts if start_ts.tzinfo is not None else start_ts.replace(tzinfo=UTC))
            if start_ts is not None
            else None
        )
        e_utc = (
            (end_ts if end_ts.tzinfo is not None else end_ts.replace(tzinfo=UTC))
            if end_ts is not None
            else None
        )
        res = asyncio.run(
            detect_spend_anomalies(
                campaign_id=campaign_id,
                start_ts=s_utc,
                end_ts=e_utc,
                start_date=s_date,
                end_date=e_date,
                threshold_sigma=threshold_sigma,
                snapshot_id=snapshot_id,
                settings=settings,
            )
        )
    except (AdquantError, ValueError) as exc:
        msg = (
            f"Error [{exc.code.value}]: {exc.message}"
            if isinstance(exc, AdquantError)
            else f"Error [INVALID_INPUT]: {exc}"
        )
        typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))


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
