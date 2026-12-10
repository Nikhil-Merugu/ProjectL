import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import typer

from adquant.agent.investigator import investigate_question
from adquant.agent.models import AgentAskRequest
from adquant.bidding.dry_run import run_dry_run
from adquant.bidding.engine import BiddingRunRequest, run_bidding
from adquant.bidding.models import DryRunRequest
from adquant.config import get_settings, run_async
from adquant.db.migrate import (
    apply_all_migrations,
    apply_clickhouse_migrations,
    apply_postgres_migrations,
)
from adquant.errors import AdquantError
from adquant.ingest.bulksheet_exporter import export_run_bulksheet_bytes
from adquant.ingest.csv_importer import import_tabular_snapshot
from adquant.ingest.models import DefaultEconomicsParams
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
        result = run_async(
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
        res = run_async(run_bidding(req, settings=settings))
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
        report = run_async(run_dry_run(req, settings=settings))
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
        res = run_async(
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
        res = run_async(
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
        res = run_async(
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


def _run_import_tabular(
    *,
    report_path: Path,
    economics_path: Path | None,
    snapshot_label: str | None,
    replace: bool,
    default_price: float = 49.99,
    default_margin_pct: float = 40.0,
    default_inventory: int = 120,
    default_daily_budget: float = 100.0,
) -> None:
    settings = get_settings()
    if not report_path.is_file():
        typer.echo(f"Error [INVALID_INPUT]: Report file '{report_path}' does not exist", err=True)
        raise typer.Exit(code=1)
    if economics_path is not None and not economics_path.is_file():
        typer.echo(
            f"Error [INVALID_INPUT]: Economics file '{economics_path}' does not exist", err=True
        )
        raise typer.Exit(code=1)

    defaults = DefaultEconomicsParams(
        default_price=Decimal(str(default_price)),
        default_margin_pct=Decimal(str(default_margin_pct)),
        default_inventory_units=default_inventory,
        default_daily_budget=Decimal(str(default_daily_budget)),
    )
    try:
        econ_name = (
            economics_path.name if economics_path is not None else "sku_unit_economics.csv"
        )
        res = run_async(
            import_tabular_snapshot(
                report_bytes=report_path.read_bytes(),
                report_filename=report_path.name,
                economics_bytes=economics_path.read_bytes() if economics_path is not None else None,
                economics_filename=econ_name,
                default_economics=defaults,
                snapshot_name=snapshot_label,
                replace=replace,
                settings=settings,
            )
        )
    except AdquantError as exc:
        typer.echo(f"Error [{exc.code.value}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))


@app.command("import-file")
def import_file_cmd(
    report: Annotated[
        Path,
        typer.Option("--report", help="Amazon SP Search Term Report path (.csv or .xlsx)."),
    ],
    economics: Annotated[
        Path | None,
        typer.Option("--economics", help="Optional SKU unit economics path (.csv or .xlsx)."),
    ] = None,
    snapshot_name: Annotated[
        str | None,
        typer.Option("--snapshot", help="Optional snapshot label."),
    ] = None,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace/--no-replace", help="Overwrite identical snapshot if already sealed."
        ),
    ] = True,
    default_price: Annotated[
        float,
        typer.Option("--default-price", help="Fallback unit price ($) if economics omitted."),
    ] = 49.99,
    default_margin_pct: Annotated[
        float,
        typer.Option("--default-margin-pct", help="Fallback margin (%) if economics omitted."),
    ] = 40.0,
    default_inventory: Annotated[
        int,
        typer.Option("--default-inventory", help="Fallback inventory units if economics omitted."),
    ] = 120,
    default_daily_budget: Annotated[
        float,
        typer.Option(
            "--default-daily-budget", help="Fallback daily budget ($) if economics omitted."
        ),
    ] = 100.0,
) -> None:
    """Import .csv or .xlsx Amazon Search Term Report + optional SKU economics into a snapshot."""
    _run_import_tabular(
        report_path=report,
        economics_path=economics,
        snapshot_label=snapshot_name,
        replace=replace,
        default_price=default_price,
        default_margin_pct=default_margin_pct,
        default_inventory=default_inventory,
        default_daily_budget=default_daily_budget,
    )


@app.command("import-csv")
def import_csv_cmd(
    report: Annotated[
        Path | None,
        typer.Option(
            "--report", "--search-terms", help="Amazon SP Search Term Report (.csv or .xlsx)."
        ),
    ] = None,
    economics: Annotated[
        Path | None,
        typer.Option("--economics", help="Optional SKU unit economics (.csv or .xlsx)."),
    ] = None,
    snapshot_name: Annotated[
        str | None,
        typer.Option("--snapshot", "--name", help="Optional snapshot label."),
    ] = None,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace/--no-replace", help="Overwrite identical snapshot if already sealed."
        ),
    ] = True,
) -> None:
    """Backward-compatible alias for import-file (.csv / .xlsx)."""
    if report is None:
        typer.echo("Error [INVALID_INPUT]: Specify --report / --search-terms path", err=True)
        raise typer.Exit(code=1)
    _run_import_tabular(
        report_path=report,
        economics_path=economics,
        snapshot_label=snapshot_name,
        replace=replace,
    )


@app.command("export-bulksheet")
def export_bulksheet_cmd(
    run_id: Annotated[str, typer.Option("--run-id", help="Completed run UUID.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "--out", help="Output file path (.csv or .xlsx)."),
    ] = None,
    output_format: Annotated[
        Literal["csv", "xlsx"],
        typer.Option("--format", help="Export format: csv or xlsx."),
    ] = "csv",
    include_ineligible: Annotated[
        bool,
        typer.Option("--include-ineligible", help="Include ineligible Skipped rows."),
    ] = False,
) -> None:
    """Export a completed bidding or dry-run execution into an Amazon Bulksheet (.csv / .xlsx)."""
    settings = get_settings()
    try:
        parsed_run = UUID(run_id)
    except ValueError as exc:
        typer.echo(f"Error [INVALID_INPUT]: Invalid run UUID '{run_id}'", err=True)
        raise typer.Exit(code=1) from exc

    resolved_fmt: Literal["csv", "xlsx"] = output_format
    if output is not None and output.suffix.lower() == ".xlsx":
        resolved_fmt = "xlsx"

    try:
        payload, count = run_async(
            export_run_bulksheet_bytes(
                parsed_run,
                output_format=resolved_fmt,
                include_ineligible=include_ineligible,
                settings=settings,
            )
        )
    except AdquantError as exc:
        typer.echo(f"Error [{exc.code.value}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc

    if output is not None:
        output.write_bytes(payload)
        typer.echo(f"[export-bulksheet] wrote {count} rows ({resolved_fmt}) to {output}")
    elif resolved_fmt == "xlsx":
        typer.echo("Error [INVALID_INPUT]: --output path is required when --format=xlsx", err=True)
        raise typer.Exit(code=1)
    else:
        typer.echo(payload.decode("utf-8"), nl=False)


@app.command()
def ask(
    question_arg: Annotated[
        str | None,
        typer.Argument(help="Natural-language investigation question."),
    ] = None,
    question_opt: Annotated[
        str | None,
        typer.Option("--question", "-q", help="Natural-language question (alternative flag)."),
    ] = None,
    snapshot_id: Annotated[
        str | None, typer.Option("--snapshot", help="Optional sealed snapshot UUID.")
    ] = None,
    campaign_id: Annotated[
        str | None, typer.Option("--campaign-id", help="Optional campaign UUID.")
    ] = None,
    sku_id: Annotated[str | None, typer.Option("--sku-id", help="Optional SKU ID.")] = None,
    search_term: Annotated[
        str | None, typer.Option("--search-term", help="Optional literal search term.")
    ] = None,
    decision_hour: Annotated[
        str | None, typer.Option("--hour", help="Optional UTC decision hour.")
    ] = None,
    baseline_run_id: Annotated[
        str | None, typer.Option("--baseline-run-id", help="Optional baseline run UUID.")
    ] = None,
    candidate_run_id: Annotated[
        str | None, typer.Option("--candidate-run-id", help="Optional candidate run UUID.")
    ] = None,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Optional run UUID.")] = None,
    mode: Annotated[
        Literal["auto", "openai", "anthropic", "gemini", "deterministic"],
        typer.Option(
            "--mode",
            help="Backend mode: auto, deterministic, openai, anthropic, or gemini.",
        ),
    ] = "auto",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit full structured JSON payload instead of summary table."),
    ] = False,
) -> None:
    """Query the MCP-backed investigative assistant."""
    resolved_q = (question_arg or question_opt or "").strip()
    if not resolved_q:
        typer.echo("Error [INVALID_INPUT]: Provide a question argument or --question", err=True)
        raise typer.Exit(code=1)

    settings = get_settings()
    res = run_async(
        investigate_question(
            AgentAskRequest(
                question=resolved_q,
                snapshot_id=snapshot_id,
                campaign_id=campaign_id,
                sku_id=sku_id,
                search_term=search_term,
                decision_hour=decision_hour,
                baseline_run_id=baseline_run_id,
                candidate_run_id=candidate_run_id,
                run_id=run_id,
                llm_provider=mode,
            ),
            settings=settings,
        )
    )
    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))
        return

    typer.echo(f"[{res.execution_mode} | provider={res.provider}]")
    typer.echo(res.answer)
    if res.tool_traces:
        typer.echo("\nMCP Tool Traces:")
        typer.echo("Step | Tool | Status | Duration (ms)")
        typer.echo("-----|------|--------|--------------")
        for tr in res.tool_traces:
            typer.echo(f"{tr.step_index} | {tr.tool_name} | {tr.status} | {tr.duration_ms:.2f}")


@app.command("calibrate")
def calibrate_command(
    snapshot: Annotated[
        str | None,
        typer.Option(
            "--snapshot",
            help="Sealed snapshot UUID (or omit / 'demo-v1' for latest sealed snapshot).",
        ),
    ] = None,
    split_ratio: Annotated[
        float,
        typer.Option("--split-ratio", help="Chronological train split ratio (default 0.7)."),
    ] = 0.7,
    thin_threshold: Annotated[
        int,
        typer.Option("--thin-threshold", help="Thin-data training click cutoff (default 10)."),
    ] = 10,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON report instead of summary table."),
    ] = False,
) -> None:
    """Evaluate out-of-sample CVR calibration vs. naive orders/clicks baseline."""
    from adquant.bidding.calibration import evaluate_cvr_calibration

    settings = get_settings()
    snap_uuid: UUID | None = None
    if snapshot is not None and snapshot.strip():
        try:
            snap_uuid = UUID(snapshot.strip())
        except ValueError:
            snap_uuid = None

    try:
        report = run_async(
            evaluate_cvr_calibration(
                snapshot_id=snap_uuid,
                split_ratio=split_ratio,
                thin_click_threshold=thin_threshold,
                settings=settings,
            )
        )
    except AdquantError as exc:
        typer.echo(f"Error [{exc.code.value}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
        return

    typer.echo(
        f"Out-of-Sample CVR Holdout Calibration | snapshot={report.snapshot_id} "
        f"({report.profile}) | split={report.split_ratio:.0%}"
    )
    typer.echo(
        f"Train: [{report.train_start_ts.isoformat()}, {report.split_ts.isoformat()}) | "
        f"Holdout: [{report.split_ts.isoformat()}, {report.holdout_end_ts.isoformat()})"
    )
    typer.echo(
        f"Evaluated Entities: {report.evaluated_entity_count} "
        f"(Thin <{report.thin_click_threshold} clicks: {report.thin_entity_count}, "
        f"High-Volume: {report.high_volume_entity_count}) | "
        f"Holdout Clicks: {report.total_holdout_clicks:,}"
    )
    typer.echo(
        "\nModel                               | All Brier | All LogLoss | All ECE  | "
        "Thin Brier | Thin LogLoss | Thin ECE"
    )
    typer.echo(
        "------------------------------------+-----------+-------------+----------+"
        "------------+--------------+---------"
    )
    for m in report.models:
        a = m.all_entities
        t = m.thin_data
        typer.echo(
            f"{m.display_label:<35} | {a.brier_score:>9.6f} | {a.log_loss:>11.6f} | "
            f"{a.ece:>8.6f} | {t.brier_score:>10.6f} | {t.log_loss:>12.6f} | {t.ece:>8.6f}"
        )
    typer.echo("\nRelative Error Reduction vs. Naive Empirical (orders / clicks):")
    for imp in report.improvements_vs_naive:
        typer.echo(
            f"  - {imp.model_name}: Thin Brier {imp.thin_brier_reduction_pct:+.2f}%, "
            f"Thin Log-Loss {imp.thin_log_loss_reduction_pct:+.2f}%, "
            f"Thin Win-Rate {imp.thin_entity_win_rate_pct:.1f}% | "
            f"All Brier {imp.all_brier_reduction_pct:+.2f}%, "
            f"All Log-Loss {imp.all_log_loss_reduction_pct:+.2f}%"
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


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (default loopback)."),
    port: int = typer.Option(8000, "--port", help="HTTP port for the Web UI and REST API."),
) -> None:
    """Start the Web UI and REST API locally (uses local session storage when DBs are offline)."""
    import uvicorn

    from adquant.db.local_session import should_use_local_session

    settings = get_settings()
    backend = "local_session" if should_use_local_session(settings) else "database"
    typer.echo(
        f"[serve] starting adquant at http://{host}:{port}/ "
        f"(storage_backend={backend}, session_file={settings.session_file})"
    )
    uvicorn.run("adquant.api.main:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
