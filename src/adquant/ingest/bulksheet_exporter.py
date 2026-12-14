from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal
from uuid import UUID

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import BidDecisionRow
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode

BULKSHEET_COLUMNS: tuple[str, ...] = (
    "Product",
    "Entity",
    "Operation",
    "Campaign ID",
    "Campaign Name",
    "Ad Group Name",
    "Customer Search Term",
    "Previous Bid",
    "Bid",
    "Bid Delta",
    "Primary Reason",
    "Triggered Guardrails",
    "Selected CVR",
    "AOV Source",
)


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_spreadsheet_cell(val: str) -> str:
    """Neutralize CSV/Excel formula injection by prefixing leading formula characters with '."""
    if val and val[0] in _FORMULA_PREFIXES:
        return f"'{val}"
    return val


def _cents_to_decimal_dollars(cents: float | int) -> Decimal:
    dec = Decimal(str(cents))
    return (dec / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _format_dollars(cents: float | int) -> str:
    return f"{_cents_to_decimal_dollars(cents):.2f}"


def _prepare_export_rows(
    rows: Sequence[BidDecisionRow],
    *,
    campaign_names: dict[str, str] | None = None,
    include_ineligible: bool = False,
) -> list[list[str | Decimal]]:
    name_map = campaign_names or {}
    filtered = [r for r in rows if include_ineligible or r.is_actionable]
    ordered = sorted(
        filtered,
        key=lambda r: (
            name_map.get(str(r.campaign_id), str(r.campaign_id)),
            r.search_term,
            r.decision_hour,
        ),
    )

    out: list[list[str | Decimal]] = []
    for row in ordered:
        campaign_label = name_map.get(str(row.campaign_id), str(row.campaign_id))
        prev_dec = _cents_to_decimal_dollars(row.previous_bid_cents)
        if row.is_actionable:
            operation = "Update"
            rec_dec = _cents_to_decimal_dollars(row.final_bid_cents)
            delta_dec = (rec_dec - prev_dec).quantize(Decimal("0.01"))
            reason = row.primary_reason
        else:
            operation = "Skipped"
            rec_dec = Decimal("0.00")
            delta_dec = Decimal("0.00")
            reason = f"INELIGIBLE:{row.failure_code}" if row.failure_code else row.primary_reason

        triggered = "|".join(row.triggered_reasons) if row.triggered_reasons else reason
        out.append(
            [
                "Sponsored Products",
                "Customer Search Term",
                operation,
                str(row.campaign_id),
                _safe_spreadsheet_cell(campaign_label),
                _safe_spreadsheet_cell(row.cluster_id),
                _safe_spreadsheet_cell(row.search_term),
                prev_dec,
                rec_dec,
                delta_dec,
                reason,
                triggered,
                f"{row.selected_cvr:.6f}",
                row.aov_source,
            ]
        )
    return out


def export_bulksheet_csv(
    rows: Sequence[BidDecisionRow],
    *,
    campaign_names: dict[str, str] | None = None,
    include_ineligible: bool = False,
) -> str:
    """Serialize bid decision audit rows into an Amazon Sponsored Products Bulksheet CSV."""
    prepared = _prepare_export_rows(
        rows, campaign_names=campaign_names, include_ineligible=include_ineligible
    )
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(BULKSHEET_COLUMNS)
    for item in prepared:
        writer.writerow(
            [f"{col:.2f}" if isinstance(col, Decimal) else col for col in item]
        )
    return buf.getvalue()


def export_bulksheet_xlsx(
    rows: Sequence[BidDecisionRow],
    *,
    campaign_names: dict[str, str] | None = None,
    include_ineligible: bool = False,
) -> bytes:
    """Serialize bid decision audit rows into a formatted Seller Central .xlsx workbook."""
    prepared = _prepare_export_rows(
        rows, campaign_names=campaign_names, include_ineligible=include_ineligible
    )
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Sponsored Products Campaigns"

    ws.append(list(BULKSHEET_COLUMNS))
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(bold=True, color="F8FAFC")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font

    currency_cols = {8, 9, 10}  # 1-based: Previous Bid, Bid, Bid Delta
    for r_idx, row_vals in enumerate(prepared, start=2):
        excel_row: list[str | float] = [
            float(val) if isinstance(val, Decimal) else val for val in row_vals
        ]
        ws.append(excel_row)
        for c_idx in currency_cols:
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.number_format = "$#,##0.00"

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


async def export_run_bulksheet_bytes(
    run_id: UUID,
    *,
    output_format: Literal["csv", "xlsx"] = "csv",
    include_ineligible: bool = False,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> tuple[bytes, int]:
    """Load a completed run's decision rows and format as Amazon Bulksheet (.csv or .xlsx)."""
    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)
    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        run_rec = await pg.get_run(run_id)
        if run_rec.status != "completed":
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                (
                    f"Run '{run_id}' has status='{run_rec.status}'; "
                    "only completed runs can be exported."
                ),
                details={"run_id": str(run_id), "status": run_rec.status},
            )
        snap = await pg.get_snapshot(run_rec.snapshot_id)
        raw_map = snap.manifest_json.get("campaign_names")
        campaign_names = (
            {str(k): str(v) for k, v in raw_map.items()}
            if isinstance(raw_map, dict)
            else {}
        )
        rows = await ch.read_bid_decisions(run_id)
        if not rows:
            raise AdquantError(
                ErrorCode.NOT_FOUND,
                f"No bid decision rows found for run '{run_id}'",
            )
        latest_by_entity: dict[tuple[UUID, str], BidDecisionRow] = {}
        for row in rows:
            key = (row.campaign_id, row.search_term)
            prev = latest_by_entity.get(key)
            if prev is None or row.decision_hour > prev.decision_hour:
                latest_by_entity[key] = row
        export_rows = list(latest_by_entity.values())
        count = sum(1 for r in export_rows if include_ineligible or r.is_actionable)

        if output_format == "xlsx":
            payload = export_bulksheet_xlsx(
                export_rows,
                campaign_names=campaign_names,
                include_ineligible=include_ineligible,
            )
            return payload, count

        csv_text = export_bulksheet_csv(
            export_rows,
            campaign_names=campaign_names,
            include_ineligible=include_ineligible,
        )
        return csv_text.encode("utf-8"), count
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()


async def export_run_bulksheet(
    run_id: UUID,
    *,
    include_ineligible: bool = False,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> tuple[str, int]:
    """Backward-compatible CSV text exporter wrapper."""
    raw, count = await export_run_bulksheet_bytes(
        run_id,
        output_format="csv",
        include_ineligible=include_ineligible,
        settings=settings,
        pg_repo=pg_repo,
        ch_repo=ch_repo,
    )
    return raw.decode("utf-8"), count
