from __future__ import annotations

import csv
import hashlib
import io
import math
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal
from uuid import NAMESPACE_DNS, UUID, uuid5

from openpyxl import load_workbook

from adquant.config import Settings, get_settings
from adquant.db.clickhouse import ClickHouseRepository
from adquant.db.local_session import resolve_pg_ch
from adquant.db.models import (
    CampaignRecord,
    EntityUniverseRow,
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    SkuRecord,
    SnapshotRecord,
    canonical_json_digest,
    compute_telemetry_checksum,
)
from adquant.db.postgres import PostgresRepository
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.models import (
    DefaultEconomicsParams,
    ParsedCsvDataset,
    ReportInspectionResult,
    SnapshotSealSummary,
    TabularPreviewResult,
)
from adquant.simulator.sealer import compute_combined_snapshot_checksum, verify_default_policies

CANONICAL_REPORT_FIELDS: tuple[str, ...] = (
    "campaign_name",
    "search_term",
    "impressions",
    "clicks",
    "spend",
    "sales",
    "orders",
    "start_date",
    "end_date",
    "currency",
    "ad_group_name",
    "targeting",
)

REQUIRED_CANONICAL_REPORT_FIELDS: tuple[str, ...] = (
    "campaign_name",
    "search_term",
    "impressions",
    "clicks",
    "spend",
    "sales",
    "orders",
    "start_date",
)

_SEARCH_TERM_CORE_COLUMNS = (
    "Campaign Name",
    "Customer Search Term",
    "Impressions",
    "Clicks",
    "Spend",
)

_ECONOMICS_REQUIRED_COLUMNS = (
    "campaign_name",
    "sku_id",
    "price",
    "cogs",
    "fba_fee",
    "inventory_units",
    "avg_daily_sales",
    "daily_budget",
)

# Diurnal weights peaking modestly mid-day UTC for realistic multi-hour disaggregation.
_DIURNAL_WEIGHTS: tuple[float, ...] = (
    0.55,
    0.45,
    0.40,
    0.42,
    0.48,
    0.60,
    0.78,
    0.95,
    1.10,
    1.22,
    1.30,
    1.35,
    1.40,
    1.38,
    1.32,
    1.26,
    1.20,
    1.15,
    1.08,
    1.00,
    0.92,
    0.82,
    0.72,
    0.62,
)


def _coerce_cell_str(value: Any) -> str:
    """Normalize Excel native cell types (datetime/date/int/float/bool/str) consistently."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AdquantError(ErrorCode.INVALID_INPUT, f"Non-finite numeric Excel cell: {value!r}")
        if value.is_integer():
            return str(int(value))
        return format(Decimal(str(value)), "f")
    return str(value)


def read_tabular_records(
    filename: str,
    content_bytes: bytes,
    *,
    preferred_sheet_hints: tuple[str, ...] = (),
) -> tuple[list[dict[str, str]], Literal["csv", "xlsx"]]:
    """Read UTF-8/BOM .csv or Excel .xlsx bytes into uniform string-valued row dictionaries."""
    ext = Path(filename or "upload.csv").suffix.lower()
    if ext == ".csv":
        try:
            text = content_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"File '{filename}' is not valid UTF-8 text",
            ) from exc
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise AdquantError(ErrorCode.INVALID_INPUT, f"CSV file '{filename}' has no header row")
        clean_rows: list[dict[str, str]] = []
        for raw in reader:
            row_dict = {
                str(k).strip(): (str(v) if v is not None else "")
                for k, v in raw.items()
                if k is not None
            }
            if any(val.strip() for val in row_dict.values()):
                clean_rows.append(row_dict)
        return clean_rows, "csv"

    if ext == ".xlsx":
        try:
            wb = load_workbook(io.BytesIO(content_bytes), read_only=True, data_only=True)
        except Exception as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Failed to read Excel workbook '{filename}': {exc}",
            ) from exc
        try:
            if not wb.sheetnames:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT, f"Workbook '{filename}' has zero worksheets"
                )
            selected_name = wb.sheetnames[0]
            if preferred_sheet_hints:
                for s_name in wb.sheetnames:
                    low = s_name.lower()
                    if any(h.lower() in low for h in preferred_sheet_hints):
                        selected_name = s_name
                        break
            sheet = wb[selected_name]
            rows_iter = sheet.iter_rows(values_only=True)
            headers: list[str] | None = None
            for raw_row in rows_iter:
                if raw_row and any(c is not None and str(c).strip() for c in raw_row):
                    headers = [_coerce_cell_str(c).strip() for c in raw_row]
                    break
            if not headers:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT, f"Worksheet '{selected_name}' in '{filename}' is empty"
                )
            records: list[dict[str, str]] = []
            for raw_row in rows_iter:
                if not raw_row or not any(c is not None and str(c).strip() for c in raw_row):
                    continue
                row_map: dict[str, str] = {}
                for idx, header in enumerate(headers):
                    if not header:
                        continue
                    cell_val = raw_row[idx] if idx < len(raw_row) else None
                    row_map[header] = _coerce_cell_str(cell_val)
                if any(v.strip() for v in row_map.values()):
                    records.append(row_map)
            return records, "xlsx"
        finally:
            wb.close()

    raise AdquantError(
        ErrorCode.INVALID_INPUT,
        f"Unsupported file format '{ext or '<none>'}' for '{filename}'. "
        "Please upload .csv or .xlsx files.",
        details={"filename": filename, "extension": ext},
    )


def _parse_date(raw: str, *, field_name: str, row_num: int) -> date:
    cleaned = raw.strip()
    if not cleaned:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Empty date in column '{field_name}' at row {row_num}",
        )
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d.%m.%Y", "%b %d, %Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return parsed.date()
    except ValueError as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid date '{raw}' in column '{field_name}' at row {row_num}",
        ) from exc


def _parse_int(raw: str, *, field_name: str, row_num: int) -> int:
    cleaned = raw.strip().replace(",", "")
    if not cleaned:
        return 0
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid integer '{raw}' in column '{field_name}' at row {row_num}",
        ) from exc
    if not dec.is_finite() or dec < 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Column '{field_name}' must be a non-negative integer at row {row_num}",
        )
    return int(dec.to_integral_value(rounding=ROUND_HALF_UP))


def _parse_currency_cents(raw: str, *, field_name: str, row_num: int) -> int:
    cleaned = raw.strip().replace("$", "").replace(",", "").replace("USD", "").strip()
    if not cleaned:
        return 0
    if any(ch.isalpha() for ch in cleaned):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported non-USD currency expression '{raw}' in '{field_name}' at row {row_num}",
        )
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid currency value '{raw}' in column '{field_name}' at row {row_num}",
        ) from exc
    if not dec.is_finite() or dec < 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Column '{field_name}' must be non-negative at row {row_num}",
        )
    return int((dec * Decimal("100")).to_integral_value(rounding=ROUND_HALF_UP))


def _parse_decimal(raw: str, *, field_name: str, row_num: int) -> Decimal:
    cleaned = raw.strip().replace(",", "")
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid numeric value '{raw}' in column '{field_name}' at row {row_num}",
        ) from exc
    if not dec.is_finite() or dec < 0:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Column '{field_name}' must be finite and non-negative at row {row_num}",
        )
    return dec


def _resolve_optional_column(headers: dict[str, str], *candidates: str) -> str | None:
    for cand in candidates:
        key = cand.strip().lower()
        if key in headers:
            return headers[key]
    return None


parse_date_value = _parse_date
parse_int_value = _parse_int
parse_currency_cents_value = _parse_currency_cents


def _split_into_hours(total: int, n_hours: int, weights: list[float]) -> list[int]:
    if total <= 0 or n_hours <= 0:
        return [0] * max(n_hours, 0)
    weight_sum = sum(weights)
    if weight_sum <= 0.0:
        weights = [1.0] * n_hours
        weight_sum = float(n_hours)
    raw_alloc = [total * (w / weight_sum) for w in weights]
    counts = [math.floor(x) for x in raw_alloc]
    rem = total - sum(counts)
    if rem > 0:
        order = sorted(range(n_hours), key=lambda i: (-(raw_alloc[i] - counts[i]), i))
        for idx in order[:rem]:
            counts[idx] += 1
    return counts


def _allocate_capped_orders(total_orders: int, hourly_clicks: list[int]) -> list[int]:
    n_hours = len(hourly_clicks)
    orders_out = [0] * n_hours
    if total_orders <= 0:
        return orders_out
    total_clicks = sum(hourly_clicks)
    clamped = min(total_orders, total_clicks)
    raw = [(clamped * c / total_clicks) if total_clicks > 0 else 0.0 for c in hourly_clicks]
    for i in range(n_hours):
        orders_out[i] = min(hourly_clicks[i], math.floor(raw[i]))
    rem = clamped - sum(orders_out)
    while rem > 0:
        progressed = False
        order = sorted(
            range(n_hours),
            key=lambda i: (-(raw[i] - orders_out[i]), -hourly_clicks[i], i),
        )
        for i in order:
            if orders_out[i] < hourly_clicks[i]:
                orders_out[i] += 1
                rem -= 1
                progressed = True
                if rem == 0:
                    break
        if not progressed:
            break
    return orders_out


def resolve_exact_report_column_map(headers: list[str]) -> dict[str, str]:
    """Resolve canonical fields if and only if exact allowlist headers are present."""
    str_headers = {h.strip().lower(): h for h in headers if h.strip()}
    for req in _SEARCH_TERM_CORE_COLUMNS:
        if req.lower() not in str_headers:
            return {}

    start_col = _resolve_optional_column(str_headers, "Start Date", "Date")
    end_col = _resolve_optional_column(str_headers, "End Date", "Date")
    sales_col = _resolve_optional_column(str_headers, "7 Day Total Sales", "Sales")
    orders_col = _resolve_optional_column(
        str_headers, "7 Day Total Orders (#)", "Purchases", "Orders"
    )
    if start_col is None or end_col is None or sales_col is None or orders_col is None:
        return {}

    resolved: dict[str, str] = {
        "campaign_name": str_headers["campaign name"],
        "search_term": str_headers["customer search term"],
        "impressions": str_headers["impressions"],
        "clicks": str_headers["clicks"],
        "spend": str_headers["spend"],
        "sales": sales_col,
        "orders": orders_col,
        "start_date": start_col,
        "end_date": end_col,
    }
    if (cur_col := _resolve_optional_column(str_headers, "Currency")) is not None:
        resolved["currency"] = cur_col
    if (ag_col := _resolve_optional_column(str_headers, "Ad Group Name")) is not None:
        resolved["ad_group_name"] = ag_col
    if (tgt_col := _resolve_optional_column(str_headers, "Targeting")) is not None:
        resolved["targeting"] = tgt_col
    return resolved


def extract_tabular_preview(
    filename: str,
    content_bytes: bytes,
    *,
    max_rows: int = 3,
) -> TabularPreviewResult:
    """Read only headers and at most 3 non-empty sample rows for safe inspection/mapping."""
    if not content_bytes.strip():
        raise AdquantError(ErrorCode.INVALID_INPUT, "Search Term Report file is empty")

    records, fmt = read_tabular_records(
        filename,
        content_bytes,
        preferred_sheet_hints=("Search Term", "Sponsored Products", "Report"),
    )
    if not records:
        raise AdquantError(ErrorCode.INVALID_INPUT, "Search Term Report has zero data rows")

    headers = list(records[0].keys())
    sample_rows = [dict(r) for r in records[:max(1, min(max_rows, 5))]]
    exact_map = resolve_exact_report_column_map(headers)
    status: Literal["exact_match", "needs_mapping_proposal"] = (
        "exact_match" if exact_map else "needs_mapping_proposal"
    )
    return TabularPreviewResult(
        detected_format=fmt,
        filename=filename,
        mapping_status=status,
        total_rows_sampled_from=len(records),
        headers=headers,
        sample_rows=sample_rows,
        exact_column_map=exact_map,
    )


def _resolve_mapped_columns(
    str_headers: dict[str, str],
    column_mapping: dict[str, str],
) -> dict[str, str | None]:
    resolved: dict[str, str | None] = {}
    for canonical in CANONICAL_REPORT_FIELDS:
        src = column_mapping.get(canonical)
        if src is None or not str(src).strip():
            resolved[canonical] = None
            continue
        key = str(src).strip().lower()
        actual = str_headers.get(key)
        if actual is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Mapped source column '{src}' for '{canonical}' was not found in report headers",
                details={"canonical_field": canonical, "source_column": src},
            )
        resolved[canonical] = actual

    for req in REQUIRED_CANONICAL_REPORT_FIELDS:
        if resolved.get(req) is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Column mapping is missing required canonical field '{req}'",
                details={"missing_field": req},
            )
    if resolved.get("end_date") is None:
        resolved["end_date"] = resolved["start_date"]
    return resolved


def _parse_search_term_report_records(
    *,
    report_bytes: bytes,
    report_filename: str,
    column_mapping: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], date, date, Literal["csv", "xlsx"], list[str]]:
    if not report_bytes.strip():
        raise AdquantError(ErrorCode.INVALID_INPUT, "Search Term Report file is empty")

    report_records, report_fmt = read_tabular_records(
        report_filename,
        report_bytes,
        preferred_sheet_hints=("Search Term", "Sponsored Products", "Report"),
    )
    if not report_records:
        raise AdquantError(ErrorCode.INVALID_INPUT, "Search Term Report has zero data rows")

    str_headers = {k.strip().lower(): k for k in report_records[0]}
    if column_mapping:
        col_map = _resolve_mapped_columns(str_headers, column_mapping)
        camp_col = str(col_map["campaign_name"])
        term_col = str(col_map["search_term"])
        impr_col = str(col_map["impressions"])
        clicks_col = str(col_map["clicks"])
        spend_col = str(col_map["spend"])
        sales_col = str(col_map["sales"])
        orders_col = str(col_map["orders"])
        start_date_col = str(col_map["start_date"])
        end_date_col = str(col_map["end_date"])
        currency_col = col_map.get("currency")
        ad_group_col = col_map.get("ad_group_name")
        targeting_col = col_map.get("targeting")
    else:
        for req in _SEARCH_TERM_CORE_COLUMNS:
            if req.lower() not in str_headers:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"Search Term Report is missing required column '{req}'",
                )

        start_opt = _resolve_optional_column(str_headers, "Start Date", "Date")
        end_opt = _resolve_optional_column(str_headers, "End Date", "Date")
        if start_opt is None or end_opt is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Search Term Report must include 'Date' or 'Start Date' / 'End Date' columns",
            )

        sales_opt = _resolve_optional_column(str_headers, "7 Day Total Sales", "Sales")
        orders_opt = _resolve_optional_column(
            str_headers, "7 Day Total Orders (#)", "Purchases", "Orders"
        )
        if sales_opt is None or orders_opt is None:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                "Search Term Report must include sales ('7 Day Total Sales' or 'Sales') "
                "and orders ('7 Day Total Orders (#)' or 'Purchases') columns",
            )

        camp_col = str_headers["campaign name"]
        term_col = str_headers["customer search term"]
        impr_col = str_headers["impressions"]
        clicks_col = str_headers["clicks"]
        spend_col = str_headers["spend"]
        sales_col = sales_opt
        orders_col = orders_opt
        start_date_col = start_opt
        end_date_col = end_opt
        currency_col = _resolve_optional_column(str_headers, "Currency")
        ad_group_col = _resolve_optional_column(str_headers, "Ad Group Name")
        targeting_col = _resolve_optional_column(str_headers, "Targeting")

    warnings: list[str] = []
    parsed_rows: list[dict[str, Any]] = []
    min_date: date | None = None
    max_date: date | None = None

    for row_idx, row in enumerate(report_records, start=2):
        if currency_col is not None:
            curr = (row.get(currency_col) or "").strip()
            if curr and curr.upper() != "USD":
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"Unsupported currency '{curr}' at row {row_idx}; only USD is supported.",
                )

        s_date = _parse_date(
            row.get(start_date_col) or "", field_name=start_date_col, row_num=row_idx
        )
        e_date = _parse_date(
            row.get(end_date_col) or "", field_name=end_date_col, row_num=row_idx
        )
        if e_date < s_date:
            raise AdquantError(
                ErrorCode.INVALID_INPUT, f"End Date before Start Date at row {row_idx}"
            )

        camp_name = (row.get(camp_col) or "").strip()
        if not camp_name:
            raise AdquantError(
                ErrorCode.INVALID_INPUT, f"Empty Campaign Name at row {row_idx}"
            )

        raw_term = row.get(term_col) or ""
        if raw_term == "" or not raw_term.strip():
            raise AdquantError(
                ErrorCode.INVALID_INPUT, f"Empty Customer Search Term at row {row_idx}"
            )

        ad_group = (row.get(ad_group_col) or "").strip() if ad_group_col else ""
        targeting = (row.get(targeting_col) or "").strip() if targeting_col else ""
        cluster_id = ad_group or targeting or "default"

        impressions = _parse_int(
            row.get(impr_col) or "", field_name=impr_col, row_num=row_idx
        )
        clicks = _parse_int(
            row.get(clicks_col) or "", field_name=clicks_col, row_num=row_idx
        )
        orig_orders = _parse_int(
            row.get(orders_col) or "", field_name=orders_col, row_num=row_idx
        )
        orders = min(orig_orders, clicks)
        if orig_orders > clicks:
            warnings.append(
                f"Clamped multi-unit orders ({orig_orders}) to clicks ({clicks}) "
                f"at row {row_idx} for search_term={raw_term!r}."
            )

        spend_cents = _parse_currency_cents(
            row.get(spend_col) or "", field_name=spend_col, row_num=row_idx
        )
        revenue_cents = _parse_currency_cents(
            row.get(sales_col) or "", field_name=sales_col, row_num=row_idx
        )

        min_date = s_date if min_date is None or s_date < min_date else min_date
        max_date = e_date if max_date is None or e_date > max_date else max_date
        parsed_rows.append(
            {
                "start_date": s_date,
                "end_date": e_date,
                "campaign_name": camp_name,
                "cluster_id": cluster_id,
                "search_term": raw_term,
                "impressions": impressions,
                "clicks": clicks,
                "orders": orders,
                "spend_cents": spend_cents,
                "revenue_cents": revenue_cents,
                "row_num": row_idx,
            }
        )

    assert min_date is not None and max_date is not None
    return parsed_rows, min_date, max_date, report_fmt, warnings


def _percentile_int(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (len(s) - 1) * pct
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac)


def inspect_uploaded_report(
    *,
    report_bytes: bytes,
    report_filename: str = "amazon_search_term_report.csv",
    economics_bytes: bytes | None = None,
    economics_filename: str = "sku_unit_economics.csv",
    column_mapping: dict[str, str] | None = None,
) -> ReportInspectionResult:
    """Non-mutating pre-flight inspection of an Amazon Search Term Report (.csv/.xlsx)."""
    parsed_rows, min_date, max_date, report_fmt, warnings = _parse_search_term_report_records(
        report_bytes=report_bytes,
        report_filename=report_filename,
        column_mapping=column_mapping,
    )

    entity_clicks: dict[tuple[str, str], int] = {}
    search_terms: set[str] = set()
    campaigns: set[str] = set()
    aov_samples: list[int] = []
    cpc_samples: list[int] = []
    tot_impr = 0
    tot_clicks = 0
    tot_orders = 0
    tot_spend = 0
    tot_rev = 0

    for row in parsed_rows:
        cname = str(row["campaign_name"])
        term = str(row["search_term"])
        campaigns.add(cname)
        search_terms.add(term)
        key = (cname, term)
        clicks = int(row["clicks"])
        orders = int(row["orders"])
        spend_c = int(row["spend_cents"])
        rev_c = int(row["revenue_cents"])
        entity_clicks[key] = entity_clicks.get(key, 0) + clicks
        tot_impr += int(row["impressions"])
        tot_clicks += clicks
        tot_orders += orders
        tot_spend += spend_c
        tot_rev += rev_c
        if orders > 0 and rev_c > 0:
            aov_samples.append(round(rev_c / orders))
        if clicks > 0 and spend_c > 0:
            cpc_samples.append(round(spend_c / clicks))

    entity_count = len(entity_clicks)
    thin_count = sum(1 for c in entity_clicks.values() if c < 10)
    thin_ratio = round(thin_count / entity_count, 4) if entity_count > 0 else 0.0

    aov_p50 = _percentile_int(aov_samples, 0.50)
    aov_p90 = _percentile_int(aov_samples, 0.90)
    cpc_p50 = _percentile_int(cpc_samples, 0.50)
    cpc_p90 = _percentile_int(cpc_samples, 0.90)

    days_span = max(1, (max_date - min_date).days + 1)
    n_camps = max(1, len(campaigns))

    if aov_p50 is not None and aov_p50 >= 500:
        proposed_price = (Decimal(aov_p50) / Decimal("100")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
    else:
        proposed_price = Decimal("49.99")

    avg_daily_orders = (
        Decimal(tot_orders) / Decimal(days_span) / Decimal(n_camps)
    ).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    proposed_sales = max(Decimal("1.0"), avg_daily_orders)

    avg_daily_spend_usd = (
        Decimal(tot_spend) / Decimal("100") / Decimal(days_span) / Decimal(n_camps)
    )
    budget_raw = max(Decimal("25.00"), avg_daily_spend_usd * Decimal("2.0"))
    budget_step = int(((budget_raw + Decimal("4.99")) // Decimal("5")) * Decimal("5"))
    proposed_budget = Decimal(max(25, budget_step)).quantize(Decimal("0.01"))

    proposed_defaults = DefaultEconomicsParams(
        default_price=proposed_price,
        default_margin_pct=Decimal("40.0"),
        default_inventory_units=120,
        default_avg_daily_sales=proposed_sales,
        default_daily_budget=proposed_budget,
    )

    has_econ = bool(economics_bytes is not None and economics_bytes.strip())
    econ_fmt: Literal["csv", "xlsx"] | None = None
    distinct_skus = len(campaigns)
    econ_aligned = False

    if has_econ and economics_bytes is not None:
        econ_records, econ_fmt = read_tabular_records(
            economics_filename,
            economics_bytes,
            preferred_sheet_hints=("Economics", "SKU", "Sheet1"),
        )
        if not econ_records:
            raise AdquantError(
                ErrorCode.INVALID_INPUT, "SKU Unit Economics file has zero data rows"
            )
        econ_headers = {k.strip().lower(): k for k in econ_records[0]}
        for req in _ECONOMICS_REQUIRED_COLUMNS:
            if req.lower() not in econ_headers:
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"SKU Unit Economics file is missing required column '{req}'",
                )
        camp_col = econ_headers["campaign_name"]
        sku_col = econ_headers["sku_id"]
        econ_camps = {
            v for r in econ_records if (v := (r.get(camp_col) or "").strip())
        }
        missing_camps = sorted(campaigns - econ_camps)
        if missing_camps:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"SKU Unit Economics missing campaign(s): {', '.join(missing_camps)}",
                details={"missing_campaigns": missing_camps},
            )
        distinct_skus = len(
            {v for r in econ_records if (v := (r.get(sku_col) or "").strip())}
        )
        econ_aligned = True

    return ReportInspectionResult(
        detected_format=report_fmt,
        report_filename=report_filename,
        row_count=len(parsed_rows),
        start_date=min_date.isoformat(),
        end_date=max_date.isoformat(),
        distinct_campaigns=len(campaigns),
        campaign_names=sorted(campaigns),
        distinct_search_terms=len(search_terms),
        distinct_entities=entity_count,
        distinct_skus=distinct_skus,
        thin_data_entities=thin_count,
        thin_data_ratio=thin_ratio,
        total_impressions=tot_impr,
        total_clicks=tot_clicks,
        total_orders=tot_orders,
        total_spend_cents=tot_spend,
        total_revenue_cents=tot_rev,
        observed_aov_p50_cents=aov_p50,
        observed_aov_p90_cents=aov_p90,
        observed_cpc_p50_cents=cpc_p50,
        observed_cpc_p90_cents=cpc_p90,
        has_economics_file=has_econ,
        economics_format=econ_fmt,
        economics_aligned=econ_aligned,
        ready_to_execute=econ_aligned,
        needs_economics_confirmation=not econ_aligned,
        proposed_defaults=proposed_defaults,
        proposed_defaults_note=(
            "Verified aligned SKU economics sheet; ready to seal and run."
            if econ_aligned
            else (
                "Proposed defaults derived from observed report telemetry — awaiting user "
                "confirmation before sealing snapshot (zero database writes performed)."
            )
        ),
        warnings=warnings,
    )


def _build_default_economics_records(
    campaign_names: list[str],
    defaults: DefaultEconomicsParams,
) -> list[dict[str, str]]:
    price_cents = int((defaults.default_price * Decimal("100")).quantize(Decimal("1")))
    if defaults.default_cogs is not None and defaults.default_fba_fee is not None:
        cogs_str = f"{defaults.default_cogs:.2f}"
        fba_str = f"{defaults.default_fba_fee:.2f}"
    else:
        margin_frac = defaults.default_margin_pct / Decimal("100")
        contrib = (defaults.default_price * margin_frac).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        cogs_dec = max(Decimal("0.00"), defaults.default_price - contrib)
        cogs_str = f"{cogs_dec:.2f}"
        fba_str = "0.00"
    _ = price_cents

    out: list[dict[str, str]] = []
    for idx, cname in enumerate(sorted(set(campaign_names)), start=1):
        row = {
            "campaign_name": cname,
            "sku_id": f"SKU-IMPORT-{idx:03d}",
            "price": f"{defaults.default_price:.2f}",
            "cogs": cogs_str,
            "fba_fee": fba_str,
            "inventory_units": str(defaults.default_inventory_units),
            "avg_daily_sales": f"{defaults.default_avg_daily_sales}",
            "daily_budget": f"{defaults.default_daily_budget:.2f}",
        }
        if defaults.default_initial_bid is not None:
            row["initial_bid"] = f"{defaults.default_initial_bid:.2f}"
        out.append(row)
    return out


def parse_amazon_tabular_bundle(
    *,
    report_bytes: bytes,
    report_filename: str = "amazon_search_term_report.csv",
    economics_bytes: bytes | None = None,
    economics_filename: str = "sku_unit_economics.csv",
    default_economics: DefaultEconomicsParams | None = None,
    snapshot_name: str | None = None,
    root_seed: int = 42,
    column_mapping: dict[str, str] | None = None,
) -> ParsedCsvDataset:
    """Parse .csv/.xlsx Amazon Search Term Report + optional SKU economics into sealed models."""
    parsed_rows, min_date, max_date, report_fmt, warnings = _parse_search_term_report_records(
        report_bytes=report_bytes,
        report_filename=report_filename,
        column_mapping=column_mapping,
    )
    source_formats: dict[str, str] = {"report": report_fmt}

    if economics_bytes is not None and economics_bytes.strip():
        econ_records, econ_fmt = read_tabular_records(
            economics_filename,
            economics_bytes,
            preferred_sheet_hints=("Economics", "SKU", "Sheet1"),
        )
        source_formats["economics"] = econ_fmt
    else:
        defaults = default_economics or DefaultEconomicsParams()
        camp_names = [str(r["campaign_name"]) for r in parsed_rows]
        econ_records = _build_default_economics_records(camp_names, defaults)
        source_formats["economics"] = "defaults"
        warnings.append(
            "No SKU economics file supplied; applied Quick Economics Defaults across campaigns."
        )

    if not econ_records:
        raise AdquantError(ErrorCode.INVALID_INPUT, "SKU Unit Economics file has zero data rows")

    econ_headers = {k.strip().lower(): k for k in econ_records[0]}
    for req in _ECONOMICS_REQUIRED_COLUMNS:
        if req.lower() not in econ_headers:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"SKU Unit Economics file is missing required column '{req}'",
            )

    sku_col = econ_headers["sku_id"]
    camp_col = econ_headers["campaign_name"]
    init_bid_col = _resolve_optional_column(econ_headers, "initial_bid", "initial_bid_cents")
    status_col = _resolve_optional_column(econ_headers, "campaign_status", "status")

    # Normalize report & economics rows first to derive a format-independent snapshot_id.
    parsed_econ: list[dict[str, Any]] = []
    econ_campaign_names: set[str] = set()
    has_explicit_initial_bid = False

    for row_idx, row in enumerate(econ_records, start=2):
        campaign_name = (row.get(camp_col) or "").strip()
        sku_id = (row.get(sku_col) or "").strip()
        if not campaign_name or not sku_id:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Empty campaign_name or sku_id at economics row {row_idx}",
            )
        price_cents = _parse_currency_cents(
            row.get(econ_headers["price"]) or "", field_name="price", row_num=row_idx
        )
        if price_cents <= 0:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"SKU '{sku_id}' price must be > 0 at economics row {row_idx}",
            )
        cogs_cents = _parse_currency_cents(
            row.get(econ_headers["cogs"]) or "", field_name="cogs", row_num=row_idx
        )
        fba_cents = _parse_currency_cents(
            row.get(econ_headers["fba_fee"]) or "", field_name="fba_fee", row_num=row_idx
        )
        inventory_units = _parse_int(
            row.get(econ_headers["inventory_units"]) or "",
            field_name="inventory_units",
            row_num=row_idx,
        )
        avg_daily_sales = _parse_decimal(
            row.get(econ_headers["avg_daily_sales"]) or "",
            field_name="avg_daily_sales",
            row_num=row_idx,
        )
        daily_budget_cents = _parse_currency_cents(
            row.get(econ_headers["daily_budget"]) or "",
            field_name="daily_budget",
            row_num=row_idx,
        )
        raw_status = (row.get(status_col) or "active").strip().lower() if status_col else "active"
        if raw_status not in {"active", "paused"}:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Invalid campaign_status '{raw_status}' at economics row {row_idx}",
            )

        init_bid_cents: float | None = None
        if init_bid_col is not None and (row.get(init_bid_col) or "").strip():
            has_explicit_initial_bid = True
            raw_bid = _parse_currency_cents(
                row.get(init_bid_col) or "", field_name=init_bid_col, row_num=row_idx
            )
            clamped_bid = min(150.0, max(30.0, float(raw_bid)))
            if clamped_bid != float(raw_bid):
                warnings.append(
                    f"Clamped initial_bid for '{campaign_name}' "
                    f"from {raw_bid}c to {clamped_bid:.0f}c [30, 150]."
                )
            init_bid_cents = clamped_bid

        econ_campaign_names.add(campaign_name)
        parsed_econ.append(
            {
                "campaign_name": campaign_name,
                "sku_id": sku_id,
                "price_cents": price_cents,
                "cogs_cents": cogs_cents,
                "fba_cents": fba_cents,
                "inventory_units": inventory_units,
                "avg_daily_sales": avg_daily_sales,
                "daily_budget_cents": daily_budget_cents,
                "campaign_status": raw_status,
                "initial_bid_cents": init_bid_cents,
            }
        )

    for r in parsed_rows:
        camp_name = str(r["campaign_name"])
        if camp_name not in econ_campaign_names:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Campaign '{camp_name}' in Search Term Report row {r['row_num']} "
                "is missing from SKU unit economics",
            )

    canonical_econ = sorted(
        (
            {
                "campaign_name": e["campaign_name"],
                "sku_id": e["sku_id"],
                "price_cents": e["price_cents"],
                "cogs_cents": e["cogs_cents"],
                "fba_cents": e["fba_cents"],
                "inventory_units": e["inventory_units"],
                "avg_daily_sales": str(e["avg_daily_sales"]),
                "daily_budget_cents": e["daily_budget_cents"],
                "campaign_status": e["campaign_status"],
                "initial_bid_cents": e["initial_bid_cents"],
            }
            for e in parsed_econ
        ),
        key=lambda x: str(x["campaign_name"]),
    )
    canonical_report = sorted(
        (
            {
                "start_date": r["start_date"].isoformat(),
                "end_date": r["end_date"].isoformat(),
                "campaign_name": r["campaign_name"],
                "cluster_id": r["cluster_id"],
                "search_term": r["search_term"],
                "impressions": r["impressions"],
                "clicks": r["clicks"],
                "orders": r["orders"],
                "spend_cents": r["spend_cents"],
                "revenue_cents": r["revenue_cents"],
            }
            for r in parsed_rows
        ),
        key=lambda x: (
            str(x["campaign_name"]),
            str(x["search_term"]),
            str(x["start_date"]),
            str(x["end_date"]),
        ),
    )

    snapshot_seed_material = {
        "name": snapshot_name or "csv-import",
        "canonical_econ": canonical_econ,
        "canonical_report": canonical_report,
        "root_seed": root_seed,
    }
    snapshot_digest = canonical_json_digest(snapshot_seed_material)
    snapshot_id = uuid5(NAMESPACE_DNS, f"adquant:ingest:{snapshot_digest}")

    data_start_ts = datetime.combine(min_date, time(0, 0), tzinfo=UTC)
    data_end_ts = datetime.combine(max_date + timedelta(days=1), time(0, 0), tzinfo=UTC)
    total_days = int((data_end_ts - data_start_ts).total_seconds() // 86400)
    if total_days > 30:
        eval_days = 1 if len(parsed_econ) > 500 else min(7, total_days - 30)
        eval_end_ts = data_end_ts
        eval_start_ts = eval_end_ts - timedelta(days=eval_days)
        warmup_start_ts = max(data_start_ts, eval_start_ts - timedelta(days=30))
    else:
        eval_days = 1 if len(parsed_econ) > 500 else min(7, max(1, total_days))
        eval_end_ts = data_end_ts
        eval_start_ts = eval_end_ts - timedelta(days=eval_days)
        warmup_start_ts = min(data_start_ts, eval_start_ts - timedelta(days=30))

    # Derive deterministic UUIDv5 identifiers scoped to (snapshot_id, campaign_name) & sku_id.
    sku_map: dict[str, SkuRecord] = {}
    campaign_econ: dict[str, dict[str, Any]] = {}
    for e in parsed_econ:
        raw_sku = str(e["sku_id"])
        camp_name = str(e["campaign_name"])
        _deterministic_sku_uuid = uuid5(NAMESPACE_DNS, f"{snapshot_id}:{raw_sku}")
        _ = _deterministic_sku_uuid
        unit_contrib = int(e["price_cents"]) - int(e["cogs_cents"]) - int(e["fba_cents"])
        margin_dec = Decimal(unit_contrib) / Decimal(int(e["price_cents"]))
        sku_map[raw_sku] = SkuRecord(
            sku_id=raw_sku,
            price_cents=int(e["price_cents"]),
            cogs_cents=int(e["cogs_cents"]),
            fulfillment_fee_cents=int(e["fba_cents"]),
            inventory_units=int(e["inventory_units"]),
            avg_daily_sales=e["avg_daily_sales"],
            unit_contribution_cents=unit_contrib,
            margin_fraction=margin_dec,
        )
        cid = uuid5(NAMESPACE_DNS, f"{snapshot_id}:{camp_name}")
        campaign_econ[camp_name] = {
            **e,
            "campaign_id": cid,
            "margin_fraction": float(margin_dec),
            "avg_daily_sales": float(e["avg_daily_sales"]),
        }

    campaigns: list[CampaignRecord] = []
    campaign_names: dict[str, str] = {}
    for camp_name in sorted(campaign_econ):
        econ = campaign_econ[camp_name]
        c_uuid: UUID = econ["campaign_id"]
        campaign_names[str(c_uuid)] = camp_name
        campaigns.append(
            CampaignRecord(
                campaign_id=c_uuid,
                sku_id=econ["sku_id"],
                channel="amazon_sp",
                daily_budget_cents=econ["daily_budget_cents"],
                status=econ["campaign_status"],
            )
        )
    skus = [sku_map[k] for k in sorted(sku_map)]

    entity_totals: dict[tuple[UUID, str], dict[str, Any]] = {}
    enriched_rows: list[dict[str, Any]] = []
    for r in parsed_rows:
        econ = campaign_econ[r["campaign_name"]]
        camp_uuid: UUID = econ["campaign_id"]
        ent_key = (camp_uuid, str(r["search_term"]))
        agg = entity_totals.setdefault(
            ent_key,
            {
                "sku_id": econ["sku_id"],
                "cluster_id": r["cluster_id"],
                "clicks": 0,
                "spend_cents": 0,
                "explicit_init": econ["initial_bid_cents"],
            },
        )
        agg["clicks"] += int(r["clicks"])
        agg["spend_cents"] += int(r["spend_cents"])
        enriched_rows.append(
            {
                **r,
                "campaign_id": camp_uuid,
                "sku_id": econ["sku_id"],
            }
        )

    entity_universe: list[EntityUniverseRow] = []
    used_cpc_fallback = False
    for ent_cid, term in sorted(entity_totals):
        meta = entity_totals[(ent_cid, term)]
        t_clicks = int(meta["clicks"])
        t_spend = int(meta["spend_cents"])
        explicit_init = meta["explicit_init"]
        if explicit_init is not None:
            init_bid = float(explicit_init)
        elif t_clicks > 0 and t_spend > 0:
            used_cpc_fallback = True
            raw_cpc = float(round(t_spend / t_clicks))
            init_bid = min(150.0, max(30.0, raw_cpc))
        else:
            used_cpc_fallback = True
            init_bid = 75.0
        entity_universe.append(
            EntityUniverseRow(
                snapshot_id=snapshot_id,
                campaign_id=ent_cid,
                search_term=term,
                sku_id=meta["sku_id"],
                cluster_id=meta["cluster_id"],
                is_thin_data=t_clicks < 10,
                initial_bid_cents=init_bid,
            )
        )

    initial_bid_source = (
        "explicit_economics"
        if has_explicit_initial_bid and not used_cpc_fallback
        else "imported_cpc_seed"
    )

    hourly_acc: dict[tuple[datetime, UUID, str], dict[str, Any]] = {}
    for r in enriched_rows:
        r_start = datetime.combine(r["start_date"], time(0, 0), tzinfo=UTC)
        r_end = datetime.combine(r["end_date"] + timedelta(days=1), time(0, 0), tzinfo=UTC)
        n_hours = int((r_end - r_start).total_seconds() // 3600)
        hours = [r_start + timedelta(hours=h) for h in range(n_hours)]
        weights = [_DIURNAL_WEIGHTS[hr.hour] for hr in hours]

        h_impr = _split_into_hours(int(r["impressions"]), n_hours, weights)
        h_clicks = _split_into_hours(int(r["clicks"]), n_hours, weights)
        h_orders = _allocate_capped_orders(int(r["orders"]), h_clicks)
        click_weights = [float(c) for c in h_clicks] if sum(h_clicks) > 0 else weights
        order_weights = [float(o) for o in h_orders] if sum(h_orders) > 0 else click_weights
        h_spend = _split_into_hours(int(r["spend_cents"]), n_hours, click_weights)
        h_rev = _split_into_hours(int(r["revenue_cents"]), n_hours, order_weights)

        for idx, hr in enumerate(hours):
            if (
                h_impr[idx] == 0
                and h_clicks[idx] == 0
                and h_orders[idx] == 0
                and h_spend[idx] == 0
                and h_rev[idx] == 0
            ):
                continue
            key = (hr, r["campaign_id"], r["search_term"])
            bucket = hourly_acc.get(key)
            if bucket is None:
                hourly_acc[key] = {
                    "snapshot_id": snapshot_id,
                    "hour_ts": hr,
                    "campaign_id": r["campaign_id"],
                    "search_term": r["search_term"],
                    "sku_id": r["sku_id"],
                    "cluster_id": r["cluster_id"],
                    "impressions": h_impr[idx],
                    "clicks": h_clicks[idx],
                    "orders": h_orders[idx],
                    "spend_cents": h_spend[idx],
                    "revenue_cents": h_rev[idx],
                }
            else:
                bucket["impressions"] += h_impr[idx]
                bucket["clicks"] += h_clicks[idx]
                bucket["orders"] += h_orders[idx]
                bucket["spend_cents"] += h_spend[idx]
                bucket["revenue_cents"] += h_rev[idx]

    hourly_telemetry = [
        HourlyTelemetryRow.model_construct(**hourly_acc[key])
        for key in sorted(hourly_acc, key=lambda k: (k[1], k[2], k[0]))
    ]

    campaign_telemetry_hours: dict[UUID, set[datetime]] = {}
    for t_row in hourly_telemetry:
        campaign_telemetry_hours.setdefault(t_row.campaign_id, set()).add(t_row.hour_ts)

    eval_span_hours = int((eval_end_ts - eval_start_ts).total_seconds() // 3600)
    eval_hours_set = {eval_start_ts + timedelta(hours=h) for h in range(eval_span_hours)}
    operational_snapshots: list[OperationalSnapshotRow] = []
    for camp_name in sorted(campaign_econ):
        econ = campaign_econ[camp_name]
        sku_id_val: str = econ["sku_id"]
        camp_id_val: UUID = econ["campaign_id"]
        price_val: int = econ["price_cents"]
        cogs_val: int = econ["cogs_cents"]
        fba_val: int = econ["fba_cents"]
        margin_val: float = econ["margin_fraction"]
        inv_val: int = econ["inventory_units"]
        ads_val: float = econ["avg_daily_sales"]
        budget_val: int = econ["daily_budget_cents"]
        status_val: Literal["active", "paused"] = (
            "paused" if econ["campaign_status"] == "paused" else "active"
        )
        needed_hours = sorted(eval_hours_set | campaign_telemetry_hours.get(camp_id_val, set()))
        for eff_ts in needed_hours:
            operational_snapshots.append(
                OperationalSnapshotRow.model_construct(
                    snapshot_id=snapshot_id,
                    sku_id=sku_id_val,
                    campaign_id=camp_id_val,
                    effective_hour_ts=eff_ts,
                    price_cents=price_val,
                    cogs_cents=cogs_val,
                    fulfillment_fee_cents=fba_val,
                    margin_fraction=margin_val,
                    inventory_units=inv_val,
                    avg_daily_sales=ads_val,
                    daily_budget_cents=budget_val,
                    campaign_status=status_val,
                )
            )

    snap_str = str(snapshot_id)
    eu_hash = hashlib.sha256()
    for eu_row in entity_universe:
        eu_hash.update(
            f"{snap_str}|{eu_row.campaign_id}|{eu_row.search_term}|{eu_row.sku_id}|"
            f"{eu_row.cluster_id}|{int(eu_row.is_thin_data)}|{eu_row.initial_bid_cents:.6f}\n".encode()
        )
    op_hash = hashlib.sha256()
    iso_cache: dict[datetime, str] = {}
    for op in operational_snapshots:
        eff_iso = iso_cache.get(op.effective_hour_ts)
        if eff_iso is None:
            eff_iso = op.effective_hour_ts.isoformat()
            iso_cache[op.effective_hour_ts] = eff_iso
        op_hash.update(
            f"{snap_str}|{op.sku_id}|{op.campaign_id}|{eff_iso}|"
            f"{op.price_cents}|{op.cogs_cents}|{op.fulfillment_fee_cents}|{op.margin_fraction:.8f}|"
            f"{op.inventory_units}|{op.avg_daily_sales:.6f}|{op.daily_budget_cents}|"
            f"{op.campaign_status}\n".encode()
        )
    tel_checksum = compute_telemetry_checksum(hourly_telemetry)
    combined_checksum = compute_combined_snapshot_checksum(
        entity_checksum=eu_hash.hexdigest(),
        operational_checksum=op_hash.hexdigest(),
        telemetry_checksum=tel_checksum,
    )

    snapshot = SnapshotRecord(
        snapshot_id=snapshot_id,
        profile="demo",
        root_seed=root_seed,
        warmup_start_ts=warmup_start_ts,
        eval_start_ts=eval_start_ts,
        eval_end_ts=eval_end_ts,
        attribution_cutoff_ts=eval_end_ts,
        entity_count=len(entity_universe),
        telemetry_row_count=len(hourly_telemetry),
        checksum=combined_checksum,
        manifest_json={
            "source": "tabular_import",
            "snapshot_name": snapshot_name or "csv-import",
            "campaign_names": campaign_names,
            "thin_entity_count": sum(1 for e in entity_universe if e.is_thin_data),
            "initial_bid_source": initial_bid_source,
            "source_formats": source_formats,
            "warnings": warnings,
        },
        status="sealed",
    )

    return ParsedCsvDataset(
        snapshot=snapshot,
        skus=skus,
        campaigns=campaigns,
        entity_universe=entity_universe,
        operational_snapshots=operational_snapshots,
        hourly_telemetry=hourly_telemetry,
        campaign_names=campaign_names,
        checksum=combined_checksum,
        warnings=warnings,
        source_formats=source_formats,
        initial_bid_source=initial_bid_source,
    )


def parse_amazon_csv_bundle(
    *,
    search_term_csv: str,
    sku_economics_csv: str,
    snapshot_name: str | None = None,
    root_seed: int = 42,
) -> ParsedCsvDataset:
    """Backward-compatible wrapper parsing UTF-8 CSV strings."""
    return parse_amazon_tabular_bundle(
        report_bytes=search_term_csv.encode("utf-8"),
        report_filename="search_term_report.csv",
        economics_bytes=sku_economics_csv.encode("utf-8"),
        economics_filename="sku_unit_economics.csv",
        snapshot_name=snapshot_name,
        root_seed=root_seed,
    )


async def import_tabular_snapshot(
    *,
    report_bytes: bytes,
    report_filename: str = "amazon_search_term_report.csv",
    economics_bytes: bytes | None = None,
    economics_filename: str = "sku_unit_economics.csv",
    default_economics: DefaultEconomicsParams | None = None,
    snapshot_name: str | None = None,
    replace: bool = True,
    root_seed: int = 42,
    column_mapping: dict[str, str] | None = None,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> SnapshotSealSummary:
    """Parse .csv/.xlsx Amazon reports, persist across Postgres & ClickHouse, and seal snapshot."""
    parsed = parse_amazon_tabular_bundle(
        report_bytes=report_bytes,
        report_filename=report_filename,
        economics_bytes=economics_bytes,
        economics_filename=economics_filename,
        default_economics=default_economics,
        snapshot_name=snapshot_name,
        root_seed=root_seed,
        column_mapping=column_mapping,
    )
    cfg = settings or get_settings()
    pg, ch, owns_pg, owns_ch = resolve_pg_ch(cfg, pg_repo=pg_repo, ch_repo=ch_repo)
    if owns_pg:
        await pg.open()
    if owns_ch:
        ch.open()

    try:
        await verify_default_policies(pg)
        snap_id = parsed.snapshot.snapshot_id
        existing = await pg.find_snapshot(snap_id)
        if existing is not None:
            if not replace and existing.status == "sealed":
                raise AdquantError(
                    ErrorCode.EXECUTION_CONFLICT,
                    f"Snapshot '{snap_id}' is already sealed; pass replace=True to rebuild.",
                )
            await ch.delete_snapshot_data(snap_id)
            await pg.delete_snapshot(snap_id)

        await pg.upsert_skus(parsed.skus)
        await pg.upsert_campaigns(parsed.campaigns)
        await pg.create_snapshot(
            parsed.snapshot.model_copy(update={"status": "loading", "checksum": None})
        )

        try:
            await ch.insert_entity_universe(snap_id, parsed.entity_universe)
            await ch.insert_operational_snapshots(snap_id, parsed.operational_snapshots)
            await ch.insert_hourly_telemetry(snap_id, parsed.hourly_telemetry)
            sealed = await pg.seal_snapshot(
                snapshot_id=snap_id,
                entity_count=len(parsed.entity_universe),
                telemetry_row_count=len(parsed.hourly_telemetry),
                checksum=parsed.checksum,
                manifest_json=parsed.snapshot.manifest_json,
            )
        except Exception as exc:
            await pg.delete_snapshot(snap_id)
            if isinstance(exc, AdquantError):
                raise
            raise AdquantError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                f"Failed to persist imported snapshot: {exc}",
            ) from exc

        return SnapshotSealSummary(
            snapshot_id=sealed.snapshot_id,
            status="sealed",
            warmup_start_ts=sealed.warmup_start_ts.isoformat(),
            eval_start_ts=sealed.eval_start_ts.isoformat(),
            eval_end_ts=sealed.eval_end_ts.isoformat(),
            sku_count=len(parsed.skus),
            campaign_count=len(parsed.campaigns),
            entity_count=len(parsed.entity_universe),
            thin_entity_count=sum(1 for e in parsed.entity_universe if e.is_thin_data),
            operational_row_count=len(parsed.operational_snapshots),
            telemetry_row_count=len(parsed.hourly_telemetry),
            checksum=parsed.checksum,
            campaign_names=parsed.campaign_names,
            warnings=parsed.warnings,
            source_formats=parsed.source_formats,
            initial_bid_source=parsed.initial_bid_source,
        )
    finally:
        if owns_ch:
            ch.close()
        if owns_pg:
            await pg.close()


async def import_csv_snapshot(
    *,
    search_term_csv: str,
    sku_economics_csv: str,
    snapshot_name: str | None = None,
    replace: bool = True,
    root_seed: int = 42,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> SnapshotSealSummary:
    """Backward-compatible wrapper importing CSV string inputs."""
    return await import_tabular_snapshot(
        report_bytes=search_term_csv.encode("utf-8"),
        report_filename="search_term_report.csv",
        economics_bytes=sku_economics_csv.encode("utf-8"),
        economics_filename="sku_unit_economics.csv",
        snapshot_name=snapshot_name,
        replace=replace,
        root_seed=root_seed,
        settings=settings,
        pg_repo=pg_repo,
        ch_repo=ch_repo,
    )
