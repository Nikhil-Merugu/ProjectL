from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook

from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.models import TabularPreviewResult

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


_EXCEL_SERIAL_RE = re.compile(r"^\d{5}(?:\.0+)?$")
_SLASH_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_USD_TOKEN_RE = re.compile(r"(?i)\busd\b")
_US_THOUSANDS_DOT_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+\.\d+$")
_EU_THOUSANDS_COMMA_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+$")
_US_THOUSANDS_ONLY_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_EU_THOUSANDS_ONLY_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+$")
_PLAIN_INT_RE = re.compile(r"^[+-]?\d+$")


def _infer_slash_date_order(raw_values: Sequence[str]) -> Literal["mdy", "dmy"]:
    saw_first_gt12 = False
    saw_second_gt12 = False
    for raw in raw_values:
        m = _SLASH_DATE_RE.match(raw.strip())
        if not m:
            continue
        first = int(m.group(1))
        second = int(m.group(2))
        if first > 12:
            saw_first_gt12 = True
        if second > 12:
            saw_second_gt12 = True
    if saw_first_gt12 and saw_second_gt12:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Conflicting slash date formats: mixed %m/%d/%Y and %d/%m/%Y values",
        )
    if saw_first_gt12:
        return "dmy"
    return "mdy"


def _parse_date(
    raw: str,
    *,
    field_name: str,
    row_num: int,
    slash_order: Literal["mdy", "dmy"] | None = None,
) -> date:
    cleaned = raw.strip()
    if not cleaned:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Empty date in column '{field_name}' at row {row_num}",
        )
    if slash_order == "dmy":
        slash_fmts: tuple[str, ...] = ("%d/%m/%Y",)
    elif slash_order == "mdy":
        slash_fmts = ("%m/%d/%Y",)
    else:
        slash_fmts = ("%m/%d/%Y", "%d/%m/%Y")
    for fmt in (
        "%Y-%m-%d",
        *slash_fmts,
        "%Y/%m/%d",
        "%d.%m.%Y",
        "%b %d, %Y",
        "%d-%b-%Y",
        "%Y%m%d",
    ):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    if _EXCEL_SERIAL_RE.match(cleaned):
        serial = int(float(cleaned))
        if 20000 <= serial <= 80000:
            return date(1899, 12, 30) + timedelta(days=serial)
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


def _invalid_currency_error(raw: str, field_name: str, row_num: int) -> AdquantError:
    return AdquantError(
        ErrorCode.INVALID_INPUT,
        f"Invalid currency value '{raw}' in column '{field_name}' at row {row_num}",
    )


def _normalize_currency_number(
    cleaned: str, *, raw: str, field_name: str, row_num: int
) -> str:
    has_comma = "," in cleaned
    has_dot = "." in cleaned
    if has_comma and has_dot:
        if cleaned.rfind(".") > cleaned.rfind(","):
            if not _US_THOUSANDS_DOT_RE.match(cleaned):
                raise _invalid_currency_error(raw, field_name, row_num)
            return cleaned.replace(",", "")
        if not _EU_THOUSANDS_COMMA_RE.match(cleaned):
            raise _invalid_currency_error(raw, field_name, row_num)
        return cleaned.replace(".", "").replace(",", ".")
    if has_comma:
        if cleaned.count(",") > 1:
            if not _US_THOUSANDS_ONLY_RE.match(cleaned):
                raise _invalid_currency_error(raw, field_name, row_num)
            return cleaned.replace(",", "")
        int_part, frac_part = cleaned.split(",", 1)
        if _PLAIN_INT_RE.match(int_part) and frac_part.isdigit() and len(frac_part) in (1, 2):
            return f"{int_part}.{frac_part}"
        if _US_THOUSANDS_ONLY_RE.match(cleaned):
            return cleaned.replace(",", "")
        raise _invalid_currency_error(raw, field_name, row_num)
    if cleaned.count(".") > 1:
        if not _EU_THOUSANDS_ONLY_RE.match(cleaned):
            raise _invalid_currency_error(raw, field_name, row_num)
        return cleaned.replace(".", "")
    return cleaned


def _parse_currency_cents(raw: str, *, field_name: str, row_num: int) -> int:
    cleaned = _USD_TOKEN_RE.sub("", raw).replace("$", "").strip()
    if not cleaned:
        return 0
    if any(ch.isalpha() for ch in cleaned):
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported non-USD currency expression '{raw}' in '{field_name}' at row {row_num}",
        )
    normalized = _normalize_currency_number(
        cleaned, raw=raw, field_name=field_name, row_num=row_num
    )
    try:
        dec = Decimal(normalized)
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
    all_date_values = [
        str(row.get(col) or "")
        for row in report_records
        for col in (start_date_col, end_date_col)
    ]
    slash_order = _infer_slash_date_order(all_date_values)

    for row_idx, row in enumerate(report_records, start=2):
        if currency_col is not None:
            curr = (row.get(currency_col) or "").strip()
            if curr and curr.upper() != "USD":
                raise AdquantError(
                    ErrorCode.INVALID_INPUT,
                    f"Unsupported currency '{curr}' at row {row_idx}; only USD is supported.",
                )

        s_date = _parse_date(
            row.get(start_date_col) or "",
            field_name=start_date_col,
            row_num=row_idx,
            slash_order=slash_order,
        )
        e_date = _parse_date(
            row.get(end_date_col) or "",
            field_name=end_date_col,
            row_num=row_idx,
            slash_order=slash_order,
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


