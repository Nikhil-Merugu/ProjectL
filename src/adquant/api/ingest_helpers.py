from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from email.message import Message
from email.parser import BytesParser
from typing import Any

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from adquant.config import resolve_project_dir
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.models import DefaultEconomicsParams


class TabularIngestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_term_csv: str | None = None
    sku_economics_csv: str | None = None
    report_filename: str = "amazon_search_term_report.csv"
    economics_filename: str = "sku_unit_economics.csv"
    snapshot_name: str | None = None
    replace: bool = True
    use_examples: bool = False
    use_bundled_examples: bool = False
    baseline_policy_version: str = "v1"
    candidate_policy_version: str = "v2"
    random_seed: int = Field(default=42, ge=0)
    default_price: Decimal | None = None
    default_margin_pct: Decimal | None = None
    default_inventory_units: int | None = None
    default_avg_daily_sales: Decimal | None = None
    default_daily_budget: Decimal | None = None
    default_initial_bid: Decimal | None = None
    column_mapping: dict[str, str] | None = None


def parse_multipart_upload(
    content_type: str, body: bytes
) -> tuple[bytes | None, str, bytes | None, str, TabularIngestPayload]:
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser().parsebytes(raw_msg)
    if not msg.is_multipart():
        raise AdquantError(ErrorCode.INVALID_INPUT, "Malformed multipart/form-data payload")
    raw_parts: dict[str, tuple[bytes, str | None]] = {}
    subparts = msg.get_payload()
    if isinstance(subparts, list):
        for part in subparts:
            if not isinstance(part, Message):
                continue
            name = part.get_param("name", header="content-disposition")
            fname = part.get_filename()
            part_payload = part.get_payload(decode=True)
            if isinstance(name, str) and isinstance(part_payload, bytes):
                if name in raw_parts:
                    raise AdquantError(
                        ErrorCode.INVALID_INPUT,
                        f"Duplicate multipart field '{name}' is not allowed",
                    )
                raw_parts[name] = (part_payload, fname)

    def _text_field(k: str) -> str | None:
        item = raw_parts.get(k)
        if item is None:
            return None
        try:
            return item[0].decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Multipart field '{k}' must be valid UTF-8 text",
            ) from exc

    rep_entry = raw_parts.get("report_file") or raw_parts.get("search_term_file")
    econ_entry = raw_parts.get("economics_file") or raw_parts.get("sku_economics_file")
    rep_bytes = rep_entry[0] if rep_entry is not None else None
    rep_name = (
        rep_entry[1]
        if rep_entry is not None and rep_entry[1]
        else "amazon_search_term_report.csv"
    )
    econ_bytes = econ_entry[0] if econ_entry is not None else None
    econ_name = (
        econ_entry[1]
        if econ_entry is not None and econ_entry[1]
        else "sku_unit_economics.csv"
    )

    raw_col_map = _text_field("column_mapping")
    parsed_col_map: dict[str, str] | None = None
    if raw_col_map:
        try:
            loaded_map = json.loads(raw_col_map)
            if not isinstance(loaded_map, dict):
                raise ValueError("column_mapping must be a JSON object")
            parsed_col_map = {str(k): str(v) for k, v in loaded_map.items() if v}
        except Exception as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Invalid column_mapping JSON: {exc}",
            ) from exc

    try:
        meta = TabularIngestPayload(
            search_term_csv=_text_field("search_term_csv"),
            sku_economics_csv=_text_field("sku_economics_csv"),
            snapshot_name=_text_field("snapshot_name"),
            replace=((_text_field("replace") or "true").lower() != "false"),
            use_examples=((_text_field("use_examples") or "false").lower() == "true"),
            use_bundled_examples=(
                (_text_field("use_bundled_examples") or "false").lower() == "true"
            ),
            baseline_policy_version=_text_field("baseline_policy_version") or "v1",
            candidate_policy_version=_text_field("candidate_policy_version") or "v2",
            random_seed=int(v) if (v := _text_field("random_seed")) else 42,
            default_price=(Decimal(v) if (v := _text_field("default_price")) else None),
            default_margin_pct=(
                Decimal(v) if (v := _text_field("default_margin_pct")) else None
            ),
            default_inventory_units=(
                int(v) if (v := _text_field("default_inventory_units")) else None
            ),
            default_avg_daily_sales=(
                Decimal(v) if (v := _text_field("default_avg_daily_sales")) else None
            ),
            default_daily_budget=(
                Decimal(v) if (v := _text_field("default_daily_budget")) else None
            ),
            default_initial_bid=(
                Decimal(v) if (v := _text_field("default_initial_bid")) else None
            ),
            column_mapping=parsed_col_map,
        )
    except (ValueError, InvalidOperation, ValidationError) as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid ingest parameter: {exc}",
        ) from exc
    return rep_bytes, rep_name, econ_bytes, econ_name, meta


def resolve_example_bytes() -> tuple[bytes, bytes]:
    ex_dir = resolve_project_dir("examples")
    str_path = ex_dir / "amazon_search_term_report.csv"
    econ_path = ex_dir / "sku_unit_economics.csv"
    if not str_path.is_file() or not econ_path.is_file():
        raise AdquantError(
            ErrorCode.NOT_FOUND,
            "Bundled example CSV files were not found under examples/",
        )
    return str_path.read_bytes(), econ_path.read_bytes()


DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request body up to max_bytes, rejecting oversized uploads early."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length.strip())
        except ValueError as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT, "Invalid Content-Length header"
            ) from exc
        if declared < 0:
            raise AdquantError(
                ErrorCode.INVALID_INPUT, "Invalid negative Content-Length header"
            )
        if declared > max_bytes:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Upload exceeds maximum allowed size of {max_bytes} bytes",
            )
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise AdquantError(
                ErrorCode.INVALID_INPUT,
                f"Upload exceeds maximum allowed size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def extract_tabular_request_inputs(
    request: Request,
    *,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> tuple[
    bytes,
    str,
    bytes | None,
    str,
    TabularIngestPayload,
    DefaultEconomicsParams,
    str | None,
]:
    ctype = request.headers.get("content-type", "")
    raw_body = await _read_bounded_body(request, max_upload_bytes)
    rep_bytes: bytes | None = None
    rep_name = "amazon_search_term_report.csv"
    econ_bytes: bytes | None = None
    econ_name = "sku_unit_economics.csv"

    if "multipart/form-data" in ctype.lower():
        rep_bytes, rep_name, econ_bytes, econ_name, payload = parse_multipart_upload(
            ctype, raw_body
        )
    else:
        try:
            payload = TabularIngestPayload.model_validate(json.loads(raw_body or b"{}"))
        except Exception as exc:
            raise AdquantError(
                ErrorCode.INVALID_INPUT, f"Invalid ingest payload: {exc}"
            ) from exc
        rep_name = payload.report_filename
        econ_name = payload.economics_filename
        if payload.search_term_csv is not None:
            rep_bytes = payload.search_term_csv.encode("utf-8")
        if payload.sku_economics_csv is not None:
            econ_bytes = payload.sku_economics_csv.encode("utf-8")

    if payload.use_examples or payload.use_bundled_examples:
        rep_bytes, econ_bytes = resolve_example_bytes()
        rep_name = "amazon_search_term_report.csv"
        econ_name = "sku_unit_economics.csv"
        snap_name: str | None = payload.snapshot_name or "examples-34d"
    else:
        snap_name = payload.snapshot_name

    if rep_bytes is None:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            "Missing Search Term Report upload (report_file / search_term_file)",
        )

    defaults_kwargs: dict[str, Any] = {}
    if payload.default_price is not None:
        defaults_kwargs["default_price"] = payload.default_price
    if payload.default_margin_pct is not None:
        defaults_kwargs["default_margin_pct"] = payload.default_margin_pct
    if payload.default_inventory_units is not None:
        defaults_kwargs["default_inventory_units"] = payload.default_inventory_units
    if payload.default_avg_daily_sales is not None:
        defaults_kwargs["default_avg_daily_sales"] = payload.default_avg_daily_sales
    if payload.default_daily_budget is not None:
        defaults_kwargs["default_daily_budget"] = payload.default_daily_budget
    if payload.default_initial_bid is not None:
        defaults_kwargs["default_initial_bid"] = payload.default_initial_bid
    try:
        default_econ = DefaultEconomicsParams(**defaults_kwargs)
    except ValidationError as exc:
        raise AdquantError(
            ErrorCode.INVALID_INPUT,
            f"Invalid default economics parameters: {exc}",
        ) from exc
    return rep_bytes, rep_name, econ_bytes, econ_name, payload, default_econ, snap_name
