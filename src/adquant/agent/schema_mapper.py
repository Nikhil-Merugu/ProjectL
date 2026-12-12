from __future__ import annotations

import json
import re
from typing import Literal

import httpx

from adquant.agent.providers import (
    LlmProviderName,
    init_conversation,
    invoke_provider_turn,
    resolve_provider_from_hint,
    sanitize_secret_text,
    validate_provider_model,
)
from adquant.config import Settings, get_settings
from adquant.errors import AdquantError
from adquant.ingest.csv_importer import (
    CANONICAL_REPORT_FIELDS,
    REQUIRED_CANONICAL_REPORT_FIELDS,
    extract_tabular_preview,
    parse_currency_cents_value,
    parse_date_value,
    parse_int_value,
)
from adquant.ingest.models import (
    ColumnFieldProposal,
    ProposedColumnMapping,
    TabularPreviewResult,
)

# Multilingual & agency header synonyms ordered by exact/priority specificity.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "campaign_name": (
        "campaign name",
        "campaign",
        "kampagnenname",
        "kampagne",
        "campana",
        "campaña",
        "nombre de campaña",
        "nom de la campagne",
        "campagne",
        "campagna",
    ),
    "search_term": (
        "customer search term",
        "search term",
        "suchbegriff",
        "kundensuchbegriff",
        "keyword text",
        "keyword",
        "search query",
        "query",
        "termino de busqueda",
        "término de búsqueda",
        "terme de recherche",
        "termine di ricerca",
    ),
    "impressions": (
        "impressions",
        "impressionen",
        "impresiones",
        "impressioni",
        "impr",
        "views",
    ),
    "clicks": (
        "clicks",
        "klicks",
        "clics",
        "clic",
    ),
    "spend": (
        "spend",
        "total spend (usd)",
        "total spend",
        "total cost ($)",
        "total cost",
        "cost",
        "ausgaben",
        "kosten",
        "gasto",
        "inversion",
        "inversión",
        "depenses",
        "dépenses",
        "spesa",
    ),
    "sales": (
        "7 day total sales",
        "sales",
        "total sales",
        "attributed sales",
        "revenue",
        "umsatz",
        "verkaufe",
        "verkäufe",
        "ventas",
        "ingresos",
        "chiffre d'affaires",
        "vendite",
    ),
    "orders": (
        "7 day total orders (#)",
        "7 day total orders",
        "purchases",
        "orders",
        "conversions",
        "bestellungen",
        "auftrage",
        "aufträge",
        "pedidos",
        "compras",
        "commandes",
        "ordini",
    ),
    "start_date": (
        "start date",
        "startdatum",
        "fecha de inicio",
        "date",
        "datum",
        "fecha",
        "debut",
        "début",
        "data",
        "day",
    ),
    "end_date": (
        "end date",
        "enddatum",
        "fecha de fin",
        "data fine",
        "fin",
    ),
    "currency": (
        "currency",
        "wahrung",
        "währung",
        "moneda",
        "divisa",
        "devise",
        "valuta",
    ),
    "ad_group_name": (
        "ad group name",
        "ad group",
        "anzeigengruppe",
        "grupo de anuncios",
        "groupe d'annonces",
        "gruppo di annunci",
    ),
    "targeting": (
        "targeting",
        "ausrichtung",
        "segmentacion",
        "segmentación",
        "ciblage",
    ),
}

_DE_MARKERS = {
    "kampagnenname",
    "kampagne",
    "suchbegriff",
    "impressionen",
    "klicks",
    "ausgaben",
    "umsatz",
    "bestellungen",
    "datum",
    "währung",
}
_ES_MARKERS = {
    "campaña",
    "campana",
    "término",
    "impresiones",
    "clics",
    "gasto",
    "ventas",
    "pedidos",
    "fecha",
    "moneda",
}
_FR_MARKERS = {"campagne", "dépenses", "depenses", "commandes", "devise", "chiffre d'affaires"}


def _norm_header(header: str) -> str:
    cleaned = re.sub(r"[_\-]+", " ", header.strip().lower())
    return re.sub(r"\s+", " ", cleaned)


def _detect_language_and_currency(
    headers: list[str],
    sample_rows: list[dict[str, str]],
) -> tuple[str, str | None]:
    joined_hdr = " ".join(_norm_header(h) for h in headers)
    tokens = set(joined_hdr.split()) | {_norm_header(h) for h in headers}
    lang = "en"
    if tokens & _DE_MARKERS:
        lang = "de"
    elif tokens & _ES_MARKERS:
        lang = "es"
    elif tokens & _FR_MARKERS:
        lang = "fr"

    currency_symbol: str | None = None
    for row in sample_rows:
        for val in row.values():
            s = str(val)
            if "$" in s or "USD" in s.upper():
                currency_symbol = "$"
                break
            if "€" in s or "EUR" in s.upper():
                currency_symbol = "€"
                break
            if "£" in s or "GBP" in s.upper():
                currency_symbol = "£"
                break
        if currency_symbol is not None:
            break
    if currency_symbol is None:
        if "($)" in joined_hdr or "(usd)" in joined_hdr:
            currency_symbol = "$"
        elif "(€)" in joined_hdr or "(eur)" in joined_hdr:
            currency_symbol = "€"
    return lang, currency_symbol


def _heuristic_propose_mapping(
    preview: TabularPreviewResult,
) -> tuple[dict[str, ColumnFieldProposal], str, str | None, list[str]]:
    lang, curr_sym = _detect_language_and_currency(preview.headers, preview.sample_rows)
    used_sources: set[str] = set()
    proposals: dict[str, ColumnFieldProposal] = {}
    warnings: list[str] = []

    norm_to_orig: list[tuple[str, str]] = [(_norm_header(h), h) for h in preview.headers]

    for canonical in CANONICAL_REPORT_FIELDS:
        synonyms = _SYNONYMS.get(canonical, ())
        matched_src: str | None = None
        best_conf = 0.0
        rationale = ""

        # Allow end_date to share a single date column after checking dedicated synonyms.
        allow_reuse = canonical == "end_date"

        # Pass 1: exact normalized match against synonyms
        for syn in synonyms:
            for norm_h, orig_h in norm_to_orig:
                if (orig_h in used_sources) and not allow_reuse:
                    continue
                if norm_h == syn:
                    matched_src = orig_h
                    best_conf = 0.96
                    rationale = f"Matched header '{orig_h}' via exact synonym '{syn}'."
                    break
            if matched_src is not None:
                break

        # Pass 2: prefix / phrase containment match (e.g. "Total Cost ($)" -> "total cost")
        if matched_src is None:
            for syn in synonyms:
                for norm_h, orig_h in norm_to_orig:
                    if (orig_h in used_sources) and not allow_reuse:
                        continue
                    stripped_parens = re.sub(r"\([^)]*\)", "", norm_h).strip()
                    if (
                        stripped_parens == syn
                        or norm_h.startswith(f"{syn} ")
                        or syn in stripped_parens.split()
                    ):
                        matched_src = orig_h
                        best_conf = 0.85
                        rationale = f"Matched header '{orig_h}' via phrase similarity to '{syn}'."
                        break
                if matched_src is not None:
                    break

        if matched_src is not None:
            used_sources.add(matched_src)

        proposals[canonical] = ColumnFieldProposal(
            source_column=matched_src,
            confidence=best_conf,
            detected_language=lang,
            currency_symbol=curr_sym if canonical in {"spend", "sales", "currency"} else None,
            rationale=rationale or f"No confident header match found for '{canonical}'.",
        )

    # Single-column date fallback: map end_date -> start_date column when needed.
    if (
        proposals["end_date"].source_column is None
        and proposals["start_date"].source_column is not None
    ):
        s_src = proposals["start_date"].source_column
        proposals["end_date"] = ColumnFieldProposal(
            source_column=s_src,
            confidence=0.9,
            detected_language=lang,
            rationale=f"Single date column '{s_src}' reused for end_date.",
        )

    return proposals, lang, curr_sym, warnings


def validate_proposed_mapping_against_samples(
    *,
    proposals: dict[str, ColumnFieldProposal],
    sample_rows: list[dict[str, str]],
    headers: list[str],
) -> tuple[dict[str, ColumnFieldProposal], list[str], list[str], bool]:
    """Deterministically validate a proposed column map against up to 3 sample rows."""
    header_lookup = {h.strip().lower(): h for h in headers}
    cleaned_proposals = dict(proposals)
    warnings: list[str] = []
    unmapped_required: list[str] = []
    invariants_ok = True

    # Ensure mapped source columns exist verbatim in file headers
    for canonical, prop in list(cleaned_proposals.items()):
        if prop.source_column is None or not prop.source_column.strip():
            continue
        actual = header_lookup.get(prop.source_column.strip().lower())
        if actual is None:
            invariants_ok = False
            warnings.append(
                f"Proposed source column '{prop.source_column}' for '{canonical}' "
                "does not exist in file headers."
            )
            cleaned_proposals[canonical] = prop.model_copy(
                update={"source_column": None, "confidence": 0.0}
            )
        elif actual != prop.source_column:
            cleaned_proposals[canonical] = prop.model_copy(update={"source_column": actual})

    if (
        cleaned_proposals.get("end_date") is None
        or cleaned_proposals["end_date"].source_column is None
    ) and (
        cleaned_proposals.get("start_date") is not None
        and cleaned_proposals["start_date"].source_column is not None
    ):
        s_prop = cleaned_proposals["start_date"]
        cleaned_proposals["end_date"] = ColumnFieldProposal(
            source_column=s_prop.source_column,
            confidence=s_prop.confidence,
            detected_language=s_prop.detected_language,
            rationale="Defaulted end_date to start_date single-date column.",
        )

    for req in REQUIRED_CANONICAL_REPORT_FIELDS:
        req_prop = cleaned_proposals.get(req)
        if req_prop is None or req_prop.source_column is None:
            unmapped_required.append(req)

    if unmapped_required:
        invariants_ok = False
        warnings.append(
            f"Unmapped required canonical field(s): {', '.join(unmapped_required)}"
        )
        return cleaned_proposals, unmapped_required, warnings, invariants_ok

    # Verify parseability & impressions >= clicks >= orders on every sample row
    def _src(field: str) -> str:
        return str(cleaned_proposals[field].source_column)

    for idx, row in enumerate(sample_rows, start=1):
        try:
            s_dt = parse_date_value(
                row.get(_src("start_date")) or "", field_name=_src("start_date"), row_num=idx + 1
            )
            e_dt = parse_date_value(
                row.get(_src("end_date")) or "", field_name=_src("end_date"), row_num=idx + 1
            )
            if e_dt < s_dt:
                invariants_ok = False
                warnings.append(f"Sample row {idx}: End Date precedes Start Date.")
        except AdquantError as exc:
            invariants_ok = False
            warnings.append(f"Sample row {idx} date parse error: {exc.message}")

        if not (row.get(_src("campaign_name")) or "").strip():
            invariants_ok = False
            warnings.append(f"Sample row {idx}: Empty mapped campaign_name.")
        if not (row.get(_src("search_term")) or "").strip():
            invariants_ok = False
            warnings.append(f"Sample row {idx}: Empty mapped search_term.")

        impr_val: int | None = None
        clicks_val: int | None = None
        orders_val: int | None = None
        try:
            impr_val = parse_int_value(
                row.get(_src("impressions")) or "", field_name=_src("impressions"), row_num=idx + 1
            )
        except AdquantError as exc:
            invariants_ok = False
            warnings.append(f"Sample row {idx} impressions invalid: {exc.message}")

        try:
            clicks_val = parse_int_value(
                row.get(_src("clicks")) or "", field_name=_src("clicks"), row_num=idx + 1
            )
        except AdquantError as exc:
            invariants_ok = False
            warnings.append(f"Sample row {idx} clicks invalid: {exc.message}")

        try:
            orders_val = parse_int_value(
                row.get(_src("orders")) or "", field_name=_src("orders"), row_num=idx + 1
            )
        except AdquantError as exc:
            invariants_ok = False
            warnings.append(f"Sample row {idx} orders invalid: {exc.message}")

        for curr_field in ("spend", "sales"):
            try:
                _ = parse_currency_cents_value(
                    row.get(_src(curr_field)) or "",
                    field_name=_src(curr_field),
                    row_num=idx + 1,
                )
            except AdquantError as exc:
                invariants_ok = False
                warnings.append(f"Sample row {idx} {curr_field} currency invalid: {exc.message}")

        if impr_val is not None and clicks_val is not None and impr_val < clicks_val:
            invariants_ok = False
            warnings.append(
                f"Sample row {idx} violates invariant impressions >= clicks "
                f"({impr_val} < {clicks_val}); check if Impressions and Clicks are inverted."
            )
            for f in ("impressions", "clicks"):
                cleaned_proposals[f] = cleaned_proposals[f].model_copy(
                    update={"confidence": min(cleaned_proposals[f].confidence, 0.25)}
                )

        if clicks_val is not None and orders_val is not None and orders_val > clicks_val:
            warnings.append(
                f"Sample row {idx}: orders ({orders_val}) exceeds clicks ({clicks_val}); "
                "multi-unit order clamping will apply during ingestion."
            )

    return cleaned_proposals, unmapped_required, list(dict.fromkeys(warnings)), invariants_ok


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    return txt


def _extract_json_object_text(raw_text: str) -> str:
    txt = _strip_json_fences(raw_text)
    if txt.startswith("{") and txt.endswith("}"):
        return txt
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        return txt[start : end + 1]
    return txt


async def _propose_via_llm(
    *,
    preview: TabularPreviewResult,
    provider: LlmProviderName,
    model: str,
    api_key: str,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[dict[str, ColumnFieldProposal], str, str | None, list[str]]:
    default_lang, default_curr = _detect_language_and_currency(
        preview.headers, preview.sample_rows
    )
    prompt_payload = {
        "task": "Map foreign or custom spreadsheet headers to canonical adquant fields.",
        "canonical_fields": list(CANONICAL_REPORT_FIELDS),
        "required_fields": list(REQUIRED_CANONICAL_REPORT_FIELDS),
        "source_headers": preview.headers,
        "sample_rows": preview.sample_rows,
        "output_schema": {
            "detected_language": "ISO 639-1 code e.g. en, de, es, fr",
            "currency_symbol": "e.g. $, €, £, or null",
            "mappings": {
                "<canonical_field>": {
                    "source_column": "exact string from source_headers or null",
                    "confidence": "float 0.0..1.0",
                    "rationale": "brief explanation",
                }
            },
        },
        "rules": [
            "Return STRICT valid JSON only (no prose outside JSON).",
            "Every mapped source_column MUST match an exact header in source_headers.",
            "Ensure impressions >= clicks >= orders across sample_rows.",
        ],
    }
    history = init_conversation(provider, prompt_payload)
    async with httpx.AsyncClient(timeout=30.0, transport=http_transport) as http:
        turn = await invoke_provider_turn(
            http=http,
            provider=provider,
            model=model,
            api_key=api_key,
            history=history,
            mcp_tools=[],
        )

    parsed = json.loads(_extract_json_object_text(turn.text))
    if not isinstance(parsed, dict):
        raise ValueError("LLM schema mapper did not return a JSON object")

    lang = str(parsed.get("detected_language") or default_lang).strip().lower() or default_lang
    raw_curr = parsed.get("currency_symbol")
    curr_sym = (
        str(raw_curr).strip()
        if raw_curr is not None and str(raw_curr).strip()
        else default_curr
    )
    raw_map = parsed.get("mappings") or {}

    proposals: dict[str, ColumnFieldProposal] = {}
    for canonical in CANONICAL_REPORT_FIELDS:
        entry = raw_map.get(canonical)
        if isinstance(entry, str):
            proposals[canonical] = ColumnFieldProposal(
                source_column=entry,
                confidence=0.9,
                detected_language=lang,
                currency_symbol=curr_sym if canonical in {"spend", "sales", "currency"} else None,
                rationale="Mapped by BYOK LLM schema mapper.",
            )
        elif isinstance(entry, dict):
            src = entry.get("source_column")
            conf_raw = entry.get("confidence", 0.9)
            try:
                conf = max(0.0, min(1.0, float(conf_raw)))
            except (TypeError, ValueError):
                conf = 0.8
            proposals[canonical] = ColumnFieldProposal(
                source_column=str(src) if src is not None and str(src).strip() else None,
                confidence=conf,
                detected_language=lang,
                currency_symbol=curr_sym if canonical in {"spend", "sales", "currency"} else None,
                rationale=str(entry.get("rationale") or "Mapped by BYOK LLM schema mapper."),
            )
        else:
            proposals[canonical] = ColumnFieldProposal(
                source_column=None,
                confidence=0.0,
                detected_language=lang,
                rationale=f"No mapping returned for '{canonical}'.",
            )

    return proposals, lang, curr_sym, []


async def propose_column_mapping(
    *,
    report_bytes: bytes,
    report_filename: str = "amazon_search_term_report.csv",
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    settings: Settings | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> ProposedColumnMapping:
    """Propose canonical field mappings from headers + up to 3 sample rows safely."""
    preview = extract_tabular_preview(report_filename, report_bytes, max_rows=3)
    cfg = settings or get_settings()

    if preview.mapping_status == "exact_match":
        lang, curr_sym = _detect_language_and_currency(preview.headers, preview.sample_rows)
        exact_props = {
            canonical: ColumnFieldProposal(
                source_column=preview.exact_column_map.get(canonical),
                confidence=1.0 if canonical in preview.exact_column_map else 0.0,
                detected_language=lang,
                currency_symbol=curr_sym if canonical in {"spend", "sales", "currency"} else None,
                rationale=(
                    "Exact allowlist header match."
                    if canonical in preview.exact_column_map
                    else f"Optional field '{canonical}' not present."
                ),
            )
            for canonical in CANONICAL_REPORT_FIELDS
        }
        checked, unmapped, warnings, inv_ok = validate_proposed_mapping_against_samples(
            proposals=exact_props,
            sample_rows=preview.sample_rows,
            headers=preview.headers,
        )
        simple = {k: str(v.source_column) for k, v in checked.items() if v.source_column}
        return ProposedColumnMapping(
            mapping_status="exact_match",
            detected_format=preview.detected_format,
            filename=report_filename,
            detected_language=lang,
            currency_symbol=curr_sym,
            mapper_mode="exact_match",
            headers=preview.headers,
            sample_rows=preview.sample_rows,
            mappings=checked,
            simple_mapping=simple,
            unmapped_required_fields=unmapped,
            validation_warnings=warnings,
            sample_invariants_valid=inv_ok,
        )

    effective_key = ""
    if llm_provider != "deterministic":
        if llm_api_key is not None and llm_api_key.strip():
            effective_key = llm_api_key.strip()
        elif cfg.llm_api_key is not None:
            effective_key = cfg.llm_api_key.get_secret_value().strip()

    mapper_mode: Literal["llm", "deterministic_heuristic"] = "deterministic_heuristic"
    used_provider: str | None = None
    used_model: str | None = None
    extra_warnings: list[str] = []

    if effective_key and llm_provider != "deterministic":
        resolved_provider = resolve_provider_from_hint(
            requested_provider=llm_provider,
            settings_provider=cfg.llm_provider,
            api_key=effective_key,
        )
        resolved_model = validate_provider_model(resolved_provider, llm_model or cfg.llm_model)
        try:
            proposals, lang, curr_sym, llm_warns = await _propose_via_llm(
                preview=preview,
                provider=resolved_provider,
                model=resolved_model,
                api_key=effective_key,
                http_transport=http_transport,
            )
            mapper_mode = "llm"
            used_provider = resolved_provider
            used_model = resolved_model
            extra_warnings.extend(llm_warns)
        except Exception as exc:
            sanitized = sanitize_secret_text(str(exc), effective_key)
            extra_warnings.append(
                f"LLM schema mapper fallback ({resolved_provider}): {sanitized}"
            )
            proposals, lang, curr_sym, h_warns = _heuristic_propose_mapping(preview)
            extra_warnings.extend(h_warns)
    else:
        proposals, lang, curr_sym, h_warns = _heuristic_propose_mapping(preview)
        extra_warnings.extend(h_warns)

    checked, unmapped, val_warnings, inv_ok = validate_proposed_mapping_against_samples(
        proposals=proposals,
        sample_rows=preview.sample_rows,
        headers=preview.headers,
    )
    if curr_sym in {"€", "£"}:
        extra_warnings.append(
            f"Detected non-USD currency symbol '{curr_sym}'; "
            "report ingestion currently supports USD currency expressions only."
        )
    simple = {k: str(v.source_column) for k, v in checked.items() if v.source_column}
    all_warnings = list(dict.fromkeys([*extra_warnings, *val_warnings]))

    return ProposedColumnMapping(
        mapping_status="needs_mapping_proposal",
        detected_format=preview.detected_format,
        filename=report_filename,
        detected_language=lang,
        currency_symbol=curr_sym,
        mapper_mode=mapper_mode,
        provider=used_provider,
        model=used_model,
        headers=preview.headers,
        sample_rows=preview.sample_rows,
        mappings=checked,
        simple_mapping=simple,
        unmapped_required_fields=unmapped,
        validation_warnings=all_warnings,
        sample_invariants_valid=inv_ok,
    )
