from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from adquant.bidding.models import DryRunDiffReport
from adquant.db.models import (
    CampaignRecord,
    EntityUniverseRow,
    HourlyTelemetryRow,
    OperationalSnapshotRow,
    SkuRecord,
    SnapshotRecord,
)


class DefaultEconomicsParams(BaseModel):
    """Fallback SKU economics used when uploading only a Search Term Report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_price: Decimal = Field(default=Decimal("49.99"), gt=Decimal("0"))
    default_margin_pct: Decimal = Field(
        default=Decimal("40.0"), gt=Decimal("0"), le=Decimal("99.9")
    )
    default_cogs: Decimal | None = Field(default=None, ge=Decimal("0"))
    default_fba_fee: Decimal | None = Field(default=None, ge=Decimal("0"))
    default_inventory_units: int = Field(default=120, ge=0)
    default_avg_daily_sales: Decimal = Field(default=Decimal("6.0"), ge=Decimal("0"))
    default_daily_budget: Decimal = Field(default=Decimal("100.00"), ge=Decimal("0"))
    default_initial_bid: Decimal | None = Field(default=None, gt=Decimal("0"))


class SnapshotSealSummary(BaseModel):
    """Typed summary returned when an uploaded CSV/XLSX dataset is sealed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: UUID
    status: Literal["sealed"]
    warmup_start_ts: str
    eval_start_ts: str
    eval_end_ts: str
    sku_count: int
    campaign_count: int
    entity_count: int
    thin_entity_count: int
    operational_row_count: int
    telemetry_row_count: int
    checksum: str
    campaign_names: dict[str, str]
    warnings: list[str] = Field(default_factory=list)
    source_formats: dict[str, str] = Field(default_factory=dict)
    initial_bid_source: str = "imported_cpc_seed"


# Backward-compatible alias for earlier Phase 11 references.
CsvImportResult = SnapshotSealSummary


@dataclass(frozen=True, slots=True)
class ParsedCsvDataset:
    snapshot: SnapshotRecord
    skus: list[SkuRecord]
    campaigns: list[CampaignRecord]
    entity_universe: list[EntityUniverseRow]
    operational_snapshots: list[OperationalSnapshotRow]
    hourly_telemetry: list[HourlyTelemetryRow]
    campaign_names: dict[str, str]
    checksum: str
    warnings: list[str] = field(default_factory=list)
    source_formats: dict[str, str] = field(default_factory=dict)
    initial_bid_source: str = "imported_cpc_seed"


class ColumnFieldProposal(BaseModel):
    """Single canonical field mapping candidate returned before ingestion confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_column: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    detected_language: str = "en"
    currency_symbol: str | None = None
    rationale: str = ""


class ProposedColumnMapping(BaseModel):
    """Full header mapping proposal from 3 sample rows + deterministic invariant check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mapping_status: Literal["exact_match", "needs_mapping_proposal"]
    detected_format: Literal["csv", "xlsx"]
    filename: str
    detected_language: str = "en"
    currency_symbol: str | None = None
    mapper_mode: Literal["exact_match", "llm", "deterministic_heuristic", "manual"]
    provider: str | None = None
    model: str | None = None
    headers: list[str]
    sample_rows: list[dict[str, str]]
    mappings: dict[str, ColumnFieldProposal]
    simple_mapping: dict[str, str] = Field(default_factory=dict)
    unmapped_required_fields: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    sample_invariants_valid: bool = True


class TabularPreviewResult(BaseModel):
    """Bounded header + at-most-3-row preview extracted prior to DB or LLM calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    detected_format: Literal["csv", "xlsx"]
    filename: str
    mapping_status: Literal["exact_match", "needs_mapping_proposal"]
    total_rows_sampled_from: int = Field(ge=0)
    headers: list[str]
    sample_rows: list[dict[str, str]]
    exact_column_map: dict[str, str] = Field(default_factory=dict)


class ReportInspectionResult(BaseModel):
    """Non-mutating pre-flight summary and proposed default economics for uploaded reports."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    detected_format: Literal["csv", "xlsx"]
    report_filename: str
    row_count: int = Field(ge=0)
    start_date: str
    end_date: str
    distinct_campaigns: int = Field(ge=0)
    campaign_names: list[str]
    distinct_search_terms: int = Field(ge=0)
    distinct_entities: int = Field(ge=0)
    distinct_skus: int = Field(ge=0)
    thin_data_entities: int = Field(ge=0)
    thin_data_ratio: float = Field(ge=0.0, le=1.0)
    total_impressions: int = Field(ge=0)
    total_clicks: int = Field(ge=0)
    total_orders: int = Field(ge=0)
    total_spend_cents: int = Field(ge=0)
    total_revenue_cents: int = Field(ge=0)
    observed_aov_p50_cents: int | None = None
    observed_aov_p90_cents: int | None = None
    observed_cpc_p50_cents: int | None = None
    observed_cpc_p90_cents: int | None = None
    has_economics_file: bool
    economics_format: Literal["csv", "xlsx"] | None = None
    economics_aligned: bool
    ready_to_execute: bool
    needs_economics_confirmation: bool
    needs_column_mapping_confirmation: bool = False
    proposed_column_mapping: ProposedColumnMapping | None = None
    proposed_defaults: DefaultEconomicsParams
    proposed_defaults_note: str
    warnings: list[str] = Field(default_factory=list)


class ConfirmAndRunResult(BaseModel):
    """Combined seal + v1/v2 replay + bulksheet link output after confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot: SnapshotSealSummary
    dry_run: DryRunDiffReport
    bulksheet_csv_url: str
    bulksheet_xlsx_url: str
