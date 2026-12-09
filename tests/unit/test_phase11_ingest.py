from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from pydantic import SecretStr

from adquant.api.main import create_app
from adquant.config import Settings
from adquant.db.models import (
    BatchVerificationResult,
    BidDecisionRow,
    EntityUniverseArrays,
    EntityUniverseRow,
    HourlyTelemetryArrays,
    HourlyTelemetryRow,
    OperationalSnapshotArrays,
    OperationalSnapshotRow,
    PolicyRecord,
    RunRecord,
    SkuRecord,
    SnapshotRecord,
    compute_decision_checksum,
    compute_telemetry_checksum,
    ensure_utc,
)
from adquant.db.models import (
    PolicyConfig as DbPolicyConfig,
)
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.bulksheet_exporter import (
    BULKSHEET_COLUMNS,
    export_bulksheet_csv,
    export_bulksheet_xlsx,
)
from adquant.ingest.csv_importer import import_tabular_snapshot, parse_amazon_tabular_bundle
from adquant.ingest.models import DefaultEconomicsParams
from adquant.metrics.validators import AccessContext


class _IngestPgRepo:
    def __init__(self) -> None:
        self.skus: dict[str, SkuRecord] = {}
        self.campaigns: dict[UUID, Any] = {}
        self.snapshots: dict[UUID, SnapshotRecord] = {}
        self.runs: dict[UUID, RunRecord] = {}
        v1 = DbPolicyConfig(prior_strength=20, target_profit_factor=0.8)
        v2 = DbPolicyConfig(prior_strength=40, target_profit_factor=0.7)
        self.policies: dict[str, PolicyRecord] = {
            "v1": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000001"),
                version="v1",
                name="Default",
                config=v1,
                config_digest=v1.digest(),
                is_active=True,
            ),
            "v2": PolicyRecord(
                policy_id=UUID("00000000-0000-0000-0000-000000000002"),
                version="v2",
                name="Candidate",
                config=v2,
                config_digest=v2.digest(),
                is_active=True,
            ),
        }

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def register_policy(
        self,
        *,
        policy_id: UUID,
        version: str,
        name: str,
        config: DbPolicyConfig,
        is_active: bool = True,
    ) -> PolicyRecord:
        existing = self.policies.get(version)
        if existing is not None:
            return existing
        rec = PolicyRecord(
            policy_id=policy_id,
            version=version,
            name=name,
            config=config,
            config_digest=config.digest(),
            is_active=is_active,
        )
        self.policies[version] = rec
        return rec

    async def get_policy(self, version: str) -> PolicyRecord:
        return self.policies[version]

    async def upsert_skus(self, skus: Sequence[SkuRecord]) -> None:
        for s in skus:
            self.skus[s.sku_id] = s

    async def upsert_campaigns(self, campaigns: Sequence[Any]) -> None:
        for c in campaigns:
            self.campaigns[c.campaign_id] = c

    async def find_snapshot(self, snapshot_id: UUID) -> SnapshotRecord | None:
        return self.snapshots.get(snapshot_id)

    async def delete_snapshot(self, snapshot_id: UUID) -> None:
        self.snapshots.pop(snapshot_id, None)

    async def create_snapshot(self, snapshot: SnapshotRecord) -> SnapshotRecord:
        self.snapshots[snapshot.snapshot_id] = snapshot
        return snapshot

    async def seal_snapshot(
        self,
        *,
        snapshot_id: UUID,
        entity_count: int,
        telemetry_row_count: int,
        checksum: str,
        manifest_json: dict[str, Any],
    ) -> SnapshotRecord:
        snap = self.snapshots[snapshot_id].model_copy(
            update={
                "entity_count": entity_count,
                "telemetry_row_count": telemetry_row_count,
                "checksum": checksum,
                "manifest_json": manifest_json,
                "status": "sealed",
            }
        )
        self.snapshots[snapshot_id] = snap
        return snap

    async def get_snapshot(self, snapshot_id: UUID) -> SnapshotRecord:
        return self.snapshots[snapshot_id]

    async def verify_snapshot_sealed(self, snapshot_id: UUID) -> SnapshotRecord:
        return self.snapshots[snapshot_id]

    async def list_snapshots(self, *, limit: int = 50) -> list[SnapshotRecord]:
        return list(reversed(list(self.snapshots.values())))[:limit]

    async def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        return list(reversed(list(self.runs.values())))[:limit]

    async def acquire_run_lock(
        self,
        *,
        run_id: UUID,
        run_type: str,
        snapshot_id: UUID,
        start_ts: datetime,
        end_ts: datetime,
        random_seed: int,
        request_payload_hash: str,
        policy_version: str | None = None,
        parent_run_id: UUID | None = None,
        idempotency_key: str | None = None,
        reproducibility_manifest: dict[str, Any] | None = None,
    ) -> tuple[RunRecord, bool]:
        rec = RunRecord(
            run_id=run_id,
            parent_run_id=parent_run_id,
            run_type=run_type,  # type: ignore[arg-type]
            status="running",
            policy_version=policy_version,
            snapshot_id=snapshot_id,
            start_ts=ensure_utc(start_ts),
            end_ts=ensure_utc(end_ts),
            random_seed=random_seed,
            idempotency_key=idempotency_key,
            request_payload_hash=request_payload_hash,
            reproducibility_manifest=reproducibility_manifest or {},
        )
        self.runs[run_id] = rec
        return rec, False

    async def complete_run(
        self,
        *,
        run_id: UUID,
        expected_row_count: int,
        actual_row_count: int,
        output_checksum: str,
    ) -> RunRecord:
        upd = self.runs[run_id].model_copy(
            update={
                "status": "completed",
                "expected_row_count": expected_row_count,
                "actual_row_count": actual_row_count,
                "output_checksum": output_checksum,
            }
        )
        self.runs[run_id] = upd
        return upd

    async def get_run(self, run_id: UUID) -> RunRecord:
        return self.runs[run_id]


class _IngestChRepo:
    def __init__(self) -> None:
        self.eu: dict[UUID, list[EntityUniverseRow]] = {}
        self.op: dict[UUID, list[OperationalSnapshotRow]] = {}
        self.tel: dict[UUID, list[HourlyTelemetryRow]] = {}
        self.decisions: dict[UUID, list[BidDecisionRow]] = {}

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def delete_snapshot_data(self, snapshot_id: UUID) -> None:
        self.eu.pop(snapshot_id, None)
        self.op.pop(snapshot_id, None)
        self.tel.pop(snapshot_id, None)

    async def insert_entity_universe(
        self, snapshot_id: UUID, rows: Sequence[EntityUniverseRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.eu[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="ok")

    async def insert_operational_snapshots(
        self, snapshot_id: UUID, rows: Sequence[OperationalSnapshotRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.op[snapshot_id] = r
        return BatchVerificationResult(expected_rows=len(r), verified_rows=len(r), checksum="ok")

    async def insert_hourly_telemetry(
        self, snapshot_id: UUID, rows: Sequence[HourlyTelemetryRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.tel[snapshot_id] = r
        return BatchVerificationResult(
            expected_rows=len(r), verified_rows=len(r), checksum=compute_telemetry_checksum(r)
        )

    async def read_entity_universe_arrays(self, snapshot_id: UUID) -> EntityUniverseArrays:
        rows = sorted(self.eu.get(snapshot_id, []), key=lambda x: (x.campaign_id, x.search_term))
        return EntityUniverseArrays(
            campaign_ids=[r.campaign_id for r in rows],
            search_terms=[r.search_term for r in rows],
            sku_ids=[r.sku_id for r in rows],
            cluster_ids=[r.cluster_id for r in rows],
            is_thin_data=np.array([r.is_thin_data for r in rows], dtype=bool),
            initial_bid_cents=np.array([r.initial_bid_cents for r in rows], dtype=np.float64),
        )

    async def read_hourly_telemetry_arrays(
        self, snapshot_id: UUID, start_ts: datetime, end_ts: datetime
    ) -> HourlyTelemetryArrays:
        s_utc, e_utc = ensure_utc(start_ts), ensure_utc(end_ts)
        rows = [
            r
            for r in self.tel.get(snapshot_id, [])
            if s_utc <= ensure_utc(r.hour_ts) < e_utc
        ]
        return HourlyTelemetryArrays(
            hour_ts=[r.hour_ts for r in rows],
            campaign_ids=[r.campaign_id for r in rows],
            search_terms=[r.search_term for r in rows],
            sku_ids=[r.sku_id for r in rows],
            cluster_ids=[r.cluster_id for r in rows],
            impressions=np.array([r.impressions for r in rows], dtype=np.uint32),
            clicks=np.array([r.clicks for r in rows], dtype=np.uint32),
            orders=np.array([r.orders for r in rows], dtype=np.uint32),
            spend_cents=np.array([r.spend_cents for r in rows], dtype=np.uint64),
            revenue_cents=np.array([r.revenue_cents for r in rows], dtype=np.uint64),
        )

    async def read_operational_snapshots_at_hour(
        self, snapshot_id: UUID, decision_hour: datetime
    ) -> OperationalSnapshotArrays:
        s_utc = ensure_utc(decision_hour)
        e_utc = s_utc + timedelta(hours=1)
        rows = [
            r
            for r in self.op.get(snapshot_id, [])
            if s_utc <= ensure_utc(r.effective_hour_ts) < e_utc
        ]
        return OperationalSnapshotArrays(
            sku_ids=[r.sku_id for r in rows],
            campaign_ids=[r.campaign_id for r in rows],
            effective_hour_ts=[r.effective_hour_ts for r in rows],
            price_cents=np.array([r.price_cents for r in rows], dtype=np.int64),
            cogs_cents=np.array([r.cogs_cents for r in rows], dtype=np.int64),
            fulfillment_fee_cents=np.array([r.fulfillment_fee_cents for r in rows], dtype=np.int64),
            margin_fraction=np.array([r.margin_fraction for r in rows], dtype=np.float64),
            inventory_units=np.array([r.inventory_units for r in rows], dtype=np.uint64),
            avg_daily_sales=np.array([r.avg_daily_sales for r in rows], dtype=np.float64),
            daily_budget_cents=np.array([r.daily_budget_cents for r in rows], dtype=np.uint64),
            campaign_statuses=[r.campaign_status for r in rows],
        )

    async def read_prior_run_bids(
        self, run_id: UUID, decision_hour: datetime
    ) -> dict[tuple[UUID, str], float]:
        _ = (run_id, decision_hour)
        return {}

    async def insert_bid_decisions(
        self, run_id: UUID, rows: Sequence[BidDecisionRow]
    ) -> BatchVerificationResult:
        r = list(rows)
        self.decisions[run_id] = r
        return BatchVerificationResult(
            expected_rows=len(r), verified_rows=len(r), checksum=compute_decision_checksum(r)
        )


def _csv_text_to_xlsx_bytes(csv_text: str, sheet_title: str) -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = sheet_title
    reader = csv.reader(io.StringIO(csv_text))
    for r_idx, row in enumerate(reader):
        if r_idx == 0:
            ws.append(row)
            continue
        converted: list[object] = []
        for c_idx, val in enumerate(row):
            if c_idx in (0, 1) and len(val) == 10 and val[4] == "-":
                converted.append(date.fromisoformat(val))
            elif val.isdigit():
                converted.append(int(val))
            else:
                converted.append(val)
        ws.append(converted)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@pytest.mark.parametrize("use_bom", [False, True])
@pytest.mark.asyncio
async def test_identical_seal_summary_between_csv_bom_and_xlsx(use_bom: bool) -> None:
    root = Path(__file__).resolve().parents[2]
    report_csv_text = (root / "examples" / "amazon_search_term_report.csv").read_text(
        encoding="utf-8"
    )
    econ_csv_text = (root / "examples" / "sku_unit_economics.csv").read_text(encoding="utf-8")

    csv_encoding = "utf-8-sig" if use_bom else "utf-8"
    report_csv_bytes = report_csv_text.encode(csv_encoding)
    econ_csv_bytes = econ_csv_text.encode(csv_encoding)
    report_xlsx_bytes = _csv_text_to_xlsx_bytes(report_csv_text, "Sponsored Products Report")
    econ_xlsx_bytes = _csv_text_to_xlsx_bytes(econ_csv_text, "Economics")

    pg_csv, ch_csv = _IngestPgRepo(), _IngestChRepo()
    pg_xlsx, ch_xlsx = _IngestPgRepo(), _IngestChRepo()

    csv_summary = await import_tabular_snapshot(
        report_bytes=report_csv_bytes,
        report_filename="amazon_search_term_report.csv",
        economics_bytes=econ_csv_bytes,
        economics_filename="sku_unit_economics.csv",
        pg_repo=pg_csv,  # type: ignore[arg-type]
        ch_repo=ch_csv,  # type: ignore[arg-type]
    )
    xlsx_summary = await import_tabular_snapshot(
        report_bytes=report_xlsx_bytes,
        report_filename="amazon_search_term_report.xlsx",
        economics_bytes=econ_xlsx_bytes,
        economics_filename="sku_unit_economics.xlsx",
        pg_repo=pg_xlsx,  # type: ignore[arg-type]
        ch_repo=ch_xlsx,  # type: ignore[arg-type]
    )

    assert csv_summary.snapshot_id == xlsx_summary.snapshot_id
    assert csv_summary.checksum == xlsx_summary.checksum
    assert csv_summary.entity_count == xlsx_summary.entity_count
    assert csv_summary.thin_entity_count == xlsx_summary.thin_entity_count
    assert csv_summary.telemetry_row_count == xlsx_summary.telemetry_row_count
    assert csv_summary.campaign_names == xlsx_summary.campaign_names
    assert csv_summary.source_formats == {"report": "csv", "economics": "csv"}
    assert xlsx_summary.source_formats == {"report": "xlsx", "economics": "xlsx"}


@pytest.mark.parametrize("fmt", ["csv", "xlsx"])
def test_single_file_upload_with_default_economics_via_api(fmt: str) -> None:
    root = Path(__file__).resolve().parents[2]
    report_csv_text = (root / "examples" / "amazon_search_term_report.csv").read_text(
        encoding="utf-8"
    )
    if fmt == "csv":
        file_bytes = report_csv_text.encode("utf-8-sig")
        fname = "search_terms.csv"
    else:
        file_bytes = _csv_text_to_xlsx_bytes(report_csv_text, "Search Term Report")
        fname = "search_terms.xlsx"

    pg, ch = _IngestPgRepo(), _IngestChRepo()
    app = create_app(Settings(mode="local"), pg_repo=pg, ch_repo=ch)  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.post(
            "/v1/ingest/upload",
            files={"report_file": (fname, file_bytes, "application/octet-stream")},
            data={
                "default_price": "59.99",
                "default_margin_pct": "42.5",
                "default_inventory_units": "20",
                "default_daily_budget": "150.00",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "sealed"
        assert body["source_formats"] == {"report": fmt, "economics": "defaults"}
        assert body["initial_bid_source"] == "imported_cpc_seed"
        assert body["entity_count"] == 12
        assert any("Quick Economics Defaults" in w for w in body["warnings"])


def test_rejects_legacy_xls_extension() -> None:
    with pytest.raises(AdquantError) as exc:
        parse_amazon_tabular_bundle(
            report_bytes=b"binary-xls-bytes",
            report_filename="legacy_report.xls",
            default_economics=DefaultEconomicsParams(),
        )
    assert exc.value.code == ErrorCode.INVALID_INPUT
    assert ".csv or .xlsx" in exc.value.message


def test_bulksheet_csv_and_xlsx_exact_decimal_cents_and_remote_run_filtering() -> None:
    root = Path(__file__).resolve().parents[2]
    report_csv_text = (root / "examples" / "amazon_search_term_report.csv").read_text(
        encoding="utf-8"
    )
    econ_csv_text = (root / "examples" / "sku_unit_economics.csv").read_text(encoding="utf-8")

    pg, ch = _IngestPgRepo(), _IngestChRepo()
    allowed_run_id = uuid4()
    denied_run_id = uuid4()
    remote_settings = Settings(
        mode="remote",
        remote_auth_token=SecretStr("phase11-secret"),
    )
    app = create_app(
        remote_settings,
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        access_context_override=AccessContext(
            allowed_run_ids=frozenset({allowed_run_id}),
        ),
    )

    headers = {"Authorization": "Bearer phase11-secret"}
    with TestClient(app) as client:
        r_ing = client.post(
            "/v1/ingest/upload",
            headers=headers,
            files={
                "report_file": ("r.csv", report_csv_text.encode("utf-8-sig"), "text/csv"),
                "economics_file": ("e.csv", econ_csv_text.encode("utf-8-sig"), "text/csv"),
            },
        )
        assert r_ing.status_code == 200
        snap_id = UUID(r_ing.json()["snapshot_id"])

        assert client.get("/v1/snapshots").status_code == 401
        assert client.get("/v1/snapshots", headers=headers).status_code == 200

        r_run = client.post(
            "/v1/bidding/run",
            headers=headers,
            json={
                "decision_hour": r_ing.json()["eval_start_ts"],
                "policy_version": "v2",
                "snapshot_id": str(snap_id),
                "random_seed": 42,
            },
        )
        assert r_run.status_code == 200
        run_uuid = UUID(r_run.json()["run_id"])
        run_rec = pg.runs.pop(run_uuid)
        pg.runs[allowed_run_id] = run_rec.model_copy(update={"run_id": allowed_run_id})
        pg.runs[denied_run_id] = run_rec.model_copy(update={"run_id": denied_run_id})
        ch.decisions[allowed_run_id] = [
            r.model_copy(update={"run_id": allowed_run_id}) for r in ch.decisions[run_uuid]
        ]

        visible_runs = client.get("/v1/runs", headers=headers).json()
        assert [r["run_id"] for r in visible_runs] == [str(allowed_run_id)]

        csv_txt = export_bulksheet_csv(ch.decisions[allowed_run_id])
        xlsx_raw = export_bulksheet_xlsx(ch.decisions[allowed_run_id])
        csv_rows = list(csv.reader(io.StringIO(csv_txt)))
        wb = load_workbook(io.BytesIO(xlsx_raw), data_only=True)
        ws = wb.active
        assert ws is not None
        xlsx_rows = list(ws.iter_rows(values_only=True))

        assert tuple(csv_rows[0]) == BULKSHEET_COLUMNS
        assert tuple(xlsx_rows[0]) == BULKSHEET_COLUMNS
        assert len(csv_rows) == len(xlsx_rows) == 13
        for c_row, x_row in zip(csv_rows[1:], xlsx_rows[1:], strict=True):
            assert Decimal(str(c_row[8])) == Decimal(f"{float(str(x_row[8])):.2f}")
