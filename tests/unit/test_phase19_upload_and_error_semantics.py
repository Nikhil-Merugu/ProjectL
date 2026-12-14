from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from tests.unit.test_phase6_replay import (
    InMemoryReplayClickHouseRepo,
    InMemoryReplayPostgresRepo,
    _to_arrays,
)
from tests.unit.test_phase18_storage_safety import _make_sample_csv, _make_sample_econ_csv

from adquant.api.ingest_helpers import parse_multipart_upload
from adquant.api.main import create_app
from adquant.config import Settings
from adquant.db.models import BidDecisionRow, RunRecord, SnapshotRecord
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.tabular_reader import (
    _parse_search_term_report_records,
    parse_currency_cents_value,
)
from adquant.simulator.generator import generate_in_memory_snapshot


def _multipart_payload(parts: list[tuple[str, bytes, str | None]]) -> tuple[str, bytes]:
    boundary = "adquant-boundary-phase19"
    chunks: list[bytes] = []
    for name, content, filename in parts:
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        if filename is not None:
            disp = f'form-data; name="{name}"; filename="{filename}"'
        else:
            disp = f'form-data; name="{name}"'
        chunks.append(f"Content-Disposition: {disp}\r\n\r\n".encode())
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _make_empty_app(
    *,
    settings: Settings | None = None,
    pg_repo: object | None = None,
    ch_repo: object | None = None,
) -> tuple[TestClient, InMemoryReplayPostgresRepo, InMemoryReplayClickHouseRepo]:
    artifacts = generate_in_memory_snapshot("tiny", root_seed=42)
    snap = SnapshotRecord(
        snapshot_id=artifacts.snapshot_id,
        profile="tiny",
        root_seed=42,
        warmup_start_ts=datetime(2026, 5, 2, 0, 0, tzinfo=UTC),
        eval_start_ts=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        eval_end_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        attribution_cutoff_ts=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        entity_count=60,
        telemetry_row_count=len(artifacts.telemetry_rows),
        checksum=artifacts.checksum,
        status="sealed",
    )
    eu, tel, op = _to_arrays(artifacts)
    pg = pg_repo or InMemoryReplayPostgresRepo(snap)
    ch = ch_repo or InMemoryReplayClickHouseRepo(eu, tel, op)
    app = create_app(
        settings or Settings(),
        pg_repo=pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
    )
    return TestClient(app), pg, ch  # type: ignore[return-value]


def test_upload_validation_and_unicode_errors_return_422_invalid_input() -> None:
    client, _pg, _ch = _make_empty_app()

    # Negative random_seed rejected by TabularIngestPayload(ge=0)
    resp_seed = client.post(
        "/v1/ingest/upload",
        json={
            "search_term_csv": _make_sample_csv().decode("utf-8"),
            "sku_economics_csv": _make_sample_econ_csv().decode("utf-8"),
            "random_seed": -5,
        },
    )
    assert resp_seed.status_code == 422
    assert resp_seed.json()["error"]["code"] == "INVALID_INPUT"

    # Invalid DefaultEconomicsParams (default_price <= 0) wrapped as 422 INVALID_INPUT
    resp_econ = client.post(
        "/v1/ingest/upload",
        json={
            "search_term_csv": _make_sample_csv().decode("utf-8"),
            "default_price": "0",
        },
    )
    assert resp_econ.status_code == 422
    assert resp_econ.json()["error"]["code"] == "INVALID_INPUT"

    # Non-UTF-8 multipart text field wrapped as 422 INVALID_INPUT
    ctype_bad_utf8, body_bad_utf8 = _multipart_payload(
        [
            ("report_file", _make_sample_csv(), "report.csv"),
            ("snapshot_name", b"\xff\xfe\xfd", None),
        ]
    )
    resp_utf8 = client.post(
        "/v1/ingest/inspect",
        headers={"content-type": ctype_bad_utf8},
        content=body_bad_utf8,
    )
    assert resp_utf8.status_code == 422
    assert resp_utf8.json()["error"]["code"] == "INVALID_INPUT"

    # Duplicate multipart field rejected cleanly
    ctype_dup, body_dup = _multipart_payload(
        [
            ("report_file", _make_sample_csv(), "report.csv"),
            ("default_price", b"49.99", None),
            ("default_price", b"19.99", None),
        ]
    )
    with pytest.raises(AdquantError) as exc_info:
        parse_multipart_upload(ctype_dup, body_dup)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_upload_exceeding_max_upload_bytes_rejected_early() -> None:
    cfg = Settings(max_upload_bytes=1024)
    client, _pg, _ch = _make_empty_app(settings=cfg)

    oversized = _make_sample_csv() + (b"x" * 2048)
    resp = client.post(
        "/v1/ingest/inspect",
        files={"report_file": ("big.csv", oversized, "text/csv")},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "INVALID_INPUT"
    assert "1024" in resp.json()["error"]["message"]


def test_unhandled_exceptions_distinguish_500_internal_422_validation_503_dependency() -> None:
    client, pg, _ch = _make_empty_app()

    # 1. Unexpected programming bug -> 500 INTERNAL_ERROR, retryable=False
    pg.list_runs = AsyncMock(  # type: ignore[method-assign]
        side_effect=ZeroDivisionError("unexpected internal math bug")
    )
    resp_500 = client.get("/v1/runs")
    assert resp_500.status_code == 500
    body_500 = resp_500.json()
    assert body_500["error"]["code"] == "INTERNAL_ERROR"
    assert body_500["error"]["retryable"] is False
    assert "unexpected internal math bug" not in resp_500.text

    # 2. Internal Pydantic ValidationError -> 422 INVALID_INPUT
    class _DummyModel(BaseModel):
        count: int

    def _raise_validation_error(*_args: object, **_kwargs: object) -> object:
        return _DummyModel(count="not-an-int")  # type: ignore[arg-type]

    pg.list_runs = AsyncMock(side_effect=_raise_validation_error)  # type: ignore[method-assign]
    resp_422 = client.get("/v1/runs")
    assert resp_422.status_code == 422
    assert resp_422.json()["error"]["code"] == "INVALID_INPUT"

    # 3. Genuine dependency / network error -> 503 DEPENDENCY_UNAVAILABLE, retryable=True
    pg.list_runs = AsyncMock(  # type: ignore[method-assign]
        side_effect=ConnectionError("tcp reset")
    )
    resp_503 = client.get("/v1/runs")
    assert resp_503.status_code == 503
    body_503 = resp_503.json()
    assert body_503["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
    assert body_503["error"]["retryable"] is True


def test_currency_parsing_case_insensitive_usd_and_decimal_separators() -> None:
    assert parse_currency_cents_value("usd 12.34", field_name="Spend", row_num=2) == 1234
    assert parse_currency_cents_value("12.34 USD", field_name="Spend", row_num=2) == 1234
    assert parse_currency_cents_value("Usd$12.34", field_name="Spend", row_num=2) == 1234
    assert parse_currency_cents_value("12,50", field_name="Spend", row_num=2) == 1250
    assert parse_currency_cents_value("12,5", field_name="Spend", row_num=2) == 1250
    assert parse_currency_cents_value("1.250,50", field_name="Spend", row_num=2) == 125050
    assert parse_currency_cents_value("$1,250.50", field_name="Spend", row_num=2) == 125050
    assert parse_currency_cents_value("$1,250", field_name="Spend", row_num=2) == 125000

    with pytest.raises(AdquantError) as bad_cur:
        parse_currency_cents_value("EUR 12.50", field_name="Spend", row_num=2)
    assert bad_cur.value.code == ErrorCode.INVALID_INPUT

    with pytest.raises(AdquantError) as bad_fmt:
        parse_currency_cents_value("12,34,56", field_name="Spend", row_num=2)
    assert bad_fmt.value.code == ErrorCode.INVALID_INPUT


def test_column_wide_slash_date_inference_locks_dmy_or_mdy_across_file() -> None:
    # Ambiguous 01/05/2026 alongside 15/05/2026 -> locks entire file to DMY (May 1 & May 15)
    dmy_csv = (
        b"Start Date,End Date,Campaign Name,Ad Group Name,Customer Search Term,"
        b"Impressions,Clicks,Spend,7 Day Total Sales,7 Day Total Orders (#)\n"
        b"01/05/2026,01/05/2026,Camp A,Core,grinder,100,10,5.00,50.00,1\n"
        b"15/05/2026,15/05/2026,Camp A,Core,grinder,100,10,5.00,50.00,1\n"
    )
    rows_dmy, min_dmy, max_dmy, _fmt, _warn = _parse_search_term_report_records(
        report_bytes=dmy_csv, report_filename="dmy.csv"
    )
    assert rows_dmy[0]["start_date"].isoformat() == "2026-05-01"
    assert rows_dmy[1]["start_date"].isoformat() == "2026-05-15"
    assert min_dmy.isoformat() == "2026-05-01"
    assert max_dmy.isoformat() == "2026-05-15"

    # Mixed conflicting DMY (15/05/2026) and MDY (05/15/2026) -> 422 INVALID_INPUT
    mixed_csv = (
        b"Start Date,End Date,Campaign Name,Ad Group Name,Customer Search Term,"
        b"Impressions,Clicks,Spend,7 Day Total Sales,7 Day Total Orders (#)\n"
        b"15/05/2026,15/05/2026,Camp A,Core,grinder,100,10,5.00,50.00,1\n"
        b"05/15/2026,05/15/2026,Camp A,Core,grinder,100,10,5.00,50.00,1\n"
    )
    with pytest.raises(AdquantError) as exc_info:
        _parse_search_term_report_records(report_bytes=mixed_csv, report_filename="mixed.csv")
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_get_run_decisions_supports_decision_hour_filter_past_500_rows() -> None:
    client, pg, ch = _make_empty_app()
    run_id = uuid4()
    snap_id = next(iter(pg.snapshots))
    camp_id = ch.eu.campaign_ids[0]
    sku_id = ch.eu.sku_ids[0]
    base_hour = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

    # Seed run metadata via a fake completed RunRecord
    pg.runs[run_id] = RunRecord(
        run_id=run_id,
        run_type="dry_run_policy",
        status="completed",
        policy_version="v2",
        snapshot_id=snap_id,
        start_ts=base_hour,
        end_ts=base_hour + timedelta(hours=650),
        random_seed=42,
        request_payload_hash="h",
    )

    decisions: list[BidDecisionRow] = []
    for idx in range(600):
        hr = base_hour + timedelta(hours=idx)
        decisions.append(
            BidDecisionRow(
                run_id=run_id,
                snapshot_id=snap_id,
                policy_version="v2",
                decision_hour=hr,
                campaign_id=camp_id,
                sku_id=sku_id,
                search_term="espresso grinder",
                cluster_id="Core",
                is_dry_run=True,
                is_actionable=True,
                trailing_clicks=20,
                trailing_orders=2,
                cluster_cvr=0.10,
                prior_source="cluster",
                prior_alpha0=2.0,
                prior_beta0=18.0,
                posterior_alpha=4.0,
                posterior_beta=36.0,
                selected_cvr=0.10,
                pricing_mode="posterior_mean",
                aov_cents=4000.0,
                aov_source="trailing_observations",
                margin_fraction=0.35,
                target_profit_factor=0.70,
                expected_contribution_per_click_cents=140.0,
                previous_bid_cents=100.0,
                raw_bid_cents=98.0,
                inventory_before_cents=98.0,
                inventory_after_cents=98.0,
                budget_before_cents=98.0,
                budget_after_cents=98.0,
                delta_before_cents=98.0,
                delta_after_cents=98.0,
                bounds_before_cents=98.0,
                bounds_after_cents=98.0,
                pre_round_bid_cents=98.0,
                final_bid_cents=110 + (idx % 20),
                triggered_reasons=["OPTIMAL_REPRICE"],
                primary_reason="OPTIMAL_REPRICE",
            )
        )
    ch.decisions_by_run[run_id] = decisions

    target_hr = base_hour + timedelta(hours=550)
    resp = client.get(
        f"/v1/runs/{run_id}/decisions",
        params={
            "campaign_id": str(camp_id),
            "search_term": "espresso grinder",
            "decision_hour": target_hr.isoformat(),
            "limit": 500,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["total"] == 1
    assert len(payload["items"]) == 1
    assert payload["items"][0]["final_bid_cents"] == 110 + (550 % 20)
    assert UUID(payload["items"][0]["campaign_id"]) == camp_id
