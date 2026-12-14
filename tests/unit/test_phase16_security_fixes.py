from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from pydantic import SecretStr

from adquant.api.main import create_app
from adquant.config import Settings
from adquant.db.models import BidDecisionRow, ensure_utc
from adquant.errors import AdquantError, ErrorCode
from adquant.ingest.bulksheet_exporter import (
    _safe_spreadsheet_cell,
    export_bulksheet_csv,
    export_bulksheet_xlsx,
)
from adquant.metrics.attribution import explain_bid
from adquant.metrics.validators import AccessContext


class _OracleTestChRepo:
    def __init__(self, decisions: list[BidDecisionRow]) -> None:
        self._decisions = decisions

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def query_bid_decisions_for_attribution(
        self,
        *,
        sku_id: str,
        search_term: str,
        decision_hour: datetime,
        campaign_id: UUID | None = None,
        run_id: UUID | None = None,
    ) -> list[BidDecisionRow]:
        h_utc = ensure_utc(decision_hour)
        return [
            r
            for r in self._decisions
            if r.sku_id == sku_id
            and r.search_term == search_term
            and ensure_utc(r.decision_hour) == h_utc
            and (campaign_id is None or r.campaign_id == campaign_id)
            and (run_id is None or r.run_id == run_id)
        ]


def _make_decision_row(
    *,
    run_id: UUID | None = None,
    campaign_id: UUID | None = None,
    sku_id: str = "SKU-TEST-1",
    search_term: str = "espresso grinder",
    cluster_id: str = "core",
    decision_hour: datetime | None = None,
) -> BidDecisionRow:
    return BidDecisionRow(
        run_id=run_id or uuid4(),
        snapshot_id=uuid4(),
        policy_version="v2",
        decision_hour=decision_hour or datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
        campaign_id=campaign_id or uuid4(),
        sku_id=sku_id,
        search_term=search_term,
        cluster_id=cluster_id,
        is_dry_run=True,
        is_actionable=True,
        failure_code="",
        trailing_clicks=20,
        trailing_orders=2,
        cluster_cvr=0.08,
        prior_source="cluster",
        prior_alpha0=1.6,
        prior_beta0=18.4,
        posterior_alpha=3.6,
        posterior_beta=36.4,
        selected_cvr=0.09,
        pricing_mode="posterior_mean",
        aov_cents=4000.0,
        aov_source="trailing_observations",
        margin_fraction=0.40,
        target_profit_factor=0.70,
        expected_contribution_per_click_cents=144.0,
        previous_bid_cents=95.0,
        raw_bid_cents=100.8,
        inventory_before_cents=100.8,
        inventory_after_cents=100.8,
        budget_before_cents=100.8,
        budget_after_cents=100.8,
        delta_before_cents=100.8,
        delta_after_cents=100.8,
        bounds_before_cents=100.8,
        bounds_after_cents=100.8,
        pre_round_bid_cents=100.8,
        final_bid_cents=101,
        triggered_reasons=["OPTIMAL_REPRICE"],
        primary_reason="OPTIMAL_REPRICE",
        bypassed_constraints=[],
    )


def test_safe_spreadsheet_cell_neutralizes_all_formula_prefixes() -> None:
    for prefix in ("=", "+", "-", "@", "\t", "\r"):
        raw = f"{prefix}CMD|' /C calc'!A0"
        assert _safe_spreadsheet_cell(raw) == f"'{raw}"

    assert _safe_spreadsheet_cell("normal search term") == "normal search term"
    assert _safe_spreadsheet_cell("") == ""


def test_bulksheet_csv_and_xlsx_neutralize_formula_injection() -> None:
    cid = uuid4()
    row = _make_decision_row(
        campaign_id=cid,
        cluster_id="+SUM(1,1)",
        search_term="=CMD|' /C calc'!A0",
    )
    campaign_names = {str(cid): "@HYPERLINK(\"http://evil.example\")"}

    csv_text = export_bulksheet_csv([row], campaign_names=campaign_names)
    csv_rows = list(csv.reader(io.StringIO(csv_text)))
    assert len(csv_rows) == 2
    assert csv_rows[1][4] == "'@HYPERLINK(\"http://evil.example\")"
    assert csv_rows[1][5] == "'+SUM(1,1)"
    assert csv_rows[1][6].startswith("'=CMD|")
    assert csv_rows[1][6] == "'=CMD|' /C calc'!A0"

    xlsx_bytes = export_bulksheet_xlsx([row], campaign_names=campaign_names)
    wb_raw = load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    ws_raw = wb_raw.active
    assert ws_raw is not None
    assert ws_raw.cell(row=2, column=5).value == "'@HYPERLINK(\"http://evil.example\")"
    assert ws_raw.cell(row=2, column=6).value == "'+SUM(1,1)"
    assert ws_raw.cell(row=2, column=7).value == "'=CMD|' /C calc'!A0"
    assert ws_raw.cell(row=2, column=7).data_type == "s"

    wb_vals = load_workbook(io.BytesIO(xlsx_bytes), data_only=True)
    ws_vals = wb_vals.active
    assert ws_vals is not None
    xlsx_rows = list(ws_vals.iter_rows(values_only=True))
    assert str(xlsx_rows[1][6]).startswith("'=CMD|")


@pytest.mark.asyncio
async def test_explain_bid_removes_existence_oracle_for_scoped_callers() -> None:
    allowed_camp = uuid4()
    secret_camp = uuid4()
    allowed_run = uuid4()
    secret_run = uuid4()
    hr = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    hidden_row = _make_decision_row(
        run_id=secret_run,
        campaign_id=secret_camp,
        sku_id="SKU-SHARED",
        search_term="secret query",
        decision_hour=hr,
    )
    ch = _OracleTestChRepo([hidden_row])
    scoped_ctx = AccessContext(
        allowed_campaign_ids=frozenset({allowed_camp}),
        allowed_run_ids=frozenset({allowed_run}),
    )

    with pytest.raises(AdquantError) as exc_unauth_row:
        await explain_bid(
            sku_id="SKU-SHARED",
            search_term="secret query",
            decision_hour=hr,
            access_context=scoped_ctx,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )

    with pytest.raises(AdquantError) as exc_missing_row:
        await explain_bid(
            sku_id="SKU-SHARED",
            search_term="nonexistent query",
            decision_hour=hr,
            access_context=scoped_ctx,
            settings=Settings(),
            ch_repo=ch,  # type: ignore[arg-type]
        )

    assert exc_unauth_row.value.code == ErrorCode.NOT_FOUND
    assert exc_missing_row.value.code == ErrorCode.NOT_FOUND
    assert exc_unauth_row.value.message == exc_missing_row.value.message

    # Verify identical 404 payload over HTTP as well
    dummy_pg = MagicMock(open=AsyncMock(), close=AsyncMock())
    app = create_app(
        Settings(mode="remote", remote_auth_token=SecretStr("oracle-secret")),
        pg_repo=dummy_pg,  # type: ignore[arg-type]
        ch_repo=ch,  # type: ignore[arg-type]
        access_context_override=scoped_ctx,
    )
    headers = {"Authorization": "Bearer oracle-secret"}
    with TestClient(app) as client:
        r_hidden = client.get(
            "/v1/attribution/explain",
            headers=headers,
            params={
                "sku_id": "SKU-SHARED",
                "search_term": "secret query",
                "decision_hour": hr.isoformat(),
            },
        )
        r_missing = client.get(
            "/v1/attribution/explain",
            headers=headers,
            params={
                "sku_id": "SKU-SHARED",
                "search_term": "nonexistent query",
                "decision_hour": hr.isoformat(),
            },
        )
        assert r_hidden.status_code == 404
        assert r_missing.status_code == 404
        err_hidden = dict(r_hidden.json()["error"])
        err_missing = dict(r_missing.json()["error"])
        err_hidden.pop("request_id", None)
        err_missing.pop("request_id", None)
        err_hidden["details"].pop("search_term", None)
        err_missing["details"].pop("search_term", None)
        assert err_hidden == err_missing


def test_app_js_uses_api_fetch_and_safe_markdown_loop() -> None:
    static_dir = Path(__file__).resolve().parents[2] / "src" / "adquant" / "api" / "static"
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")

    # Only apiFetch itself should invoke raw fetch(
    assert "async function apiFetch(" in app_js
    raw_fetch_calls = re.findall(r"(?<![A-Za-z0-9_])fetch\(", app_js)
    assert len(raw_fetch_calls) == 1
    assert "Authorization" in app_js
    assert "Bearer ${token}" in app_js
    assert "remoteAuthToken" in index_html

    # Guard against returning to the unsafe bare-pipe / heading prefix stop conditions
    assert "!lines[i].trim().startsWith('|')" not in app_js
    assert "!isTableStart(i)" in app_js


def test_js_render_markdown_safe_and_api_fetch_in_node() -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed in this environment")

    mjs_path = Path(__file__).resolve().with_name("test_ui_markdown_and_auth.mjs")
    proc = subprocess.run(
        [node_bin, str(mjs_path)],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert proc.returncode == 0, f"Node regression failed:\n{proc.stdout}\n{proc.stderr}"
