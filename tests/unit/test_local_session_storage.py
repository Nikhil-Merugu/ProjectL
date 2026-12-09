from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

from adquant.api.main import create_app
from adquant.cli import app as cli_app
from adquant.config import Settings, get_settings
from adquant.db.local_session import clear_local_session_cache

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_local_session_auto_fallback_and_full_app_workflow(tmp_path: Path) -> None:
    clear_local_session_cache()
    sess_file = tmp_path / "session_state.json"
    cfg = Settings(
        mode="local",
        storage_backend="auto",
        session_file=str(sess_file),
        pg_dsn=SecretStr("postgresql://adquant:adquant@127.0.0.1:59991/adquant"),
        ch_port=59992,
    )

    with TestClient(create_app(cfg)) as client:
        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["storage_backend"] == "local_session"
        assert r_ready.json()["postgres"] == "session"
        assert r_ready.json()["clickhouse"] == "session"

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Storage: Local Session" in r_ui.text

        # Seed / confirm bundled examples and run v1 vs v2 replay with zero DBs
        r_run = client.post(
            "/v1/ingest/confirm-and-run",
            json={"use_bundled_examples": True, "snapshot_name": "zero-docker-test"},
        )
        assert r_run.status_code == 200
        payload = r_run.json()
        snap_id = payload["snapshot"]["snapshot_id"]
        cand_run_id = payload["dry_run"]["candidate_run_id"]
        camp_ids = list(payload["snapshot"]["campaign_names"].keys())
        assert payload["snapshot"]["status"] == "sealed"
        assert payload["dry_run"]["changed_decision_count"] > 0

        # Query snapshots, runs, decisions, profitability, ask agent, and export bulksheet
        assert len(client.get("/v1/snapshots").json()) == 1
        assert len(client.get("/v1/runs").json()) >= 2

        r_decs = client.get(f"/v1/runs/{cand_run_id}/decisions")
        assert r_decs.status_code == 200
        assert r_decs.json()["total"] > 0

        r_prof = client.get(
            "/v1/metrics/profitability",
            params={
                "campaign_id": camp_ids[0],
                "snapshot_id": snap_id,
                "start_date": payload["snapshot"]["eval_start_ts"][:10],
                "end_date": payload["snapshot"]["eval_start_ts"][:10],
            },
        )
        assert r_prof.status_code == 200
        assert r_prof.json()["tacos_status"] == "unavailable"

        r_ask = client.post(
            "/v1/agent/ask",
            json={
                "question": "Compare policy v1 and v2 dry-run impact",
                "baseline_run_id": payload["dry_run"]["baseline_run_id"],
                "candidate_run_id": cand_run_id,
                "snapshot_id": snap_id,
                "llm_provider": "deterministic",
            },
        )
        assert r_ask.status_code == 200
        assert "compare_policy_dry_run" in [t["tool_name"] for t in r_ask.json()["tool_traces"]]

        r_xlsx = client.get(payload["bulksheet_xlsx_url"])
        assert r_xlsx.status_code == 200
        assert len(r_xlsx.content) > 100

    assert sess_file.is_file()

    # Simulate process restart: clear cache and open fresh create_app reading same session file
    clear_local_session_cache()
    with TestClient(create_app(cfg)) as client2:
        snaps = client2.get("/v1/snapshots").json()
        assert len(snaps) == 1
        assert snaps[0]["snapshot_id"] == snap_id
        r_decs2 = client2.get(f"/v1/runs/{cand_run_id}/decisions")
        assert r_decs2.status_code == 200
        assert r_decs2.json()["total"] > 0


def test_cli_works_end_to_end_in_local_session_without_docker(tmp_path: Path) -> None:
    clear_local_session_cache()
    get_settings.cache_clear()
    sess_file = tmp_path / "cli_session.json"
    env = {
        "ADQUANT_STORAGE_BACKEND": "session",
        "ADQUANT_SESSION_FILE": str(sess_file),
        "NO_COLOR": "1",
        "TERM": "dumb",
    }

    try:
        help_res = runner.invoke(cli_app, ["serve", "--help"], env=env)
        assert help_res.exit_code == 0
        plain_help = _ANSI_RE.sub("", help_res.stdout)
        assert "--port" in plain_help

        seed_res = runner.invoke(cli_app, ["seed", "--profile", "tiny", "--seed", "42"], env=env)
        assert seed_res.exit_code == 0
        assert "[seed] status=sealed" in seed_res.stdout

        dry_res = runner.invoke(
            cli_app, ["dry-run", "--baseline", "v1", "--candidate", "v2"], env=env
        )
        assert dry_res.exit_code == 0
        assert "projection_status=unavailable" in dry_res.stdout
        assert "canonical_digest=" in dry_res.stdout

        # Verify session JSON saved cleanly and contains tiny snapshot + replay run records
        saved = json.loads(sess_file.read_text(encoding="utf-8"))
        assert len(saved["snapshots"]) == 1
        assert len(saved["runs"]) >= 3
    finally:
        get_settings.cache_clear()
        clear_local_session_cache()
