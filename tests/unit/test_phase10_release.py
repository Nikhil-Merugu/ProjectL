from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_walkthrough_module() -> object:
    spec = importlib.util.spec_from_file_location(
        "demo_walkthrough", ROOT / "scripts" / "demo_walkthrough.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["demo_walkthrough"] = mod
    spec.loader.exec_module(mod)
    return mod


async def test_phase10_ten_step_demonstration_walkthrough() -> None:
    mod = _load_walkthrough_module()
    summary = await mod.run_in_memory_walkthrough(profile="tiny", hours=12, verbose=False)  # type: ignore[attr-defined]
    assert summary.steps_completed == 10
    assert summary.health_live == {"status": "alive"}
    assert summary.health_ready["status"] == "ready"
    assert summary.canonical_equal is True
    assert summary.first_digest == summary.repeat_digest
    assert summary.ambiguous_error_code == "AMBIGUOUS_ATTRIBUTION"
    assert summary.projection_status == "unavailable"
    assert summary.benchmarks_present is True


def test_phase10_release_artifacts_and_honest_disclosures() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    benchmarks = (ROOT / "BENCHMARKS.md").read_text(encoding="utf-8")
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    status_md = (ROOT / "docs" / "implementation-status.md").read_text(encoding="utf-8")

    # Three-command quickstart & honest boundary disclosures in README.md
    for expected in (
        "docker compose up -d",
        "uv run adquant seed",
        "uv run adquant dry-run --baseline v1 --candidate v2",
        "projection_status",
        "unavailable",
        "tacos_status",
        "research and recommendation engine",
        "get_campaign_profitability",
        "explain_bid_change",
        "detect_spend_anomalies",
        "compare_policy_dry_run",
    ):
        assert expected in readme

    # Benchmark tiers & honest reporting present in BENCHMARKS.md
    for tier in (
        "one_hour_full_50k",
        "replay_30d_demo_1_44m",
        "replay_30d_full_36m",
        "replay_90d_full_108m",
    ):
        assert tier in benchmarks

    # CI workflow runs locked sync, ruff, mypy --strict, and pytest
    for cmd in ("uv sync --locked", "uv run ruff check .", "uv run mypy --strict src/", "pytest"):
        assert cmd in ci_yml

    # Implementation status tracks all 10 phases
    assert "Phase 10" in status_md
