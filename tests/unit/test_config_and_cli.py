import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from adquant.cli import app
from adquant.config import Settings

runner = CliRunner()


def test_settings_reject_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        Settings(unknown_option="bad")  # type: ignore[call-arg]


def test_settings_require_auth_token_in_remote_mode() -> None:
    with pytest.raises(ValidationError, match="remote_auth_token"):
        Settings(mode="remote", remote_auth_token=None)


def test_settings_reject_inverted_pool_bounds() -> None:
    with pytest.raises(ValidationError, match="pg_pool_min_size"):
        Settings(pg_pool_min_size=10, pg_pool_max_size=2)


def test_cli_help_exits_zero() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "seed" in result.stdout
    assert "dry-run" in result.stdout
