import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from pipelines.cli import DEFAULT_CONFIG, app

runner = CliRunner()


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """The real config, pointed at a scratch database."""
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["paths"]["db"] = str(tmp_path / "nhl.sqlite")
    path = tmp_path / "nhl.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "migrate" in result.output
    assert "model-version" in result.output


def test_migrate_creates_the_database_then_is_a_no_op(config_file: Path, tmp_path: Path) -> None:
    first = runner.invoke(app, ["--config", str(config_file), "migrate"])
    assert first.exit_code == 0, first.output
    assert "applied 0001_initial_schema.sql" in first.output
    assert (tmp_path / "nhl.sqlite").exists()

    second = runner.invoke(app, ["--config", str(config_file), "migrate"])
    assert second.exit_code == 0, second.output
    assert "applied" not in second.output


def test_report_without_data_fails_cleanly(config_file: Path) -> None:
    result = runner.invoke(app, ["--config", str(config_file), "report"])
    assert result.exit_code == 1
    assert "no complete season" in result.output


def test_model_version_is_git_hash_plus_config_digest(config_file: Path) -> None:
    result = runner.invoke(app, ["--config", str(config_file), "model-version"])
    assert result.exit_code == 0, result.output
    assert re.fullmatch(r"(nogit|[0-9a-f]{7,}(-dirty)?)\+[0-9a-f]{8}\n", result.output)
