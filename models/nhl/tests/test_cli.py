import re
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import core.config as core_config
from core.data import db
from pipelines.cli import DEFAULT_CONFIG, app
from test_nhl_adapter import seed_league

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


def test_backtest_and_report_on_a_seeded_league(config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    values["paths"]["outputs"] = str(tmp_path / "outputs")
    config_file.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert runner.invoke(app, ["--config", str(config_file), "migrate"]).exit_code == 0
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        seed_league(conn)
    monkeypatch.setattr(core_config, "git_short_hash", lambda: "abc1234-dirty")  # whatever this checkout's state is

    backtest = runner.invoke(app, ["--config", str(config_file), "backtest"])
    assert backtest.exit_code == 0, backtest.output
    assert "nothing stored" in backtest.output
    assert "2022-23  games    72" in backtest.output
    assert "mild leakage: 144 games" in backtest.output

    report = runner.invoke(app, ["--config", str(config_file), "report"])
    assert report.exit_code == 0, report.output
    assert "Model: model_version abc1234-dirty+" in report.output and "backtested now" in report.output
    assert "log loss vs ratings only" in report.output
    assert "mild leakage: 72 scored games" in report.output
    written = (tmp_path / "outputs" / "backtest_report.md").read_text(encoding="utf-8")
    assert written.startswith("# Walk-forward backtest")
    assert (tmp_path / "outputs" / "backtest_calibration.svg").exists()
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn:
        assert conn.execute("SELECT count(*) FROM predictions").fetchone()[0] == 0  # a dirty tree stores nothing


def test_model_version_is_git_hash_plus_config_digest(config_file: Path) -> None:
    result = runner.invoke(app, ["--config", str(config_file), "model-version"])
    assert result.exit_code == 0, result.output
    assert re.fullmatch(r"(nogit|[0-9a-f]{7,}(-dirty)?)\+[0-9a-f]{8}\n", result.output)
