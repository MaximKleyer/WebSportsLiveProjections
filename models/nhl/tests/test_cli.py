import re
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import core.config as core_config
import test_espn_odds
import test_odds_api
from core.betting import espn_odds, odds_api
from core.betting import lines as market_lines
from core.data import db
from pipelines import daily_run
from pipelines.cli import DEFAULT_CONFIG, app
from test_nhl_adapter import SEASONS, late_game, seed_league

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
    assert re.search(r"^2022-23\s+72\s", backtest.output, re.MULTILINE)  # the season's row: 72 games
    assert "Mild leakage: 144 games" in backtest.output

    report = runner.invoke(app, ["--config", str(config_file), "report"])
    assert report.exit_code == 0, report.output
    assert re.search(r"^Model\s+abc1234-dirty\+[0-9a-f]{8}\s+backtested now", report.output, re.MULTILINE)
    assert "log loss vs ratings only" in report.output
    assert "Mild leakage: 72 scored games" in report.output
    written = (tmp_path / "outputs" / "backtest_report.md").read_text(encoding="utf-8")
    assert written.startswith("# Walk-forward backtest")
    assert (tmp_path / "outputs" / "backtest_calibration.svg").exists()
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn:
        assert conn.execute("SELECT count(*) FROM predictions").fetchone()[0] == 0  # a dirty tree stores nothing


def test_lines_bets_and_settle_on_a_seeded_league(config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runner.invoke(app, ["--config", str(config_file), "migrate"]).exit_code == 0
    monkeypatch.setattr(core_config, "git_short_hash", lambda: "abc1234")  # a clean commit, so predictions are stored
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        seed_league(conn)
    assert runner.invoke(app, ["--config", str(config_file), "backtest"]).exit_code == 0
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn:
        game = late_game(conn, SEASONS[1], 25)
    day, game_id = game["date"], game["game_id"]
    rows = [
        f"{game_id},book,ml,home,,+400,{day}T12:00:00Z,0",  # a price no model would pass up on either side
        f"{game_id},book,ml,away,,+400,{day}T12:00:00Z,0",
        f"{game_id},book,ml,home,,-110,{day}T22:50:00Z,0",
        f"{game_id},book,ml,away,,-110,{day}T22:50:00Z,0",
    ]
    csv_path = tmp_path / "lines.csv"
    csv_path.write_text("\n".join([",".join(market_lines.CSV_COLUMNS), *rows]) + "\n", encoding="utf-8")

    imported = runner.invoke(app, ["--config", str(config_file), "lines", "import", str(csv_path)])
    assert imported.exit_code == 0, imported.output
    assert "4 quotes imported; 2 closing quotes marked" in imported.output

    flagged = runner.invoke(app, ["--config", str(config_file), "bets", "--date", day])
    assert flagged.exit_code == 0, flagged.output
    assert "1 bet flagged on 2 games" in flagged.output
    assert re.search(rf"^{game_id}\s+\S+ @ \S+\s+ml (home|away)\s+\+400\s", flagged.output, re.MULTILINE)

    settled = runner.invoke(app, ["--config", str(config_file), "settle"])
    assert settled.exit_code == 0, settled.output
    assert "1 bet updated" in settled.output and re.search(r"^Settled\s+1 bet\s*$", settled.output, re.MULTILINE)
    assert re.search(r"^Mean CLV\s+\+", settled.output, re.MULTILINE)


def test_importing_lines_for_unknown_games_or_bad_rows_fails(config_file: Path, tmp_path: Path) -> None:
    assert runner.invoke(app, ["--config", str(config_file), "migrate"]).exit_code == 0
    header = ",".join(market_lines.CSV_COLUMNS)
    bad = tmp_path / "bad.csv"
    bad.write_text(f"{header}\n1,book,ml,home,,-90,2024-10-08T12:00:00Z,0\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(config_file), "lines", "import", str(bad)])
    assert result.exit_code == 1 and "line 2: not an American price" in result.output
    unknown = tmp_path / "unknown.csv"
    unknown.write_text(f"{header}\n99,book,ml,home,,-110,2024-10-08T12:00:00Z,0\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(config_file), "lines", "import", str(unknown)])
    assert result.exit_code == 1 and "unknown games [99]" in result.output


def use_odds_source(config_file: Path, source: str) -> None:
    values = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    values["odds_source"] = source
    config_file.write_text(yaml.safe_dump(values), encoding="utf-8")


def test_fetching_from_the_odds_api_needs_a_key(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_odds_source(config_file, "the_odds_api")
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    for command in ("fetch", "usage"):
        result = runner.invoke(app, ["--config", str(config_file), "lines", command])
        assert result.exit_code == 1 and "ODDS_API_KEY" in result.output


def test_fetching_from_espn_needs_no_key(config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    assert runner.invoke(app, ["--config", str(config_file), "migrate"]).exit_code == 0
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        test_odds_api.seed(conn)
    asked = []

    def fetch(client, settings, days, fetched_at):
        asked.append((settings.base_url, list(days)))
        return espn_odds.scoreboard_events(test_espn_odds.board(test_espn_odds.GAME), fetched_at)

    monkeypatch.setattr(espn_odds, "fetch", fetch)
    monkeypatch.setattr(daily_run, "next_game_day", lambda conn, now: "2026-10-10")  # YYYY-MM-DD, as it returns
    result = runner.invoke(app, ["--config", str(config_file), "lines", "fetch"])
    assert result.exit_code == 0, result.output
    assert asked == [("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl", [date(2026, 10, 10)])]
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn:
        assert conn.execute("SELECT count(*) FROM market_lines WHERE book = 'draftkings'").fetchone()[0] == 6


def test_an_unknown_odds_source_fails_cleanly(config_file: Path) -> None:
    use_odds_source(config_file, "fanduel")
    result = runner.invoke(app, ["--config", str(config_file), "lines", "fetch"])
    assert result.exit_code == 1 and "odds_source must be one of espn, the_odds_api" in result.output


def test_the_odds_api_usage_check(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    monkeypatch.setattr(odds_api, "check_usage", lambda client, settings, key: odds_api.Usage(48, 452, 0))
    result = runner.invoke(app, ["--config", str(config_file), "lines", "usage"])
    assert result.exit_code == 0, result.output
    assert "48 of 500 credits used (10%), 452 left" in result.output and "about 150 more odds calls" in result.output
    assert "this run" not in result.output  # the check itself costs nothing


def test_model_version_is_git_hash_plus_config_digest(config_file: Path) -> None:
    result = runner.invoke(app, ["--config", str(config_file), "model-version"])
    assert result.exit_code == 0, result.output
    assert re.fullmatch(r"(nogit|[0-9a-f]{7,}(-dirty)?)\+[0-9a-f]{8}\n", result.output)
