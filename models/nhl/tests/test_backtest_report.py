"""`nhl report` on the synthetic league: what is scored, what is reused, and what is written."""

import sqlite3
import xml.etree.ElementTree as ET

import pytest

from core.config import Config
from core.data.store import GameRow, upsert
from pipelines import backtest_report, backtest_run
from pipelines.backtest_report import ALWAYS_HOME, GOALS_ONLY, MODEL
from test_nhl_adapter import CONFIG, DATES, SEASONS, seed_league

GAMES = 2 * DATES  # per season


def clean_version(config: Config) -> str:
    return f"abc1234+{config.digest}"


def dirty_version(config: Config) -> str:
    return f"abc1234-dirty+{config.digest}"


def no_git_version(config: Config) -> str:
    return f"nogit+{config.digest}"


def stored(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT count(*) FROM predictions").fetchone()[0]


def test_report_scores_the_model_and_both_baselines_after_the_burn_in(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    result = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert result.comparison.seasons == (SEASONS[1],)
    assert list(result.comparison.pooled) == [MODEL, GOALS_ONLY, ALWAYS_HOME]
    assert [scores.games for scores in result.comparison.pooled.values()] == [GAMES] * 3
    assert result.versions[MODEL] != result.versions[GOALS_ONLY]
    assert result.comparison.pooled[MODEL] != result.comparison.pooled[GOALS_ONLY]  # xG changes the ratings
    assert list(result.skipped) == [SEASONS[0]]
    assert sum(item.count for item in result.bins[MODEL]) == GAMES


def test_stored_predictions_of_a_clean_commit_are_reused_unless_rerun(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    first = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert first.backtested == (MODEL, GOALS_ONLY)
    assert stored(conn) == 4 * GAMES  # two forecasts of two seasons

    again = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert again.backtested == ()
    assert stored(conn) == 4 * GAMES
    assert again.comparison == first.comparison

    rerun = backtest_report.run(conn, CONFIG, rerun=True, version_of=clean_version)
    assert rerun.backtested == (MODEL, GOALS_ONLY)
    assert stored(conn) == 8 * GAMES
    assert rerun.comparison.pooled[MODEL].games == GAMES  # the newest prediction of each game, once


@pytest.mark.parametrize("version_of", [dirty_version, no_git_version])
def test_a_version_that_does_not_pin_the_code_is_always_backtested(conn: sqlite3.Connection, version_of) -> None:
    seed_league(conn)
    assert backtest_report.run(conn, CONFIG, version_of=version_of).backtested == (MODEL, GOALS_ONLY)
    assert backtest_report.run(conn, CONFIG, version_of=version_of).backtested == (MODEL, GOALS_ONLY)
    assert stored(conn) == 8 * GAMES


def test_an_incomplete_stored_run_is_backtested_again(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    backtest_run.run(conn, CONFIG, [SEASONS[0]], clean_version(CONFIG))  # the burn-in season only
    result = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert result.backtested == (MODEL, GOALS_ONLY)
    assert result.comparison.pooled[MODEL].games == GAMES


def test_a_season_in_progress_is_not_scored(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    upsert(conn, [
        GameRow(2023020001, 20232024, 2, "2023-10-10", "2023-10-10T23:00:00Z", 1, 2, 3, 2, "REG"),
        GameRow(2023020002, 20232024, 2, "2023-10-12", "2023-10-12T23:00:00Z", 3, 4, None, None, None),
    ])
    result = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert result.comparison.seasons == (SEASONS[1],)
    assert result.skipped[20232024] == "in progress (1 of 2 scheduled games played)"


def test_nothing_to_score_is_an_error(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="no complete season"):
        backtest_report.run(conn, CONFIG, version_of=clean_version)


def test_markdown_and_plot(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    result = backtest_report.run(conn, CONFIG, version_of=clean_version)
    text = backtest_report.report_markdown(result)
    for heading in ("Win log loss", "Brier score", "Win accuracy", "ECE", "Totals MAE"):
        assert f"## {heading}" in text
    for name in (MODEL, GOALS_ONLY, ALWAYS_HOME):
        assert f"| {name} | {GAMES} |" in text
    assert "| 2022-23 |" in text and "- 2021-22: burn-in" in text
    assert result.versions[MODEL] in text and result.versions[GOALS_ONLY] in text
    root = ET.fromstring(backtest_report.calibration_svg(result))
    assert len(root.findall(".//{http://www.w3.org/2000/svg}polyline")) == 2
