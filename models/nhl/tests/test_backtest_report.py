"""`nhl report` on the synthetic league: what is scored, what is reused, and what is written."""

import sqlite3
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import pytest

from core.config import Config
from core.data import db
from core.data.store import GameRow, GoalieStartRow, upsert
from pipelines import backtest_report, backtest_run
from pipelines.backtest_report import ALWAYS_HOME, GOALS_ONLY, MODEL, NO_STARTERS, RATINGS_ONLY, BacktestReport
from test_nhl_adapter import CONFIG, DATES, SEASONS, late_game, seed_league

GAMES = 2 * DATES  # per season
BACKTESTS = (MODEL, NO_STARTERS, RATINGS_ONLY, GOALS_ONLY)
BLIND = CONFIG.override({"goalie.use_actual_starters": False})


def clean_version(config: Config) -> str:
    return f"abc1234+{config.digest}"


def dirty_version(config: Config) -> str:
    return f"abc1234-dirty+{config.digest}"


def no_git_version(config: Config) -> str:
    return f"nogit+{config.digest}"


def stored(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT count(*) FROM predictions").fetchone()[0]


@pytest.fixture(scope="module")
def first_report() -> Iterator[BacktestReport]:
    """The report of a clean commit with nothing stored yet. Shared by the tests that only read it."""
    connection = db.connect(":memory:")
    db.migrate(connection)
    seed_league(connection)
    yield backtest_report.run(connection, CONFIG, version_of=clean_version)
    connection.close()


def test_report_scores_the_model_and_its_baselines_after_the_burn_in(first_report: BacktestReport) -> None:
    pooled = first_report.comparison.pooled
    assert first_report.backtested == BACKTESTS
    assert first_report.comparison.seasons == (SEASONS[1],)
    assert list(pooled) == [*BACKTESTS, ALWAYS_HOME]
    assert [scores.games for scores in pooled.values()] == [GAMES] * 5
    assert len(set(first_report.versions.values())) == 4
    assert len({pooled[name] for name in BACKTESTS}) == 4  # every variant predicts differently
    assert list(first_report.skipped) == [SEASONS[0]]
    assert list(first_report.bins) == [MODEL, RATINGS_ONLY]
    assert sum(item.count for item in first_report.bins[MODEL]) == GAMES
    assert first_report.ece_target == CONFIG["backtest.ece_target"]


def test_the_models_calibration_is_reported_by_season(first_report: BacktestReport) -> None:
    assert list(first_report.calibration) == [SEASONS[1]]
    intercept, slope = first_report.calibration[SEASONS[1]]
    assert slope > 0 and (intercept, slope) != (0.0, 1.0)


def test_the_models_puck_line_totals_and_overtime_are_scored(first_report: BacktestReport) -> None:
    assert list(first_report.markets) == ["Home -1.5 covers", "Away -1.5 covers", "Over 5.5", "Over 6.5", "Overtime"]
    for scores in first_report.markets.values():
        assert scores.games == GAMES
        assert 0 < scores.mean_predicted < 1 and 0 <= scores.observed_rate <= 1
    # Every third synthetic game is forced level after regulation; the Poisson draws add a few more.
    assert 1 / 3 <= first_report.markets["Overtime"].observed_rate < 0.5


def test_the_report_refuses_lines_that_could_push(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    with pytest.raises(ValueError, match="half goals"):
        backtest_report.run(conn, CONFIG.override({"backtest.total_lines": [6.0]}), version_of=dirty_version)


def test_markdown_and_plot(first_report: BacktestReport) -> None:
    text = backtest_report.report_markdown(first_report)
    for heading in ("Leakage", "Win log loss", "Brier score", "Win accuracy", "ECE", "Totals MAE",
                    "Puck line, totals and overtime", "Seasons not scored"):
        assert f"## {heading}" in text
    for name in (*BACKTESTS, ALWAYS_HOME):
        assert f"| {name} | {GAMES} |" in text
    assert "| 2022-23 |" in text and "- 2021-22: burn-in" in text
    assert all(version in text for version in first_report.versions.values())
    assert f"Mild, in {GAMES} of {GAMES} games" in text
    assert "| Season | Intercept | Slope |" in text
    assert f"against a target of {CONFIG['backtest.ece_target']:.0%}" in text
    root = ET.fromstring(backtest_report.calibration_svg(first_report))
    assert len(root.findall(".//{http://www.w3.org/2000/svg}polyline")) == 2


def test_games_predicted_with_the_actual_starter_are_counted(conn: sqlite3.Connection, first_report: BacktestReport) -> None:
    assert first_report.actual_starter_games == GAMES  # no starter was on record before any game
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 10)
    upsert(conn, [  # both starters announced before that day's snapshot: one game off the list
        GoalieStartRow(game["game_id"], team, 10 * team + 1, "confirmed", f"{game['date']}T12:00:00Z")
        for team in (game["home_id"], game["away_id"])
    ])
    assert backtest_report.run(conn, CONFIG, version_of=dirty_version).actual_starter_games == GAMES - 1


def test_stored_predictions_of_a_clean_commit_are_reused_unless_rerun(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    first = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert first.backtested == BACKTESTS
    assert stored(conn) == 4 * 2 * GAMES  # four backtests of two seasons
    ratings_versions = conn.execute("SELECT DISTINCT model_version FROM ratings_history").fetchall()
    assert [row[0] for row in ratings_versions] == [first.versions[MODEL]]  # the baselines' ratings are not kept

    again = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert again.backtested == ()
    assert stored(conn) == 4 * 2 * GAMES
    assert again.comparison == first.comparison
    assert again.calibration == first.calibration

    rerun = backtest_report.run(conn, CONFIG, rerun=True, version_of=clean_version)
    assert rerun.backtested == BACKTESTS
    assert stored(conn) == 2 * 4 * 2 * GAMES
    assert rerun.comparison == first.comparison  # the newest prediction of each game, once


@pytest.mark.parametrize("version_of", [dirty_version, no_git_version])
def test_a_version_that_does_not_pin_the_code_is_backtested_and_never_stored(
    conn: sqlite3.Connection, first_report: BacktestReport, version_of
) -> None:
    seed_league(conn)
    unpinned = backtest_report.run(conn, CONFIG, version_of=version_of)
    assert unpinned.backtested == BACKTESTS
    assert stored(conn) == 0
    assert conn.execute("SELECT count(*) FROM ratings_history").fetchone()[0] == 0
    assert unpinned.comparison == first_report.comparison  # scored from memory or read back: the same numbers


def test_an_incomplete_stored_run_is_backtested_again(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    burn_in_only = backtest_run.walk(conn, CONFIG, [SEASONS[0]])
    backtest_run.store(conn, burn_in_only, clean_version(CONFIG))
    result = backtest_report.run(conn, CONFIG, version_of=clean_version)
    assert result.backtested == BACKTESTS
    assert result.comparison.pooled[MODEL].games == GAMES


def test_a_model_without_starters_is_its_own_baseline_and_reports_no_leak(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    result = backtest_report.run(conn, BLIND, version_of=clean_version)
    assert result.versions[MODEL] == result.versions[NO_STARTERS]
    assert result.backtested == (MODEL, RATINGS_ONLY, GOALS_ONLY)  # the same settings are backtested once
    assert result.comparison.pooled[MODEL] == result.comparison.pooled[NO_STARTERS]
    assert stored(conn) == 3 * 2 * GAMES
    assert result.actual_starter_games == 0
    assert "None: no prediction used anything from its own day or later." in backtest_report.report_markdown(result)


def test_a_season_in_progress_is_not_scored(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    upsert(conn, [
        GameRow(2023020001, 20232024, 2, "2023-10-10", "2023-10-10T23:00:00Z", 1, 2, 3, 2, "REG"),
        GameRow(2023020002, 20232024, 2, "2023-10-12", "2023-10-12T23:00:00Z", 3, 4, None, None, None),
    ])
    result = backtest_report.run(conn, CONFIG, version_of=dirty_version)
    assert result.comparison.seasons == (SEASONS[1],)
    assert result.skipped[20232024] == "in progress (1 of 2 scheduled games played)"


def test_nothing_to_score_is_an_error(conn: sqlite3.Connection) -> None:
    with pytest.raises(backtest_report.NothingToScore, match="no complete season"):
        backtest_report.run(conn, CONFIG, version_of=clean_version)
