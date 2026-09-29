"""NhlAdapter and the backtest pipeline on a small synthetic league.

Includes the CLAUDE.md rule 1 test: a prediction must not change when every row timestamped at
or after its game day (results, team stats, shots) is replaced with garbage.
"""

import sqlite3
from datetime import date, timedelta

import numpy as np
import pytest

from core.config import PROJECT_ROOT, load_config
from core.data import db
from core.data.store import GameRow, ShotRow, TeamGameStatsRow, TeamRow, upsert
from pipelines import backtest_run
from sports.nhl.adapter import NhlAdapter

CONFIG = load_config(PROJECT_ROOT / "config" / "nhl.yaml")
TEAMS = (1, 2, 3, 4)
SEASONS = (20212022, 20222023)
PAIRINGS = (((1, 2), (3, 4)), ((1, 3), (2, 4)), ((1, 4), (2, 3)))
DATES = 36  # per season, two games a day: 17:00Z and 23:00Z


def seed_league(conn: sqlite3.Connection) -> None:
    """Two seasons of Poisson scores; every third game is tied and goes to OT or a shootout."""
    rng = np.random.default_rng(3)
    upsert(conn, [TeamRow(team, f"T{team}", f"Team {team}", "Div", "Conf") for team in TEAMS])
    for season in SEASONS:
        year = season // 10000
        games, stats, shots = [], [], []
        for day_index in range(DATES):
            day = (date(year, 10, 10) + timedelta(days=2 * day_index)).isoformat()
            for slot, (a, b) in enumerate(PAIRINGS[day_index % 3]):
                home, away = (a, b) if day_index % 2 == 0 else (b, a)
                number = 2 * day_index + slot + 1
                game_id = year * 1_000_000 + 20_000 + number
                regulation = [int(rng.poisson(3.0)), int(rng.poisson(2.7))]
                if number % 3 == 0:
                    regulation[1] = regulation[0]
                final, end, overtime_goal = list(regulation), "REG", None
                if regulation[0] == regulation[1]:
                    end = "OT" if number % 2 else "SO"
                    winner = 0 if rng.uniform() < 0.55 else 1
                    final[winner] += 1
                    overtime_goal = winner if end == "OT" else None
                games.append(GameRow(game_id, season, 2, day, f"{day}T{17 + 6 * slot}:00:00Z", home, away, *final, end))
                for side, team in enumerate((home, away)):
                    scored = regulation[side] + (overtime_goal == side)
                    stats.append(TeamGameStatsRow(game_id, team, scored, 30, None, None, None, None))
                    shots += [_goal(game_id, 100 * side + k, team, 1 + k % 3) for k in range(regulation[side])]
                    if overtime_goal == side:
                        shots.append(_goal(game_id, 200, team, 4))
        upsert(conn, games)
        upsert(conn, stats)
        upsert(conn, shots)
    conn.execute(  # 5v5 xG from the second season on, like the real data
        "UPDATE team_game_stats SET xg_5v5 = 0.7 * goals + 0.3"
        " WHERE game_id IN (SELECT game_id FROM games WHERE season = ?)",
        (SEASONS[1],),
    )


def _goal(game_id: int, event_id: int, team: int, period: int) -> ShotRow:
    return ShotRow(game_id, event_id, team, None, 999, period, 600, "goal", 80.0, 0.0, "wrist", 5, 5, 0,
                   None, None, None, None)


def late_game(conn: sqlite3.Connection, season: int, day_index: int) -> sqlite3.Row:
    """The 23:00Z game on a season's `day_index`-th game day."""
    return conn.execute(
        "SELECT * FROM games WHERE season = ? AND start_ts LIKE '%T23:00:00Z' ORDER BY start_ts LIMIT 1 OFFSET ?",
        (season, day_index),
    ).fetchone()


def poison(conn: sqlite3.Connection, where: str, day: str, season: int) -> None:
    """Replace results, team stats and shots of `season`'s games on dates matching `date {where} day`."""
    targets = f"SELECT game_id FROM games WHERE date {where} ? AND season = ? AND home_score IS NOT NULL"
    params = (day, season)
    conn.execute(f"UPDATE team_game_stats SET goals = 9, xg_5v5 = 9 WHERE game_id IN ({targets})", params)
    conn.execute(f"UPDATE shots SET team_id = (SELECT home_id FROM games g WHERE g.game_id = shots.game_id)"
                 f" WHERE game_id IN ({targets})", params)
    for (game_id,) in conn.execute(targets, params).fetchall():
        home = conn.execute("SELECT home_id FROM games WHERE game_id = ?", (game_id,)).fetchone()[0]
        upsert(conn, [_goal(game_id, 300 + k, home, 2) for k in range(6)])
    conn.execute(f"UPDATE games SET home_score = 15, away_score = 0, end_type = 'REG' WHERE game_id IN ({targets})", params)


def predict(conn: sqlite3.Connection, game: sqlite3.Row, as_of: str):
    return NhlAdapter(conn, CONFIG).score_distribution(game["game_id"], db.parse_ts(as_of))


def test_a_prediction_never_sees_its_own_day_or_later(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 20)
    as_of = f"{game['date']}T22:00:00Z"  # after that day's 17:00Z game started: rule 2 must still exclude it
    before = predict(conn, game, as_of)
    poison(conn, ">=", game["date"], SEASONS[1])
    after = predict(conn, game, as_of)
    assert np.array_equal(before.p_reg, after.p_reg)
    assert before.p_home_ot_win == after.p_home_ot_win


def test_poisoning_earlier_days_does_change_it(conn: sqlite3.Connection) -> None:
    seed_league(conn)  # the control: the test above would pass vacuously if predictions ignored data
    game = late_game(conn, SEASONS[1], 20)
    as_of = f"{game['date']}T22:00:00Z"
    before = predict(conn, game, as_of)
    poison(conn, "<", game["date"], SEASONS[1])  # this season's earlier days, which the ratings do use
    assert not np.array_equal(before.p_reg, predict(conn, game, as_of).p_reg)


def test_as_of_must_precede_the_game(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[0], 5)
    with pytest.raises(ValueError, match="not before"):
        predict(conn, game, game["start_ts"])


def test_a_season_opens_at_last_seasons_regressed_ratings(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    adapter = NhlAdapter(conn, CONFIG)
    opener = conn.execute("SELECT min(start_ts) FROM games WHERE season = ?", (SEASONS[1],)).fetchone()[0]
    opening = adapter.team_ratings(db.parse_ts(opener) - timedelta(hours=1))
    final = adapter._final_ratings(SEASONS[0], SEASONS[1])
    keep = 1 - CONFIG["ratings.prior_regression"]
    assert opening["off"].tolist() == pytest.approx([keep * value for value in final.offense], abs=1e-8)
    assert opening["def"].tolist() == pytest.approx([keep * value for value in final.defense], abs=1e-8)


def test_game_params_are_neutral_first_then_fit_on_earlier_seasons(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    adapter = NhlAdapter(conn, CONFIG)
    assert adapter._game_params(SEASONS[0]) == adapter.opening_params
    fitted = adapter._game_params(SEASONS[1])
    assert fitted != adapter.opening_params
    assert 0 < fitted.ot_decided < 1


def test_backtest_predicts_and_stores_every_finished_game(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    summaries = backtest_run.run(conn, CONFIG, list(SEASONS), model_version="abc1234+cafe0000")
    assert [s.games for s in summaries] == [2 * DATES, 2 * DATES]
    stored = conn.execute(
        "SELECT count(*), count(DISTINCT game_id), max(p.as_of < g.start_ts), min(p.as_of < g.start_ts)"
        " FROM predictions p JOIN games g USING (game_id) WHERE model_version = 'abc1234+cafe0000'"
    ).fetchone()
    assert tuple(stored) == (4 * DATES, 4 * DATES, 1, 1)
    ratings_rows = conn.execute("SELECT count(*) FROM ratings_history WHERE model_version = 'abc1234+cafe0000'")
    assert ratings_rows.fetchone()[0] == 2 * DATES * len(TEAMS)
    assert all(0 < s.log_loss < 1 for s in summaries)
