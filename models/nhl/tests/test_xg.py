"""xG features, fitting, and the walk-forward rule: a season is scored only by earlier seasons."""

import dataclasses
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from core.data.store import GameRow, GoalieGameRow, ShotRow, TeamGameStatsRow, TeamRow, upsert
from sports.nhl import xg

SPEC = xg.XgSpec(
    goal_line_x=89,
    blue_line_x=25,
    rebound_window_s=3,
    rush_window_s=4,
    rush_triggers=("takeaway",),
    skaters=(3, 6),
    distance_knots_ft=(10.0, 30.0),
    angle_knots_deg=(30.0,),
    shot_types=("wrist", "snap", "slap"),
    strength_states=("5v5", "5v4"),
    min_term_shots=50,
    season_half_life=1.0,
)
SEASONS = (20212022, 20222023, 20232024)


def shot_frame(**columns: list[object]) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "x": 79.0, "y": 0.0, "shot_type": "wrist", "shooter_skaters": 5, "defender_skaters": 5, "empty_net": 0,
        "prev_shot_gap_s": None, "prev_event_gap_s": None, "prev_event_x": None, "prev_event_type": None,
    }
    size = len(next(iter(columns.values())))
    return pd.DataFrame({name: columns.get(name, [value] * size) for name, value in defaults.items()})


def test_design_linear_splines() -> None:
    features = xg.design(shot_frame(x=[79.0, 49.0], y=[0.0, 40.0]), SPEC)
    assert features["distance"].tolist() == pytest.approx([10.0, 40 * 2**0.5])
    assert features["distance>10"].tolist() == pytest.approx([0.0, 40 * 2**0.5 - 10])
    assert features["angle"].tolist() == pytest.approx([0.0, 45.0])
    assert features["angle>30"].tolist() == pytest.approx([0.0, 15.0])


def test_design_indicators_rebounds_and_rushes() -> None:
    frame = shot_frame(
        shot_type=["wrist", "snap", "poke", None],
        shooter_skaters=[5, 5, 4, 5],
        defender_skaters=[5, 4, 4, 5],
        prev_shot_gap_s=[2, 3, 4, None],
        prev_event_gap_s=[3, 3, 3, 5],
        prev_event_x=[-30.0, 50.0, -30.0, -30.0],
        prev_event_type=["takeaway", "takeaway", "faceoff", "takeaway"],
    )
    features = xg.design(frame, SPEC)
    assert features["type=snap"].tolist() == [0, 1, 0, 0]
    assert features["type=other"].tolist() == [0, 0, 1, 1]  # unlisted and missing types
    assert features["strength=5v4"].tolist() == [0, 1, 0, 0]
    assert features["strength=other"].tolist() == [0, 0, 1, 0]
    assert features["rebound"].tolist() == [1, 1, 0, 0]
    assert features["rush"].tolist() == [1, 0, 0, 0]  # in the offensive zone, a faceoff, too slow


def test_distance_only_design_has_just_the_distance_terms() -> None:
    assert list(xg.design(shot_frame(x=[79.0]), SPEC, distance_only=True)) == [
        "intercept", "distance", "distance>10", "distance>30",
    ]


def test_scope_excludes_empty_nets_penalty_shots_and_unknown_locations() -> None:
    frame = shot_frame(
        empty_net=[0, 1, 0, 0], shooter_skaters=[5, 5, 1, 5], defender_skaters=[5, 5, 0, 5], x=[79.0, 79.0, 79.0, None]
    )
    assert xg.in_scope(frame, SPEC).tolist() == [True, False, False, False]


def test_season_weights_halve_each_season_back() -> None:
    weights = xg.season_weights(pd.Series([20242025, 20232024, 20212022]), 20252026, half_life=1.0)
    assert weights.tolist() == pytest.approx([1.0, 0.5, 0.125])


def test_fit_leaves_out_terms_too_rare_to_estimate() -> None:
    rng = np.random.default_rng(3)
    frame = shot_frame(x=list(rng.uniform(20, 88, 2000)), y=list(rng.uniform(-30, 30, 2000)))
    frame.loc[0, "shot_type"] = "poke"  # one "other" shot, and it scores: perfect separation
    features = xg.design(frame, SPEC)
    goals = (rng.uniform(size=2000) < expit(0.5 - 0.08 * features["distance"])).astype(int)
    goals[0] = 1
    coefficients = xg.fit(features, goals, np.ones(2000), SPEC.min_term_shots)
    assert "type=other" not in coefficients
    assert coefficients["distance"] < 0


# --- Walk-forward run on a synthetic database ---------------------------------------------------


def seed(conn: sqlite3.Connection, games_per_season: int = 30, shots_per_game: int = 60) -> None:
    """Two teams, three seasons of games whose goals depend on shot distance only."""
    rng = np.random.default_rng(11)
    upsert(conn, [TeamRow(1, "AAA", "Home", None, None), TeamRow(2, "BBB", "Away", None, None)])
    for season in SEASONS:
        year = season // 10000
        for number in range(1, games_per_season + 1):
            game_id = year * 1_000_000 + 20_000 + number
            day = f"{year}-11-{number % 28 + 1:02d}"
            upsert(conn, [GameRow(game_id, season, 2, day, f"{day}T00:00:00Z", 1, 2, 3, 2, "REG")])
            shots = [_shot(rng, game_id, event_id, team=1 + event_id % 2) for event_id in range(shots_per_game)]
            upsert(conn, shots)
            for team, goalie in ((1, 100), (2, 200)):
                upsert(conn, [TeamGameStatsRow(game_id, team, 0, 0, None, None, None, None)])
                upsert(conn, [GoalieGameRow(game_id, team, goalie, 1, 3600, 0, 0)])


def _shot(rng: np.random.Generator, game_id: int, event_id: int, team: int) -> ShotRow:
    x, y = float(rng.uniform(20, 88)), float(rng.uniform(-35, 35))
    goal = rng.uniform() < expit(0.8 - 0.08 * np.hypot(89 - x, y))
    return ShotRow(
        game_id, event_id, team, None, 300 - 100 * team, 1, event_id * 10, "goal" if goal else "shot-on-goal",
        x, y, str(rng.choice(["wrist", "snap", "slap"])), 5, int(rng.choice([5, 4])), 0,
        int(rng.choice([2, 20])), int(rng.choice([3, 10])), float(rng.choice([-30.0, 50.0])), "takeaway",
    )


def season_xg(conn: sqlite3.Connection, season: int) -> list[float | None]:
    return [row[0] for row in conn.execute(
        "SELECT s.xg FROM shots s JOIN games g USING (game_id) WHERE g.season = ? ORDER BY s.game_id, s.event_id",
        (season,),
    )]


def test_each_season_is_scored_by_a_model_of_earlier_seasons(conn: sqlite3.Connection) -> None:
    seed(conn)
    result = xg.run(conn, SPEC, model_version="test", n_bins=5)
    models = {row[0]: json.loads(row[1]) for row in conn.execute("SELECT season, train_seasons FROM xg_models")}
    assert models == {20222023: [20212022], 20232024: [20212022, 20222023]}
    assert all(value is None for value in season_xg(conn, 20212022))  # nothing earlier to learn from
    assert all(value is not None for value in season_xg(conn, 20232024))
    assert [e.season for e in result.evaluations] == [20222023, 20232024]


def test_scoring_a_season_never_sees_its_outcomes(conn: sqlite3.Connection) -> None:
    seed(conn)
    xg.run(conn, SPEC, model_version="test", n_bins=5)
    before = season_xg(conn, 20232024)
    # Flip every outcome in the scored season; its xG must not move.
    conn.execute(
        "UPDATE shots SET event_type = CASE event_type WHEN 'goal' THEN 'shot-on-goal' ELSE 'goal' END"
        " WHERE game_id IN (SELECT game_id FROM games WHERE season = 20232024)"
    )
    xg.run(conn, SPEC, model_version="test", n_bins=5)
    assert season_xg(conn, 20232024) == before


def test_game_totals_are_sums_of_shot_xg(conn: sqlite3.Connection) -> None:
    seed(conn)
    xg.run(conn, SPEC, model_version="test", n_bins=5)
    game_id = 2023020001
    per_team = dict(conn.execute(
        "SELECT team_id, total(xg) FROM shots WHERE game_id = ? GROUP BY team_id", (game_id,)).fetchall())
    per_team_5v5 = dict(conn.execute(
        "SELECT team_id, total(xg) FROM shots WHERE game_id = ? AND shooter_skaters = 5 AND defender_skaters = 5"
        " GROUP BY team_id", (game_id,)).fetchall())
    stats = {row[0]: row[1:] for row in conn.execute(
        "SELECT team_id, xg, xg_5v5, xga_5v5 FROM team_game_stats WHERE game_id = ?", (game_id,))}
    assert stats[1] == pytest.approx((per_team[1], per_team_5v5[1], per_team_5v5[2]))
    assert stats[2] == pytest.approx((per_team[2], per_team_5v5[2], per_team_5v5[1]))
    goalie = dict(conn.execute("SELECT goalie_id, xg_against FROM goalie_games WHERE game_id = ?", (game_id,)).fetchall())
    assert goalie == pytest.approx({100: per_team[2], 200: per_team[1]})  # team 1's goalie faces team 2


def test_first_season_totals_stay_empty(conn: sqlite3.Connection) -> None:
    seed(conn)
    xg.run(conn, SPEC, model_version="test", n_bins=5)
    row = conn.execute(
        "SELECT count(*) FROM team_game_stats t JOIN games g USING (game_id) WHERE g.season = 20212022 AND t.xg IS NOT NULL"
    ).fetchone()
    assert row[0] == 0


PINNED = "abc1234+cafe0000"  # a model_version that names a commit


def add_games(conn: sqlite3.Connection, season: int, first: int, count: int, rng_seed: int = 5) -> None:
    """Games played since the last fit, as ingest leaves them: shots and stat rows, no xG."""
    rng = np.random.default_rng(rng_seed)
    year = season // 10000
    for number in range(first, first + count):
        game_id = year * 1_000_000 + 20_000 + number
        day = f"{year}-12-{number % 28 + 1:02d}"
        upsert(conn, [GameRow(game_id, season, 2, day, f"{day}T00:00:00Z", 1, 2, 3, 2, "REG")])
        upsert(conn, [_shot(rng, game_id, event_id, team=1 + event_id % 2) for event_id in range(60)])
        for team, goalie in ((1, 100), (2, 200)):
            upsert(conn, [TeamGameStatsRow(game_id, team, 0, 0, None, None, None, None)])
            upsert(conn, [GoalieGameRow(game_id, team, goalie, 1, 3600, 0, 0)])


def xg_state(conn: sqlite3.Connection) -> list[list[tuple]]:
    """Every shot's xG and every per-game sum built from them."""
    return [[tuple(row) for row in conn.execute(sql)] for sql in (
        "SELECT game_id, event_id, xg FROM shots ORDER BY game_id, event_id",
        "SELECT game_id, team_id, xg, xg_5v5, xga_5v5 FROM team_game_stats ORDER BY game_id, team_id",
        "SELECT game_id, goalie_id, xg_against FROM goalie_games ORDER BY game_id, goalie_id",
    )]


def test_new_games_are_scored_as_a_full_refit_would_score_them(conn: sqlite3.Connection) -> None:
    seed(conn)
    xg.run(conn, SPEC, model_version=PINNED, n_bins=5)
    add_games(conn, 20232024, first=31, count=4)
    assert xg.bring_up_to_date(conn, SPEC, model_version=PINNED, n_bins=5) == xg.XgUpdate(refit=False, scored=240)
    scored = xg_state(conn)
    xg.run(conn, SPEC, model_version=PINNED, n_bins=5)
    assert xg_state(conn) == scored  # to the last bit: every shot and every per-game sum


def test_with_nothing_new_nothing_is_refit(conn: sqlite3.Connection) -> None:
    seed(conn)
    xg.run(conn, SPEC, model_version=PINNED, n_bins=5)
    before, fitted = xg_state(conn), conn.execute("SELECT season, created_ts FROM xg_models").fetchall()
    assert xg.bring_up_to_date(conn, SPEC, model_version=PINNED, n_bins=5) == xg.XgUpdate(refit=False, scored=0)
    assert xg_state(conn) == before
    assert conn.execute("SELECT season, created_ts FROM xg_models").fetchall() == fitted  # the models stay as stored


@pytest.mark.parametrize("change", ["spec", "commit", "uncommitted code", "late game in a training season",
                                    "no stored models"])
def test_anything_that_could_change_a_model_refits_them_all(conn: sqlite3.Connection, change: str) -> None:
    seed(conn)
    xg.run(conn, SPEC, model_version=PINNED, n_bins=5)
    spec, version = SPEC, PINNED
    if change == "spec":
        spec = dataclasses.replace(SPEC, season_half_life=2.0)
    elif change == "commit":
        version = "def5678+cafe0000"
    elif change == "uncommitted code":
        version = "abc1234-dirty+cafe0000"
    elif change == "late game in a training season":  # 2023-24's model learns from 2022-23
        add_games(conn, 20222023, first=31, count=1)
    else:
        conn.execute("DELETE FROM xg_models")
    add_games(conn, 20232024, first=31, count=2, rng_seed=6)
    assert xg.bring_up_to_date(conn, spec, model_version=version, n_bins=5).refit
    refit = xg_state(conn)
    xg.run(conn, spec, model_version=version, n_bins=5)
    assert xg_state(conn) == refit


def test_report_and_plot(conn: sqlite3.Connection) -> None:
    seed(conn)
    result = xg.run(conn, SPEC, model_version="abc1234+cafe0000", n_bins=5)
    report = xg.report_markdown(result, "abc1234+cafe0000")
    assert "| 2023-24 | 2021-22 to 2022-23 |" in report
    assert ("**PASS**" in report) == xg.passed(result)
    assert xg.calibration_svg(result).startswith("<svg")
