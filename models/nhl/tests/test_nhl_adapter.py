"""NhlAdapter and the backtest pipeline on a small synthetic league.

Includes the CLAUDE.md rule 1 test: a prediction must not change when every row timestamped at
or after its game day (results, team stats, shots, goalies) is replaced with garbage. The one
permitted exception, a backtest's actual starting goalie, is pinned down by its own test.
"""

import sqlite3
from datetime import date, timedelta

import numpy as np
import pytest

from core.config import PROJECT_ROOT, Config, load_config
from core.data import db
from core.data.store import (
    GameRow,
    GameVenueRow,
    GoalieRosterRow,
    GoalieStartRow,
    ShotRow,
    TeamGameStatsRow,
    TeamRow,
    upsert,
)
from core.game_model import derived
from core.game_model.score_dist import ScoreDist
from pipelines import backtest_run
from core.data.snapshots import Snapshot
from core.season.simulate import SeasonInputs
from core.season.standings import UNPLAYED
from sports.nhl.adapter import ACTUAL, LIKELY, NhlAdapter, RatingsCache
from sports.nhl.features import GOALIE_TERM, SITUATION_TERMS, TERMS

CONFIG = load_config(PROJECT_ROOT / "config" / "nhl.yaml")
STARTERS_UNKNOWN = CONFIG.override({"goalie.use_actual_starters": False})
RATINGS_ONLY = CONFIG.override({"goalie.enabled": False, "situational.enabled": False, "calibration.enabled": False})
TEAMS = (1, 2, 3, 4)
STRENGTH = {1: 1.15, 2: 1.05, 3: 0.95, 4: 0.85}  # so ratings, and the calibration fit on them, have something to find
ZONE_MIN = {1: 0, 2: 0, 3: -60, 4: -180}  # each team's rink: minutes from Eastern time
SEASONS = (20212022, 20222023)
PAIRINGS = (((1, 2), (3, 4)), ((1, 3), (2, 4)), ((1, 4), (2, 3)))
DATES = 36  # per season, two games a day at 17:00Z and 23:00Z; every second game day is a back-to-back
SAVES = 12  # shots on goal each goalie stops per game


def game_day(season: int, day_index: int) -> str:
    """Game days come in pairs on consecutive dates, then two days off."""
    return (date(season // 10000, 10, 10) + timedelta(days=4 * (day_index // 2) + day_index % 2)).isoformat()


def goalie(team: int, day_index: int) -> int:
    """Each team has a number one (x1) and a backup (x2) who starts every fourth game day."""
    return 10 * team + (2 if (day_index + team) % 4 == 0 else 1)


def seed_league(conn: sqlite3.Connection, seasons: tuple[int, ...] = SEASONS) -> None:
    """Seasons of Poisson scores between unequal teams; every third game is tied and goes to OT or a shootout.

    Like the real data, the first season has no xG: shots carry xG, and team stats 5v5 xG, from the second on.
    """
    rng = np.random.default_rng(3)
    upsert(conn, [TeamRow(team, f"T{team}", f"Team {team}", "Div", "Conf") for team in TEAMS])
    for season in seasons:
        games, venues, stats, starts, shots = [], [], [], [], []
        for day_index in range(DATES):
            day = game_day(season, day_index)
            for slot, (a, b) in enumerate(PAIRINGS[day_index % 3]):
                home, away = (a, b) if day_index % 2 == 0 else (b, a)
                number = 2 * day_index + slot + 1
                game_id = (season // 10000) * 1_000_000 + 20_000 + number
                start_ts = f"{day}T{17 + 6 * slot}:00:00Z"
                edge = STRENGTH[home] / STRENGTH[away]
                regulation = [int(rng.poisson(3.0 * edge)), int(rng.poisson(2.7 / edge))]
                if number % 3 == 0:
                    regulation[1] = regulation[0]
                final, end, overtime_goal = list(regulation), "REG", None
                if regulation[0] == regulation[1]:
                    end = "OT" if number % 2 else "SO"
                    winner = 0 if rng.uniform() < 0.55 else 1
                    final[winner] += 1
                    overtime_goal = winner if end == "OT" else None
                games.append(GameRow(game_id, season, 2, day, start_ts, home, away, *final, end))
                venues.append(GameVenueRow(game_id, -240 + ZONE_MIN[home], -240, 0))
                for side, (team, opponent) in enumerate(((home, away), (away, home))):
                    in_net = goalie(opponent, day_index)
                    scored = regulation[side] + (overtime_goal == side)
                    stats.append(TeamGameStatsRow(game_id, team, scored, SAVES + scored, None, None, None, None))
                    starts.append(GoalieStartRow(game_id, team, goalie(team, day_index), ACTUAL, start_ts))
                    shots += [shot(game_id, 100 * side + k, team, in_net, 1 + k % 3) for k in range(regulation[side])]
                    shots += [shot(game_id, 500 + 100 * side + k, team, in_net, 1 + k % 3, "shot-on-goal") for k in range(SAVES)]
                    if overtime_goal == side:
                        shots.append(shot(game_id, 200, team, in_net, 4))
        upsert(conn, games)
        upsert(conn, venues)
        upsert(conn, stats)
        upsert(conn, starts)
        upsert(conn, shots)
    with_xg = "(SELECT game_id FROM games WHERE season > ?)"
    conn.execute(f"UPDATE team_game_stats SET xg_5v5 = 0.7 * goals + 0.3 WHERE game_id IN {with_xg}", (seasons[0],))
    conn.execute(f"UPDATE shots SET xg = 0.2 WHERE game_id IN {with_xg}", (seasons[0],))


def shot(game_id: int, event_id: int, team: int, in_net: int, period: int, kind: str = "goal") -> ShotRow:
    return ShotRow(game_id, event_id, team, None, in_net, period, 600, kind, 80.0, 0.0, "wrist", 5, 5, 0,
                   None, None, None, None)


def late_game(conn: sqlite3.Connection, season: int, day_index: int) -> sqlite3.Row:
    """The 23:00Z game on a season's `day_index`-th game day."""
    return conn.execute(
        "SELECT * FROM games WHERE season = ? AND start_ts LIKE '%T23:00:00Z' ORDER BY start_ts LIMIT 1 OFFSET ?",
        (season, day_index),
    ).fetchone()


def poison(conn: sqlite3.Connection, where: str, day: str, season: int, *, spare_starters_of: int | None = None) -> None:
    """Wreck everything `season`'s games on dates matching `date {where} day` left behind: results, team
    stats, shots and who was in net, the starters on record, and where the games were played.

    `spare_starters_of` keeps one game's starter rows as they are.
    """
    targets = f"SELECT game_id FROM games WHERE date {where} ? AND season = ? AND home_score IS NOT NULL"
    params = (day, season)
    conn.execute(f"UPDATE team_game_stats SET goals = 9, xg_5v5 = 9 WHERE game_id IN ({targets})", params)
    conn.execute(f"UPDATE shots SET team_id = (SELECT home_id FROM games g WHERE g.game_id = shots.game_id),"
                 f" goalie_id = 99, xg = 0.9 WHERE game_id IN ({targets})", params)
    for (game_id,) in conn.execute(targets, params).fetchall():
        home = conn.execute("SELECT home_id FROM games WHERE game_id = ?", (game_id,)).fetchone()[0]
        upsert(conn, [shot(game_id, 900 + k, home, 99, 2) for k in range(6)])
    conn.execute(f"UPDATE goalie_starts SET goalie_id = 99 WHERE game_id IN ({targets}) AND game_id IS NOT ?",
                 (*params, spare_starters_of))
    conn.execute(f"UPDATE game_venues SET utc_offset_min = 120 WHERE game_id IN ({targets})", params)
    conn.execute(f"UPDATE games SET home_score = 15, away_score = 0, end_type = 'REG' WHERE game_id IN ({targets})", params)


def predict(conn: sqlite3.Connection, game: sqlite3.Row, as_of: str, config: Config = CONFIG) -> ScoreDist:
    return NhlAdapter(conn, config).score_distribution(game["game_id"], db.parse_ts(as_of))


def same(a: ScoreDist, b: ScoreDist) -> bool:
    return a.to_bytes() == b.to_bytes()


def own_venue(conn: sqlite3.Connection, game: sqlite3.Row) -> tuple[int, int]:
    """The predicted game's venue: a schedule fact the model may use, so tests put it back after poisoning."""
    return tuple(conn.execute("SELECT utc_offset_min, game_id FROM game_venues WHERE game_id = ?", (game["game_id"],)).fetchone())


# --- Leakage ------------------------------------------------------------------------------------


def test_a_prediction_never_sees_its_own_day_or_later(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)  # a back-to-back day, so yesterday's games matter most
    as_of = f"{game['date']}T22:00:00Z"  # after that day's 17:00Z game started: rule 2 must still exclude it
    venue = own_venue(conn, game)
    before = predict(conn, game, as_of, STARTERS_UNKNOWN)
    poison(conn, ">=", game["date"], SEASONS[1])
    conn.execute("UPDATE game_venues SET utc_offset_min = ? WHERE game_id = ?", venue)
    assert same(before, predict(conn, game, as_of, STARTERS_UNKNOWN))


def test_the_actual_starter_is_the_only_thing_a_backtest_takes_from_the_game_itself(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    as_of = f"{game['date']}T22:00:00Z"
    venue = own_venue(conn, game)
    before = predict(conn, game, as_of)  # CONFIG uses actual starters
    blind = predict(conn, game, as_of, STARTERS_UNKNOWN)
    poison(conn, ">=", game["date"], SEASONS[1], spare_starters_of=game["game_id"])
    conn.execute("UPDATE game_venues SET utc_offset_min = ? WHERE game_id = ?", venue)
    assert same(before, predict(conn, game, as_of))

    assert goalie(game["home_id"], 21) == 10 * game["home_id"] + 1
    conn.execute("UPDATE goalie_starts SET goalie_id = ? WHERE game_id = ? AND team_id = ?",
                 (10 * game["home_id"] + 2, game["game_id"], game["home_id"]))  # the backup starts instead
    assert not same(before, predict(conn, game, as_of))  # the leak: who started moves the prediction
    assert same(blind, predict(conn, game, as_of, STARTERS_UNKNOWN))  # and switched off, it cannot


def test_poisoning_earlier_days_does_change_it(conn: sqlite3.Connection) -> None:
    seed_league(conn)  # the control: the tests above would pass vacuously if predictions ignored data
    game = late_game(conn, SEASONS[1], 21)
    as_of = f"{game['date']}T22:00:00Z"
    before = predict(conn, game, as_of, STARTERS_UNKNOWN)
    poison(conn, "<", game["date"], SEASONS[1])  # this season's earlier days, which the model does use
    assert not same(before, predict(conn, game, as_of, STARTERS_UNKNOWN))


def test_as_of_must_precede_the_game(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[0], 5)
    with pytest.raises(ValueError, match="not before"):
        predict(conn, game, game["start_ts"])


def test_a_seasons_fits_come_from_earlier_seasons_only(conn: sqlite3.Connection) -> None:
    seed_league(conn)

    def fits() -> tuple[object, ...]:
        adapter = NhlAdapter(conn, CONFIG)
        return adapter._adjustment(SEASONS[1]), adapter._game_params(SEASONS[1]), adapter._calibration(SEASONS[1])

    before = fits()
    poison(conn, ">=", game_day(SEASONS[1], 0), SEASONS[1])  # the whole season being predicted
    assert fits() == before


# --- Starters -----------------------------------------------------------------------------------


def test_backtests_fall_back_to_the_actual_starter_and_say_so(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    features = NhlAdapter(conn, CONFIG).build_features(game["game_id"], db.parse_ts(f"{game['date']}T22:00:00Z"))
    assert features["home_starter"] == goalie(game["home_id"], 21)
    assert features["away_starter"] == goalie(game["away_id"], 21)
    assert (features["home_starter_source"], features["away_starter_source"]) == (ACTUAL, ACTUAL)


def test_without_actual_starters_the_likeliest_goalies_stand_in(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    as_of = db.parse_ts(f"{game['date']}T22:00:00Z")
    adapter = NhlAdapter(conn, STARTERS_UNKNOWN)
    features = adapter.build_features(game["game_id"], as_of)
    odds = features["home_starter_odds"]
    assert features["home_starter_source"] == LIKELY and features["home_starter"] == odds[0][0]
    assert {goalie for goalie, _ in odds} == {10 * game["home_id"] + 1, 10 * game["home_id"] + 2}
    assert sum(chance for _, chance in odds) == pytest.approx(1.0)
    terms = dict(zip(TERMS, adapter._game_inputs(game, adapter._snapshot_for(game, db.format_ts(as_of))).terms[0]))
    assert 0 < terms["def_goalie_back_to_back"] < 1  # the chance the starter also played last night
    assert not np.isnan(terms[GOALIE_TERM])

    mixed = NhlAdapter(conn, STARTERS_UNKNOWN.override({"goalie.likely_starters": 0}))
    features = mixed.build_features(game["game_id"], as_of)
    assert (features["home_starter"], features["home_starter_source"]) == (None, None)
    terms = dict(zip(TERMS, mixed._game_inputs(game, mixed._snapshot_for(game, db.format_ts(as_of))).terms[0]))
    assert np.isnan(terms["def_goalie_back_to_back"])  # unknowable without the starter
    assert not np.isnan(terms[GOALIE_TERM])  # the team's recent mix of goalies stands in


def test_the_goalie_who_started_last_night_is_as_likely_to_start_again_as_before(conn: sqlite3.Connection) -> None:
    """Day 21 is the second night of a back-to-back. Each team has two goalies, so the one who
    started on day 20 starts again with the rate fit on the earlier season: in this league the
    backup takes one night in four, so half of all back-to-backs have the same goalie twice."""
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    adapter = NhlAdapter(conn, STARTERS_UNKNOWN)
    features = adapter.build_features(game["game_id"], db.parse_ts(f"{game['date']}T12:00:00Z"))
    rate = adapter._repeat_rate(SEASONS[1])
    assert rate == pytest.approx(0.5, abs=0.1)
    assert adapter._repeat_rate(SEASONS[0]) is None  # nothing earlier to fit on
    for side, team in (("home", game["home_id"]), ("away", game["away_id"])):
        assert dict(features[f"{side}_starter_odds"])[goalie(team, 20)] == pytest.approx(rate)


def test_an_announcement_before_the_snapshot_beats_the_actual_starter(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    home, backup = game["home_id"], 10 * game["home_id"] + 2
    assert goalie(home, 21) != backup
    as_of = db.parse_ts(f"{game['date']}T22:00:00Z")
    upsert(conn, [
        GoalieStartRow(game["game_id"], home, backup, "projected", f"{game['date']}T15:00:00Z"),
        GoalieStartRow(game["game_id"], home, 77, "confirmed", f"{game['date']}T22:30:00Z"),  # too late to be known
    ])
    features = NhlAdapter(conn, CONFIG).build_features(game["game_id"], as_of)
    assert (features["home_starter"], features["home_starter_source"]) == (backup, "projected")
    assert features["away_starter_source"] == ACTUAL


def test_a_game_not_yet_played_has_no_actual_starter_to_leak(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    day = (date.fromisoformat(game_day(SEASONS[1], DATES - 1)) + timedelta(days=2)).isoformat()
    upsert(conn, [GameRow(2022029999, SEASONS[1], 2, day, f"{day}T23:00:00Z", 1, 4, None, None, None)])
    upsert(conn, [GameVenueRow(2022029999, -240, -240, 0)])
    adapter = NhlAdapter(conn, CONFIG)
    as_of = db.parse_ts(f"{day}T22:00:00Z")
    features = adapter.build_features(2022029999, as_of)
    assert features["home_starter_source"] == LIKELY  # never ACTUAL: there is none to leak
    dist = adapter.score_distribution(2022029999, as_of)
    assert 0 < derived.p_home_win(dist) < 1
    assert features["lambda_home"] != features["ratings_lambda_home"]  # rest, travel and the goalie mix still count


# --- What the adjustments do ----------------------------------------------------------------------


def test_switching_everything_off_leaves_the_ratings_means(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    as_of = db.parse_ts(f"{game['date']}T22:00:00Z")
    adapter = NhlAdapter(conn, RATINGS_ONLY)
    features = adapter.build_features(game["game_id"], as_of)
    assert (features["lambda_home"], features["lambda_away"]) == (features["ratings_lambda_home"], features["ratings_lambda_away"])
    assert features["home_starter"] is None
    dist = adapter.score_distribution(game["game_id"], as_of)
    assert (dist.win_intercept, dist.win_slope) == (0.0, 1.0)


def test_the_model_moves_the_means_and_calibrates(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 21)
    as_of = db.parse_ts(f"{game['date']}T22:00:00Z")
    adapter = NhlAdapter(conn, CONFIG)
    features = adapter.build_features(game["game_id"], as_of)
    ratings_only = NhlAdapter(conn, RATINGS_ONLY).build_features(game["game_id"], as_of)
    assert (features["ratings_lambda_home"], features["ratings_lambda_away"]) == (
        ratings_only["lambda_home"], ratings_only["lambda_away"])
    assert features["lambda_home"] != features["ratings_lambda_home"]
    dist = adapter.score_distribution(game["game_id"], as_of)
    assert (dist.win_intercept, dist.win_slope) != (0.0, 1.0)
    assert dist.win_slope > 0


def test_situational_terms_of_a_back_to_back_with_travel(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    # Game day 21 is the second of a pair: everyone played yesterday, in the other team's or another rink.
    game = late_game(conn, SEASONS[1], 21)
    adapter = NhlAdapter(conn, CONFIG)
    home_terms, away_terms = (dict(zip(TERMS, terms)) for terms in adapter.day_inputs(game["game_id"], game["date"]).terms)
    assert home_terms["att_back_to_back"] == home_terms["def_back_to_back"] == 1.0
    assert home_terms["att_rest"] == home_terms["def_rest"] == 0.0
    yesterday = {
        team: conn.execute(
            "SELECT home_id FROM games WHERE date < ? AND ? IN (home_id, away_id) ORDER BY date DESC LIMIT 1",
            (game["date"], team),
        ).fetchone()[0]
        for team in (game["home_id"], game["away_id"])
    }
    hours = {team: abs(ZONE_MIN[game["home_id"]] - ZONE_MIN[rink]) / 60 for team, rink in yesterday.items()}
    assert home_terms["att_travel"] == away_terms["def_travel"] == hours[game["home_id"]]
    assert home_terms["def_travel"] == away_terms["att_travel"] == hours[game["away_id"]]
    # The home team shoots on the away goalie: did he also play yesterday?
    away_goalie_again = goalie(game["away_id"], 21) == goalie(game["away_id"], 20)
    assert home_terms["def_goalie_back_to_back"] == float(away_goalie_again)


def test_a_rested_game_day_has_no_back_to_back_terms(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 20)  # the first of a pair: two days off before it
    terms = dict(zip(TERMS, NhlAdapter(conn, CONFIG).day_inputs(game["game_id"], game["date"]).terms[0]))
    assert terms["att_back_to_back"] == terms["def_goalie_back_to_back"] == 0.0
    assert terms["att_rest"] == 1.0  # two days off: one beyond the usual


def test_a_teams_first_game_of_the_season_counts_as_rested_and_untravelled(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 0)
    terms = dict(zip(TERMS, NhlAdapter(conn, CONFIG).day_inputs(game["game_id"], game["date"]).terms[0]))
    assert (terms["att_back_to_back"], terms["att_rest"], terms["att_travel"]) == (0.0, CONFIG["situational.rest_cap_days"] - 1, 0.0)


def test_goalies_are_rated_only_once_shots_have_xg(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    adapter = NhlAdapter(conn, CONFIG)
    first = late_game(conn, SEASONS[0], 30)
    assert dict(zip(TERMS, adapter.day_inputs(first["game_id"], first["date"]).terms[0]))[GOALIE_TERM] == 0.0
    later = late_game(conn, SEASONS[1], 30)
    edges = [dict(zip(TERMS, terms))[GOALIE_TERM] for terms in adapter.day_inputs(later["game_id"], later["date"]).terms]
    assert all(edge != 0.0 and abs(edge) < 0.5 for edge in edges)


def test_the_goalie_coefficient_is_face_value_until_a_rated_season_can_teach_it(conn: sqlite3.Connection) -> None:
    seasons = (*SEASONS, 20232024)
    seed_league(conn, seasons)
    adapter = NhlAdapter(conn, CONFIG)
    coefficient = {season: dict(zip(TERMS, adapter._adjustment(season).coefficients))[GOALIE_TERM] for season in seasons}
    assert coefficient[seasons[0]] == coefficient[seasons[1]] == -1.0  # nothing earlier, then a season without ratings
    assert coefficient[seasons[2]] != -1.0
    situational = dict(zip(TERMS, adapter._adjustment(seasons[1]).coefficients))
    assert any(situational[term] != 0.0 for term in SITUATION_TERMS)  # the first season already teaches these


# --- Priors, game parameters, calibration ---------------------------------------------------------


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


def test_the_first_season_is_not_calibrated_and_the_window_is_configurable(conn: sqlite3.Connection) -> None:
    seasons = (*SEASONS, 20232024)
    seed_league(conn, seasons)
    everything = NhlAdapter(conn, CONFIG)
    assert (everything._calibration(seasons[0]).intercept, everything._calibration(seasons[0]).slope) == (0.0, 1.0)
    last_only = NhlAdapter(conn, CONFIG.override({"calibration.train_seasons": 1}))
    assert everything._calibration(seasons[1]) == last_only._calibration(seasons[1])  # one earlier season either way
    assert everything._calibration(seasons[2]) != last_only._calibration(seasons[2])


@pytest.mark.parametrize("setting", [0, -1, "some", 1.5, True])
def test_a_nonsense_calibration_window_is_rejected(conn: sqlite3.Connection, setting: object) -> None:
    with pytest.raises(ValueError, match="train_seasons"):
        NhlAdapter(conn, CONFIG.override({"calibration.train_seasons": setting}))


# --- Backtest pipeline ----------------------------------------------------------------------------


def test_backtest_predicts_and_stores_every_finished_game(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    result = backtest_run.run(conn, CONFIG, list(SEASONS), model_version="abc1234+cafe0000")
    assert result.stored
    assert [s.games for s in result.summaries] == [2 * DATES, 2 * DATES]
    assert result.actual_starters == 4 * DATES
    stored = conn.execute(
        "SELECT count(*), count(DISTINCT game_id), max(p.as_of < g.start_ts), min(p.as_of < g.start_ts)"
        " FROM predictions p JOIN games g USING (game_id) WHERE model_version = 'abc1234+cafe0000'"
    ).fetchone()
    assert tuple(stored) == (4 * DATES, 4 * DATES, 1, 1)
    ratings_rows = conn.execute("SELECT count(*) FROM ratings_history WHERE model_version = 'abc1234+cafe0000'")
    assert ratings_rows.fetchone()[0] == 2 * DATES * len(TEAMS)
    assert all(0 < s.log_loss < 1 for s in result.summaries)


def test_stored_predictions_carry_the_adjusted_means_and_the_calibrated_probability(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    backtest = backtest_run.walk(conn, CONFIG, list(SEASONS))
    backtest_run.store(conn, backtest, "abc1234+cafe0000", ratings_history=False)
    assert conn.execute("SELECT count(*) FROM ratings_history").fetchone()[0] == 0
    prediction = backtest.predictions[-1]
    row = conn.execute("SELECT * FROM predictions WHERE game_id = ?", (prediction.game_id,)).fetchone()
    dist = ScoreDist.from_bytes(row["dist_blob"])
    assert (row["home_xg"], row["away_xg"]) == (prediction.features["lambda_home"], prediction.features["lambda_away"])
    assert (dist.win_intercept, dist.win_slope) == (prediction.dist.win_intercept, prediction.dist.win_slope)
    assert (dist.win_intercept, dist.win_slope) != (0.0, 1.0)
    assert row["p_home_win"] == derived.p_home_win(dist)
    assert row["p_home_win"] != derived.p_home_win_uncalibrated(dist)


@pytest.mark.parametrize("version", ["abc1234-dirty+cafe0000", "nogit+cafe0000"])
def test_a_backtest_from_unpinned_code_is_not_stored(conn: sqlite3.Connection, version: str) -> None:
    seed_league(conn)
    result = backtest_run.run(conn, RATINGS_ONLY, [SEASONS[0]], model_version=version)
    assert not result.stored
    assert [s.games for s in result.summaries] == [2 * DATES]
    assert result.actual_starters == 0  # nothing switched on needs a starter
    assert conn.execute("SELECT count(*) FROM predictions").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM ratings_history").fetchone()[0] == 0


def test_adapters_with_the_same_ratings_settings_share_their_fits(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    cache = RatingsCache()
    model = backtest_run.walk(conn, CONFIG, list(SEASONS), cache)
    fits = len(model.adapter._states)
    baseline = backtest_run.walk(conn, RATINGS_ONLY, list(SEASONS), cache)
    assert baseline.adapter._states is model.adapter._states
    assert len(model.adapter._states) == fits  # the baseline fitted nothing new
    alone = backtest_run.walk(conn, RATINGS_ONLY, list(SEASONS))
    assert [same(a.dist, b.dist) for a, b in zip(baseline.predictions, alone.predictions)] == [True] * (4 * DATES)

    goals_only = NhlAdapter(conn, CONFIG.override({"ratings.xg_weight": 0.0}), cache)
    assert goals_only._states is not model.adapter._states  # different ratings: its own fits


# --- Season simulation inputs -------------------------------------------------------------------


def season_inputs(conn: sqlite3.Connection, day: str, config: Config = CONFIG) -> SeasonInputs:
    return NhlAdapter(conn, config).season_inputs(SEASONS[1], Snapshot.before_day(conn, day, 60))


def as_arrays(inputs: SeasonInputs) -> list[np.ndarray]:
    return [inputs.home_goals, inputs.away_goals, inputs.end, inputs.forfeit, inputs.home_ice, inputs.adjustment,
            inputs.playoff_adjustment, inputs.posterior.fitted, inputs.posterior.scale]


def test_season_inputs_never_see_the_snapshots_day_or_later(conn: sqlite3.Connection) -> None:
    """Rule 1 for the season simulator. Later fixtures are schedule facts (teams, dates, venues),
    so the venues go back after poisoning; their results, stats, shots and starters stay wrecked.
    CONFIG backtests with actual starters: none may reach a game the simulator plays out."""
    seed_league(conn)
    day = game_day(SEASONS[1], 20)
    before = season_inputs(conn, day)
    venues = conn.execute("SELECT utc_offset_min, game_id FROM game_venues").fetchall()
    poison(conn, ">=", day, SEASONS[1])
    conn.executemany("UPDATE game_venues SET utc_offset_min = ? WHERE game_id = ?", venues)
    after = season_inputs(conn, day)
    assert all(np.array_equal(a, b) for a, b in zip(as_arrays(before), as_arrays(after)))
    assert (after.end[40:] == UNPLAYED).all() and (after.end[:40] != UNPLAYED).all()  # two games a day


def test_season_inputs_do_use_the_days_before(conn: sqlite3.Connection) -> None:
    seed_league(conn)  # the control for the test above
    day = game_day(SEASONS[1], 20)
    before = season_inputs(conn, day)
    poison(conn, "<", day, SEASONS[1])
    assert not np.array_equal(before.posterior.fitted, season_inputs(conn, day).posterior.fitted)


def test_the_simulators_means_are_the_adapters_for_the_snapshots_games(conn: sqlite3.Connection) -> None:
    """At the fitted ratings, a game on the snapshot's own day gets the means the adapter predicts
    for it (starters unknown), and the posterior's teams follow the league."""
    seed_league(conn)
    day = game_day(SEASONS[1], 20)
    team_mix = STARTERS_UNKNOWN.override({"goalie.likely_starters": 0})  # as the simulator weighs unknown starters
    inputs = season_inputs(conn, day, team_mix)
    adapter = NhlAdapter(conn, team_mix)
    snapshot = Snapshot.before_day(conn, day, 60)
    fitted = inputs.posterior.at_fitted(1)
    for index in (40, 41):  # that day's two games
        game_id = int(conn.execute("SELECT game_id FROM games WHERE season = ? ORDER BY start_ts, game_id"
                                   " LIMIT 1 OFFSET ?", (SEASONS[1], index)).fetchone()[0])
        features = adapter.build_features(game_id, db.parse_ts(snapshot.as_of))
        home, away = inputs.schedule.home[index], inputs.schedule.away[index]
        log_home = (fitted.intercept[0] + fitted.home[0] * inputs.home_ice[index] + fitted.offense[0, home]
                    - fitted.defense[0, away] + inputs.adjustment[index, 0])
        log_away = fitted.intercept[0] + fitted.offense[0, away] - fitted.defense[0, home] + inputs.adjustment[index, 1]
        assert (np.exp(log_home), np.exp(log_away)) == pytest.approx(
            (features["lambda_home"], features["lambda_away"]), rel=1e-9)
    assert inputs.league.teams == TEAMS
    assert inputs.posterior.sd[2:].min() > 0


def test_a_neutral_site_takes_home_ice_away(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 30)
    as_of = db.parse_ts(f"{game['date']}T12:00:00Z")
    at_home = NhlAdapter(conn, RATINGS_ONLY).build_features(game["game_id"], as_of)
    conn.execute("UPDATE game_venues SET neutral_site = 1 WHERE game_id = ?", (game["game_id"],))
    neutral = NhlAdapter(conn, RATINGS_ONLY).build_features(game["game_id"], as_of)
    ratings = NhlAdapter(conn, RATINGS_ONLY).team_ratings(as_of)
    assert neutral["lambda_home"] == pytest.approx(at_home["lambda_home"] * np.exp(-ratings["home_adv"].iloc[0]))
    assert neutral["lambda_away"] == pytest.approx(at_home["lambda_away"])
    index = int(np.flatnonzero(season_inputs(conn, game["date"]).home_ice == 0)[0])
    assert conn.execute("SELECT game_id FROM games WHERE season = ? ORDER BY start_ts, game_id LIMIT 1 OFFSET ?",
                        (SEASONS[1], index)).fetchone()[0] == game["game_id"]


def test_an_overtime_goal_into_an_empty_net_costs_the_loser_its_point(conn: sqlite3.Connection) -> None:
    seed_league(conn)
    last = game_day(SEASONS[1], DATES - 1)
    after = (date.fromisoformat(last) + timedelta(days=1)).isoformat()
    adapter = NhlAdapter(conn, CONFIG)
    before = adapter.standings(SEASONS[1], Snapshot.before_day(conn, after, 60))
    game_id, home, away, home_score, away_score = conn.execute(
        "SELECT game_id, home_id, away_id, home_score, away_score FROM games WHERE season = ? AND end_type = 'OT'"
        " ORDER BY start_ts LIMIT 1", (SEASONS[1],)).fetchone()
    loser = home if home_score < away_score else away
    conn.execute("UPDATE shots SET empty_net = 1, goalie_id = NULL WHERE game_id = ? AND period = 4", (game_id,))
    now = NhlAdapter(conn, CONFIG).standings(SEASONS[1], Snapshot.before_day(conn, after, 60))
    position = TEAMS.index(loser)
    assert now.record.points[position] == before.record.points[position] - 1
    assert now.record.losses[position] == before.record.losses[position] + 1
    assert now.record.points.sum() == before.record.points.sum() - 1


def test_a_goalie_list_known_before_the_prediction_decides_the_likely_starters(conn: sqlite3.Connection) -> None:
    """The home team's number one has left, and the other number one of a team has joined; the
    list comes out at 10:00 on the game day. Before it, the old pair; after, the new one, the
    newcomer bringing his share of starts from his old team."""
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 30)
    home, other = game["home_id"], next(team for team in TEAMS if team not in (game["home_id"], game["away_id"]))
    backup, newcomer = 10 * home + 2, 10 * other + 1
    upsert(conn, [GoalieRosterRow(home, goalie, f"{game['date']}T10:00:00Z") for goalie in (backup, newcomer)])
    adapter = NhlAdapter(conn, STARTERS_UNKNOWN)
    before = dict(adapter.build_features(game["game_id"], db.parse_ts(f"{game['date']}T09:00:00Z"))["home_starter_odds"])
    after = dict(adapter.build_features(game["game_id"], db.parse_ts(f"{game['date']}T11:00:00Z"))["home_starter_odds"])
    assert set(before) == {10 * home + 1, backup}
    assert set(after) == {newcomer, backup}
    assert after[newcomer] > after[backup]  # a number one elsewhere, a backup here
