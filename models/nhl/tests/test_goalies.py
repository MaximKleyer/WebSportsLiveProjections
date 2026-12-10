"""Goalie ratings and absorbed goaltending, against hand-computed cases."""

import math

import pandas as pd
import pytest

from sports.nhl.goalies import (
    likely_starters,
    on_roster,
    workloads,
    start_odds,
    APPEARANCE_COLUMNS,
    SHARE_COLUMNS,
    GoalieRatings,
    TeamGoaltending,
    goalie_edge,
    net_shares,
    pregame_starter,
    rate_goalies,
    team_goaltending,
)

PRIOR_SHOTS = 1500


def appearances(*rows: tuple) -> pd.DataFrame:
    """Rows of (game_id, season, date, team_id, goalie_id, shots, rated_shots, xg, goals)."""
    return pd.DataFrame(list(rows), columns=list(APPEARANCE_COLUMNS))


def shares(*rows: tuple[int, int, float]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(SHARE_COLUMNS))


def test_rating_is_goals_saved_per_shot_shrunk_by_the_prior_shots() -> None:
    ratings = rate_goalies(
        appearances(
            (1, 2022, "2022-10-10", 10, 1, 1000, 1000, 100.0, 90),
            (1, 2022, "2022-10-10", 20, 2, 1000, 1000, 100.0, 110),
        ),
        PRIOR_SHOTS,
    )
    assert ratings.per_shot == pytest.approx({1: 10 / 2500, 2: -10 / 2500})
    assert ratings.goals_per_shot == pytest.approx(200 / 2000)


def test_each_seasons_xg_is_rescaled_to_the_goals_the_league_allowed() -> None:
    # 2022 xG runs 10% hot and 2023 runs 20% cold; after rescaling both goalies saved the same each season.
    ratings = rate_goalies(
        appearances(
            (1, 2022, "2022-10-10", 10, 1, 1000, 1000, 110.0, 90),
            (1, 2022, "2022-10-10", 20, 2, 1000, 1000, 110.0, 110),
            (2, 2023, "2023-10-10", 10, 1, 500, 500, 40.0, 45),
            (2, 2023, "2023-10-10", 20, 2, 500, 500, 40.0, 55),
        ),
        PRIOR_SHOTS,
    )
    assert ratings.per_shot == pytest.approx({1: (10 + 5) / 3000, 2: -(10 + 5) / 3000})
    assert sum(ratings.per_shot.values()) == pytest.approx(0.0)  # equal shots: the league saves what is expected


def test_only_rated_shots_count_and_an_unknown_goalie_is_average() -> None:
    ratings = rate_goalies(
        appearances(
            (1, 2021, "2021-10-10", 10, 1, 900, 0, 0.0, 0),  # a season with no xG at all
            (2, 2022, "2022-10-10", 10, 1, 500, 500, 50.0, 40),
            (2, 2022, "2022-10-10", 20, 2, 500, 500, 50.0, 60),
        ),
        PRIOR_SHOTS,
    )
    assert ratings.per_shot[1] == pytest.approx(10 / 2000)
    assert ratings.of(1) == ratings.per_shot[1]
    assert ratings.of(999) == 0.0


def test_no_rated_shots_means_no_ratings() -> None:
    ratings = rate_goalies(appearances((1, 2021, "2021-10-10", 10, 1, 30, 0, 0.0, 0)), PRIOR_SHOTS)
    assert ratings.per_shot == {1: 0.0}
    assert math.isnan(ratings.goals_per_shot)
    assert rate_goalies(appearances(), PRIOR_SHOTS).per_shot == {}


def test_net_shares_split_each_games_weight_by_shots_faced() -> None:
    rows = appearances(
        (1, 2022, "2022-10-10", 10, 1, 30, 30, 3.0, 3),  # pulled: two goalies share the game
        (1, 2022, "2022-10-10", 10, 2, 10, 10, 1.0, 2),
        (1, 2022, "2022-10-10", 20, 3, 25, 25, 2.5, 2),
        (2, 2022, "2022-10-12", 10, 1, 28, 28, 2.8, 1),
    )
    weights = pd.Series({"2022-10-10": 0.5, "2022-10-12": 1.0})
    result = net_shares(rows, weights).set_index(["team_id", "goalie_id"])["weight"].to_dict()
    assert result == pytest.approx({(10, 1): 0.5 * 0.75 + 1.0, (10, 2): 0.5 * 0.25, (20, 3): 0.5})


def test_net_shares_of_nothing_are_empty() -> None:
    assert net_shares(appearances(), pd.Series(dtype=float)).empty


RATINGS = GoalieRatings({1: 0.004, 2: -0.004}, goals_per_shot=0.1)


def test_absorbed_goaltending_by_hand() -> None:
    teams = team_goaltending(
        shares((10, 1, 1.375), (10, 2, 0.125)),
        shares((10, 1, 2.0)),
        RATINGS,
        goals_share=0.5,
        previous_goals_share=1.0,
        prior_weight=1.5,
        prior_keep=0.5,
    )
    # This season: 1.375 x 0.004 - 0.125 x 0.004 = 0.005 over 1.5 games; last season's mix averaged 0.004.
    assert teams[10].absorbed == pytest.approx((0.5 * 0.005 + 1.5 * 0.5 * 1.0 * 0.004) / (1.5 + 1.5))
    assert teams[10].expected == pytest.approx(0.005 / 1.5)


def test_before_a_teams_first_game_only_the_prior_speaks() -> None:
    teams = team_goaltending(
        shares(), shares((10, 1, 2.0), (10, 2, 2.0), (20, 1, 3.0)), RATINGS,
        goals_share=0.5, previous_goals_share=0.8, prior_weight=20.0, prior_keep=0.5,
    )
    assert teams[10] == TeamGoaltending(0.0, 0.0)  # its two goalies cancel
    assert teams[20].absorbed == pytest.approx(0.5 * 0.8 * 0.004)
    assert teams[20].expected == pytest.approx(0.004)  # the best guess is last season's goalie


def test_with_goals_only_ratings_and_no_prior_the_rating_absorbs_the_whole_mix() -> None:
    teams = team_goaltending(
        shares((10, 1, 3.0), (10, 2, 1.0)), shares(), RATINGS,
        goals_share=1.0, previous_goals_share=1.0, prior_weight=0.0, prior_keep=0.5,
    )
    assert teams[10].absorbed == pytest.approx(teams[10].expected) == pytest.approx(0.002)


def test_goalie_edge_is_the_share_of_expected_goals_removed() -> None:
    team = TeamGoaltending(absorbed=0.002, expected=0.003)
    assert goalie_edge(0.006, team, goals_per_shot=0.1) == pytest.approx(0.04)
    assert goalie_edge(-0.001, team, goals_per_shot=0.1) == pytest.approx(-0.03)
    assert goalie_edge(0.006, team, goals_per_shot=math.nan) == 0.0  # no rated shots yet


def announcements(*rows: tuple[int, str, str]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=["goalie_id", "status", "snapshot_ts"])


def test_a_confirmed_starter_beats_a_projection_and_the_latest_word_wins() -> None:
    rows = announcements(
        (1, "projected", "2024-10-08T14:00:00Z"),
        (2, "confirmed", "2024-10-08T16:00:00Z"),
        (3, "projected", "2024-10-08T18:00:00Z"),
    )
    assert pregame_starter(rows) == (2, "confirmed")
    assert pregame_starter(rows[rows["status"] == "projected"]) == (3, "projected")
    assert pregame_starter(announcements()) is None


# --- Likely starters ------------------------------------------------------------------------------


def test_start_odds_blend_this_season_with_last_by_the_priors_weight() -> None:
    current = pd.DataFrame({"team_id": [1, 1], "goalie_id": [11, 12], "weight": [6.0, 2.0]})
    previous = pd.DataFrame({"team_id": [1, 1, 2], "goalie_id": [11, 13, 21], "weight": [30.0, 10.0, 5.0]})
    odds = start_odds(current, previous, prior_weight=4.0)
    # Team 1: 6 + 4 x 0.75 = 9 for goalie 11, 2 for 12, 4 x 0.25 = 1 for 13; 12 in all.
    assert odds[1] == pytest.approx({11: 0.75, 12: 2 / 12, 13: 1 / 12})
    assert odds[2] == pytest.approx({21: 1.0})  # only last season's word
    assert start_odds(current, previous.iloc[0:0], prior_weight=4.0)[1] == pytest.approx({11: 0.75, 12: 0.25})


def likely(*args: object) -> tuple[list[int], dict[int, float]]:
    """likely_starters' goalies in order, and their chances."""
    odds = likely_starters(*args)  # type: ignore[arg-type]
    return [goalie for goalie, _ in odds], dict(odds)


def test_likely_starters_by_hand() -> None:
    usual = {11: 0.6, 12: 0.3, 13: 0.1}
    # A normal night: the two likeliest, renormalized: 0.6 / 0.9 and 0.3 / 0.9.
    order, chances = likely(usual, None, 0.2, 2)
    assert order == [11, 12] and chances == pytest.approx({11: 2 / 3, 12: 1 / 3})
    # The number one started last night: he starts again 30% of the time, the others share 70%:
    # 12 gets 0.7 x 0.3 / 0.4 = 0.525 and 13 gets 0.175; the top two are 12 and 11, over 0.825.
    order, chances = likely(usual, 11, 0.3, 2)
    assert order == [12, 11] and chances == pytest.approx({12: 0.525 / 0.825, 11: 0.3 / 0.825})
    assert likely(usual, 11, None, 2)[1] == pytest.approx({11: 2 / 3, 12: 1 / 3})  # no rate to go on yet
    assert likely(usual, 11, 0.3, 3)[1] == pytest.approx({12: 0.525, 11: 0.3, 13: 0.175})


def test_likely_starters_with_little_to_go_on() -> None:
    assert likely_starters({}, None, 0.2, 2) == ()
    assert likely_starters({11: 1.0}, 11, 0.2, 2) == ((11, 1.0),)  # nobody else has started for them
    assert likely({11: 1.0}, 99, 0.2, 2)[1] == pytest.approx({11: 0.8, 99: 0.2})  # a call-up started last night


def test_a_roster_keeps_the_teams_goalies_and_brings_in_new_ones() -> None:
    team_odds = {11: 0.66, 12: 0.34}  # last season: 11 started two games in three
    loads = {11: 0.66, 12: 0.34, 21: 0.63, 22: 0.37}
    # 11 has left and 21, another team's starter, has signed: he brings his share there, 63%.
    assert on_roster(team_odds, [21, 12], loads) == pytest.approx({21: 0.63 / 0.97, 12: 0.34 / 0.97})
    assert on_roster(team_odds, [11, 12], loads) == pytest.approx(team_odds)
    assert on_roster(team_odds, [99], loads) == {}  # nobody with a record: nothing to weigh


def test_workloads_are_each_goalies_biggest_share() -> None:
    assert workloads({1: {11: 0.6, 12: 0.4}, 2: {12: 0.9}}) == {11: 0.6, 12: 0.9}
