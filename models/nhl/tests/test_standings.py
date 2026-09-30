"""core.season.standings: totals from results, and the tiebreak cascade."""

import numpy as np
import pytest

from core.game_model.derived import OVERTIME, REGULATION, SHOOTOUT
from core.season.standings import (
    UNPLAYED,
    League,
    Schedule,
    Standings,
    StandingsRules,
    TieError,
    leader,
    rank,
    tally,
)

RULES = StandingsRules(points_win=2, points_otl=1)
A, B, C = 0, 1, 2
LEAGUE = League((10, 20, 30), ("East",) * 3, ("North",) * 3)
# A beats B 3-2 in regulation; C beats B 3-2 in overtime; C beats A 4-3 in a shootout; A-C unplayed.
SCHEDULE = Schedule(home=[A, B, C, A], away=[B, C, A, C])
HOME_GOALS = np.array([3, 2, 4, 0])
AWAY_GOALS = np.array([2, 3, 3, 0])
END = np.array([REGULATION, OVERTIME, SHOOTOUT, UNPLAYED])


def test_tally_by_hand() -> None:
    record = tally(SCHEDULE, HOME_GOALS, AWAY_GOALS, END, 3, RULES)
    assert record.games_played.tolist() == [2, 2, 2]
    assert record.wins.tolist() == [1, 0, 2]
    assert record.losses.tolist() == [0, 1, 0]
    assert record.ot_losses.tolist() == [1, 1, 0]
    assert record.regulation_wins.tolist() == [1, 0, 0]
    assert record.regulation_ot_wins.tolist() == [1, 0, 1]  # C's shootout win is not a ROW
    assert record.goals_for.tolist() == [6, 4, 7]
    assert record.goals_against.tolist() == [6, 6, 5]
    assert record.points.tolist() == [3, 1, 4]
    # Two points a game, plus one for each of the two games that went past regulation.
    assert record.points.sum() == 2 * 3 + 2


def test_tally_runs_over_many_seasons_at_once() -> None:
    seasons = np.stack([END, np.array([REGULATION, REGULATION, OVERTIME, REGULATION])])
    record = tally(SCHEDULE, np.stack([HOME_GOALS, [3, 2, 4, 5]]), np.stack([AWAY_GOALS, [2, 3, 3, 1]]), seasons, 3, RULES)
    assert record.points.shape == (2, 3)
    assert record.season(0).points.tolist() == [3, 1, 4]
    second = tally(SCHEDULE, np.array([3, 2, 4, 5]), np.array([2, 3, 3, 1]), seasons[1], 3, RULES)
    assert record.season(1).points.tolist() == second.points.tolist() == [5, 0, 4]


def test_each_game_gives_points_to_its_winner_and_to_a_late_loser() -> None:
    standings = Standings(LEAGUE, SCHEDULE, HOME_GOALS, AWAY_GOALS, END, RULES)
    home, away = standings.game_points
    assert home.tolist() == [2, 1, 2, 0]
    assert away.tolist() == [0, 2, 1, 0]
    assert standings.played_between(A, C).tolist() == [2]  # game 3 has no result


def test_schedule_lists_the_games_between_two_teams_in_order() -> None:
    assert SCHEDULE.between(C, A).tolist() == [2, 3]
    assert SCHEDULE.between(A, B).tolist() == [0]
    with pytest.raises(ValueError):
        Schedule(home=[A], away=[A])


def standings_with(points: list[int]) -> Standings:
    """Three teams whose only difference is their points (no games)."""
    record = tally(Schedule([], []), np.array([]), np.array([]), np.array([], dtype=int), 3, RULES)
    record = type(record)(**{**record.__dict__, "points": np.array(points)})
    return Standings(LEAGUE, Schedule([], []), np.array([]), np.array([]), np.array([], dtype=int), RULES, record)


def test_clubs_are_ranked_by_points_first() -> None:
    assert rank([A, B, C], standings_with([3, 7, 5]), RULES) == [B, C, A]


def test_a_tiebreaker_applies_only_to_the_clubs_still_level() -> None:
    """Four clubs level on points. The first tiebreaker favours the lowest-numbered club among the
    clubs it compares, and puts A alone on top. B, C and D, still level, go on to the second
    tiebreaker (D first), then B and C to the third (C first). Sending B, C and D back to the
    first tiebreaker would have put B second."""
    d = 3
    league = League((1, 2, 3, 4), ("E",) * 4, ("N",) * 4)
    empty = Schedule([], [])
    record = tally(empty, np.array([]), np.array([]), np.array([], dtype=int), 4, RULES)
    standings = Standings(league, empty, np.array([]), np.array([]), np.array([], dtype=int), RULES, record)
    compared = []

    def lowest_first(group: list[int], _: Standings) -> list[bool]:
        compared.append(sorted(group))
        return [team == min(group) for team in group]

    def d_first(group: list[int], _: Standings) -> list[bool]:
        return [team == d for team in group]

    def c_first(group: list[int], _: Standings) -> list[bool]:
        return [team == C for team in group]

    rules = StandingsRules(2, 1, (lowest_first, d_first, c_first))
    assert rank([d, C, B, A], standings, rules) == [A, d, C, B]
    assert compared == [[A, B, C, d]]
    # Which clubs are compared matters: without A, the first tiebreaker puts B on top.
    assert rank([d, C, B], standings, rules) == [B, d, C]


def test_clubs_level_on_everything_are_drawn_or_refused() -> None:
    standings = standings_with([4, 4, 1])
    with pytest.raises(TieError):
        rank([A, B, C], standings, RULES)
    assert rank([A, B, C], standings, RULES, draw=lambda tied: sorted(tied, reverse=True)) == [B, A, C]


def test_league_members() -> None:
    league = League((5, 6, 7, 8), ("E", "E", "W", "W"), ("N", "S", "P", "P"))
    assert league.members(conference="W") == [2, 3]
    assert league.members(conference="E", division="S") == [1]
    assert league.position(7) == 2
    with pytest.raises(ValueError):
        League((1, 1), ("E", "E"), ("N", "N"))


def test_the_leader_is_the_first_club_by_rank() -> None:
    standings = standings_with([5, 7, 7])
    assert leader([A, B, C], standings, RULES, draw=lambda tied: sorted(tied, reverse=True)) == C
    assert leader([A, B], standings, RULES) == B  # nobody level with B: no tiebreaker, no draw needed


def test_a_forfeited_overtime_loss_is_a_loss_without_a_point() -> None:
    """Game 1 (C beats B in overtime) with B's point forfeited: B has lost twice in regulation."""
    forfeit = np.array([False, True, False, False])
    record = tally(SCHEDULE, HOME_GOALS, AWAY_GOALS, END, 3, RULES, forfeit)
    assert record.losses.tolist() == [0, 2, 0]
    assert record.ot_losses.tolist() == [1, 0, 0]
    assert record.points.tolist() == [3, 0, 4]
    assert record.regulation_ot_wins.tolist() == [1, 0, 1]  # C's win is still an overtime win
    standings = Standings(LEAGUE, SCHEDULE, HOME_GOALS, AWAY_GOALS, END, RULES, forfeit=forfeit)
    assert standings.record.points.tolist() == [3, 0, 4]
    assert standings.game_points[0].tolist() == [2, 0, 2, 0]
