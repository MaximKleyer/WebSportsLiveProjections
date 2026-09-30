"""NHL tiebreakers and playoff format (sports/nhl/tiebreakers.py), each step on a season built by hand."""

import numpy as np
import pytest

from core.game_model.derived import OVERTIME, REGULATION, SHOOTOUT
from core.season.standings import League, Schedule, Standings, TieError, rank, tally
from sports.nhl import tiebreakers

RULES = tiebreakers.standings_rules(points_win=2, points_otl=1)
REG, OT, SO = REGULATION, OVERTIME, SHOOTOUT
A, B, C, X = 0, 1, 2, 3  # games against X shape a record without adding head-to-head games


def season(*games: tuple[int, int, int, int, int], teams: int = 4) -> Standings:
    """Standings of (home, away, home goals, away goals, end) games, in the order played."""
    home, away, home_goals, away_goals, end = (np.array(column, dtype=np.int64) for column in zip(*games))
    league = League(tuple(range(1, teams + 1)), ("Eastern",) * teams, ("Atlantic",) * teams)
    return Standings(league, Schedule(home, away), home_goals, away_goals, end, RULES)


def test_step_1_fewer_games_played() -> None:
    standings = season((A, X, 3, 1, REG), (B, X, 3, 1, REG), (X, B, 3, 1, REG))  # 2 points each; B played twice
    assert rank([B, A], standings, RULES) == [A, B]


def test_step_2_regulation_wins() -> None:
    standings = season((A, X, 3, 1, REG), (X, A, 3, 2, OT), (B, X, 3, 2, OT), (X, B, 3, 2, OT))  # 3 points each
    assert standings.record.regulation_wins[[A, B]].tolist() == [1, 0]
    assert rank([B, A], standings, RULES) == [A, B]


def test_step_3_wins_other_than_by_shootout() -> None:
    standings = season((A, X, 3, 2, OT), (X, A, 3, 2, OT), (B, X, 3, 2, SO), (X, B, 3, 2, SO))  # 3 points, no RW
    assert standings.record.regulation_ot_wins[[A, B]].tolist() == [1, 0]
    assert rank([B, A], standings, RULES) == [A, B]


def test_step_4_total_wins() -> None:
    # A: a shootout win and a regulation loss; B: two overtime losses. 2 points each, no RW or ROW.
    standings = season((A, X, 3, 2, SO), (X, A, 3, 1, REG), (X, B, 3, 2, OT), (X, B, 3, 2, SO))
    assert rank([B, A], standings, RULES) == [A, B]


# A and B split everything but one game each against X, and meet three times, twice in A's city.
# All three meetings count: A 4 points to B's 2. Without the odd game, the first in A's city
# (which A won), they are 2-2, and B's goal differential (+4 against -3) decides.
ODD_GAME_SEASON = (
    (A, B, 3, 2, REG),
    (B, A, 3, 2, REG),
    (A, B, 3, 2, REG),
    (X, A, 5, 1, REG),
    (B, X, 6, 1, REG),
)


def test_step_5_leaves_out_the_odd_game() -> None:
    standings = season(*ODD_GAME_SEASON)
    assert standings.record.points[[A, B]].tolist() == [4, 4]
    assert standings.record.regulation_wins[[A, B]].tolist() == [2, 2]
    assert tiebreakers.counted_games(standings, A, B).tolist() == [1, 2]
    assert rank([A, B], standings, RULES) == [B, A]


def test_the_odd_game_is_the_first_one_in_the_city_that_hosted_more() -> None:
    standings = season((B, A, 3, 2, REG), (A, B, 3, 2, REG), (A, B, 2, 3, REG))
    assert tiebreakers.counted_games(standings, A, B).tolist() == [0, 2]  # the first game, in B's city, counts
    assert tiebreakers.counted_games(standings, B, A).tolist() == [0, 2]


def three_way_season() -> Standings:
    """A, B and C meet four times each, two at home. A beats B four times and splits with C; B beats C
    three times out of four. Games against X level their records: 12 points, 6 regulation wins each.
    Among the three: A 12 of 16 points, B 6 and C 6. B beat C head to head, but C's big wins over X
    give it the better goal differential."""
    games = []
    for first, second, first_wins in ((A, B, 4), (A, C, 2), (B, C, 3)):
        for game in range(4):
            home, away = (first, second) if game % 2 == 0 else (second, first)
            first_won = game < first_wins
            won_at_home = first_won == (home == first)
            games.append((home, away, 3, 2, REG) if won_at_home else (home, away, 2, 3, REG))
    games += [(X, A, 2, 1, REG)] * 3 + [(B, X, 2, 1, REG)] * 3 + [(C, X, 9, 0, REG)] * 3
    return season(*games)


def test_step_5_with_more_than_two_clubs_uses_the_share_of_points() -> None:
    standings = three_way_season()
    assert standings.record.points[[A, B, C]].tolist() == [12, 12, 12]
    assert standings.record.regulation_wins[[A, B, C]].tolist() == [6, 6, 6]
    shares = tiebreakers.head_to_head([A, B, C], standings)
    assert [float(share) for share in shares] == [0.75, 0.375, 0.375]


def test_clubs_still_level_after_step_5_go_on_to_step_6() -> None:
    """B and C have the same share among all three, so goal differential decides between them, not
    their own head-to-head games (which B won three to one)."""
    standings = three_way_season()
    assert rank([B, C, A], standings, RULES) == [A, C, B]
    assert rank([B, C], standings, RULES) == [B, C]  # just the two: their own games decide


def test_steps_6_and_7_goal_differential_then_goals_for() -> None:
    # A and B never meet, so step 5 separates nobody.
    by_differential = season((A, X, 5, 1, REG), (X, A, 2, 1, REG), (B, X, 2, 1, REG), (X, B, 2, 1, REG))
    assert rank([B, A], by_differential, RULES) == [A, B]
    by_goals = season((A, X, 5, 4, REG), (X, A, 3, 2, REG), (B, X, 2, 1, REG), (X, B, 2, 1, REG))
    assert rank([B, A], by_goals, RULES) == [A, B]


def test_clubs_level_after_every_step_need_a_draw() -> None:
    standings = season((A, X, 2, 1, REG), (B, X, 2, 1, REG))
    with pytest.raises(TieError):
        rank([A, B], standings, RULES)


def test_a_shootout_win_counts_as_one_goal() -> None:
    standings = season((A, X, 3, 2, SO))  # 2-2 after overtime; the official final score is 3-2
    assert standings.record.goals_for[A] == 3 and standings.record.goals_against[A] == 2


# --- Playoff format ---------------------------------------------------------------------------

# Two conferences of two five-team divisions, every club on different points.
ALIGNMENT = [("Eastern", "Atlantic")] * 5 + [("Eastern", "Metropolitan")] * 5 + [("Western", "Central")] * 5 + [
    ("Western", "Pacific")] * 5
POINTS = [110, 100, 95, 94, 70, 105, 98, 91, 85, 80, 90, 88, 87, 86, 84, 120, 60, 59, 58, 57]


def points_only(points: list[int]) -> Standings:
    teams = len(points)
    league = League(tuple(range(100, 100 + teams)), tuple(c for c, _ in ALIGNMENT), tuple(d for _, d in ALIGNMENT))
    empty = Schedule([], [])
    none = np.array([], dtype=np.int64)
    record = tally(empty, none, none, none, teams, RULES)
    record = type(record)(**{**record.__dict__, "points": np.array(points)})
    return Standings(league, empty, none, none, none, RULES, record)


FORMAT = tiebreakers.playoff_format(3, 2, 7, (1, 2, 5, 7), 2)


def test_top_three_in_each_division_and_two_wild_cards_per_conference() -> None:
    seeding = FORMAT.seed(points_only(POINTS), RULES, None)
    # East: Atlantic 0 1 2, Metropolitan 5 6 7; wild cards 3 (94) and 8 (85), ahead of 9 (80) and 4 (70).
    # The Atlantic winner (110) has the better record of the two division winners: it meets the lesser wild card.
    # West: the Central's fourth and fifth (86, 84) are both wild cards; the Pacific's second (60) is in.
    assert seeding.bracket == (0, 8, 1, 2, 5, 3, 6, 7, 15, 14, 16, 17, 10, 13, 11, 12)
    assert seeding.seed_rank == (1, 4, 2, 3) * 4


def test_titles() -> None:
    seeding = FORMAT.seed(points_only(POINTS), RULES, None)
    assert seeding.titles == {
        tiebreakers.DIVISION_TITLE: (0, 5, 15, 10),
        tiebreakers.BEST_IN_CONFERENCE: (0, 15),
        tiebreakers.PRESIDENTS_TROPHY: (15,),
    }


def test_the_format_must_be_the_nhls() -> None:
    with pytest.raises(ValueError):
        tiebreakers.playoff_format(3, 3, 7, (1, 2, 5, 7), 2)
    with pytest.raises(ValueError):
        tiebreakers.playoff_format(4, 2, 7, (1, 2, 5, 7), 2)
    with pytest.raises(ValueError):
        tiebreakers.playoff_format(3, 2, 7, (1, 2, 5, 8), 2)
