"""NHL standings tiebreakers and playoff format, as the league states them.

Sources, read on 2026-09-30:
  Tie-breaking procedure  https://www.nhl.com/info/standings-info/tie-breaking-procedure
  Playoff format          https://www.nhl.com/info/standings-info/playoff-format
  2019-20 procedure       https://media.nhl.com/site/asset/public/ext/2019-20/Start%20of%20Season/2019-20_TiebreakingProcedure.pdf
                          (the league's fuller wording of the same steps, less the first)

Points are 2 for a win and 1 for a loss in overtime or a shootout, except that a club that pulls
its goalie in overtime and concedes into the empty net forfeits that point (Rule 84, on
overtime). `nhl standings --check` found the one such game since 2021-22: NHL.com's standings
count Minnesota's empty-net overtime loss to Vegas on 2024-03-30 as a regulation loss. The
adapter marks such games and the standings count them the same way.

Standings. Clubs are ranked by points. "If two or more clubs are tied in points during the
regular season, the standing of the clubs is determined in the following order":
  1. the fewer games played ("i.e., superior points percentage");
  2. regulation wins (RW);
  3. wins other than by shootout (ROW);
  4. total wins (W);
  5. points earned in games against each other. For clubs that did not play each other an even
     number of times, "the first game played in the city that has the extra game (the 'odd
     game') shall not be included"; with more than two clubs tied, "the percentage of available
     points earned in games among each other" decides;
  6. goal differential over the season, and
  7. goals for over the season, where "a victory in a shootout counts as one goal for".
CLAUDE.md sums this up as "points %, then regulation wins, ...". NHL.com ranks by points and
separates clubs level on points by games played, which is the same once every club has played
its full schedule. During a season it is not: NHL.com's standings of 2025-12-01 and 2026-01-15
put clubs with more points above clubs with a better points percentage, and this follows them.

Each step applies only among the clubs still level after the steps before it: the 2019-20
document words every step as applying "among two or more Clubs having equal priority under"
the earlier ones. So a step that separates some of the clubs sends the rest on to the next step,
never back to the first. That matters only for step 5, where the clubs still level decide which
games count.

Playoffs. "16 teams will qualify": "the top three teams in each division", then in each
conference "the next two highest-placed finishers ... regardless of division" (the wild cards).
"The division winner with the best record in each conference will be matched against the
wild-card team with the lesser record"; "the wild card team with the better record will play
the other division winner"; "the teams finishing second and third in each division will meet".
First-round winners within each bracket meet in the second round, the two bracket winners in
the conference final, and the conference winners in the Stanley Cup Final. "Each of the four
rounds is a best-of-7."

Home ice. "Through the first two rounds [it] goes to the team that placed higher in the
regular-season standings": a division's top three place above the wild cards (Ottawa, second in
the Atlantic with 98 points, hosted the wild-card Rangers, who had 102, in the 2017 second
round). "In the Conference Finals and Stanley Cup Final, home-ice advantage goes to the team that
had the better regular-season record". The club with home ice hosts games 1, 2, 5 and 7
(`playoffs.home_games`), which NHL.com's format page does not say; `nhl standings --check`
confirms it for every series played since 2021-22.
"""

import itertools
from collections.abc import Sequence
from fractions import Fraction
from functools import partial

import numpy as np

from core.season.standings import Draw, PlayoffSpec, Seeding, Standings, StandingsRules, leader, rank

DIVISIONS_PER_CONFERENCE = 2  # the bracket below is built for two divisions a conference
DIVISION_TITLE, BEST_IN_CONFERENCE, PRESIDENTS_TROPHY = "division_title", "best_in_conference", "presidents_trophy"


def fewer_games_played(group: Sequence[int], standings: Standings) -> list[int]:
    """Step 1: the fewer games played, i.e. the better points percentage among clubs level on points."""
    return [-int(standings.record.games_played[team]) for team in group]


def regulation_wins(group: Sequence[int], standings: Standings) -> list[int]:
    """Step 2: RW."""
    return [int(standings.record.regulation_wins[team]) for team in group]


def regulation_and_overtime_wins(group: Sequence[int], standings: Standings) -> list[int]:
    """Step 3: ROW, every win but a shootout win."""
    return [int(standings.record.regulation_ot_wins[team]) for team in group]


def wins(group: Sequence[int], standings: Standings) -> list[int]:
    """Step 4: W, won in any manner."""
    return [int(standings.record.wins[team]) for team in group]


def head_to_head(group: Sequence[int], standings: Standings) -> list[Fraction]:
    """Step 5: the share of the points available in games among the tied clubs that each earned.

    Odd games are left out (`counted_games`). For two clubs that is the step's "greater number
    of points": they played the same games. A club with no counted game against the others has
    no percentage, and then the step separates nobody (possible only early in a season: every
    club meets every other at least twice).
    """
    home_points, away_points = standings.game_points
    earned = dict.fromkeys(group, 0)
    available = dict.fromkeys(group, 0)
    for a, b in itertools.combinations(group, 2):
        for game in counted_games(standings, a, b).tolist():
            home, away = int(standings.schedule.home[game]), int(standings.schedule.away[game])
            earned[home] += int(home_points[game])
            earned[away] += int(away_points[game])
            available[a] += standings.rules.points_win
            available[b] += standings.rules.points_win
    if not all(available.values()):
        return [Fraction(0)] * len(group)
    return [Fraction(earned[team], available[team]) for team in group]


def counted_games(standings: Standings, a: int, b: int) -> np.ndarray:
    """The played games between a and b that count for step 5, in order.

    When they met an odd number of times, the first game in the city that hosted more of them
    does not count. A neutral-site game belongs to the city of the club listed at home.
    """
    games = standings.played_between(a, b)
    if len(games) % 2 == 0:
        return games
    hosts = standings.schedule.home[games]
    extra = a if (hosts == a).sum() > (hosts == b).sum() else b
    return np.delete(games, np.flatnonzero(hosts == extra)[0])


def goal_differential(group: Sequence[int], standings: Standings) -> list[int]:
    """Step 6: DIFF, with a shootout win counting as one goal."""
    return [int(standings.record.goals_for[team] - standings.record.goals_against[team]) for team in group]


def goals_for(group: Sequence[int], standings: Standings) -> list[int]:
    """Step 7: GF, likewise."""
    return [int(standings.record.goals_for[team]) for team in group]


TIEBREAKERS = (
    fewer_games_played,
    regulation_wins,
    regulation_and_overtime_wins,
    wins,
    head_to_head,
    goal_differential,
    goals_for,
)


def standings_rules(points_win: int, points_otl: int) -> StandingsRules:
    return StandingsRules(points_win, points_otl, TIEBREAKERS)


def playoff_format(
    division_qualifiers: int, wildcards: int, best_of: int, home_games: Sequence[int], seeded_rounds: int
) -> PlayoffSpec:
    if wildcards != DIVISIONS_PER_CONFERENCE:
        raise ValueError(f"the NHL bracket pairs each division winner with one of {DIVISIONS_PER_CONFERENCE} wild cards")
    if division_qualifiers != 3:
        raise ValueError("the NHL bracket pairs each division's second and third clubs")
    if len(set(home_games)) != len(home_games) or not all(1 <= game <= best_of for game in home_games):
        raise ValueError(f"home games {home_games} are not games of a best-of-{best_of} series")
    return PlayoffSpec(
        seed=partial(seed_playoffs, division_qualifiers=division_qualifiers, wildcards=wildcards),
        best_of=best_of,
        home_games=tuple(home_games),
        seeded_rounds=seeded_rounds,
    )


def seed_playoffs(
    standings: Standings, rules: StandingsRules, draw: Draw | None, *, division_qualifiers: int, wildcards: int
) -> Seeding:
    """The NHL bracket: per conference (in alphabetical order, Eastern first), the division winner
    with the better record, the lesser wild card, and that division's second and third; then the
    other division winner, the better wild card, and its division's second and third.

    Seed ranks: a division's first three are 1, 2, 3 and the wild cards 4, so a division club
    always has home ice over a wild card in the first two rounds. Titles: each division's winner,
    each conference's best record, and the league's (the Presidents' Trophy).
    """
    league = standings.league
    bracket: list[int] = []
    seed_rank: list[int] = []
    division_winners: list[int] = []
    conference_best: list[int] = []
    for conference in sorted(set(league.conference)):
        members = league.members(conference=conference)
        divisions = sorted({league.division[team] for team in members})
        if len(divisions) != DIVISIONS_PER_CONFERENCE:
            raise ValueError(f"{conference} has divisions {divisions}; the NHL format needs two")
        top = {}
        for division in divisions:
            ranked = rank(league.members(conference=conference, division=division), standings, rules, draw)
            if len(ranked) < division_qualifiers:
                raise ValueError(f"{division} has {len(ranked)} teams, fewer than {division_qualifiers} qualifiers")
            top[division] = ranked[:division_qualifiers]
        placed = {team for teams in top.values() for team in teams}
        wild = rank([team for team in members if team not in placed], standings, rules, draw)[:wildcards]
        if len(wild) < wildcards:
            raise ValueError(f"{conference} has too few teams for {wildcards} wild cards")
        winners = rank([top[division][0] for division in divisions], standings, rules, draw)
        for winner, wild_card in zip(winners, reversed(wild)):  # the better winner meets the lesser wild card
            first, second, third = top[league.division[winner]]
            bracket += [first, wild_card, second, third]
            seed_rank += [1, division_qualifiers + 1, 2, 3]
        division_winners += winners
        conference_best.append(leader(members, standings, rules, draw))
    titles = {
        DIVISION_TITLE: tuple(division_winners),
        BEST_IN_CONFERENCE: tuple(conference_best),
        PRESIDENTS_TROPHY: (leader(league.members(), standings, rules, draw),),
    }
    return Seeding(tuple(bracket), tuple(seed_rank), titles)
