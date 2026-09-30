"""Phase 7 acceptance: standings and playoff brackets rebuilt from results match the league's.

For a finished season, the standings the season simulator builds from its regular-season results
(core.season with the NHL tiebreakers) are compared with NHL.com's final standings
(api-web.nhle.com/v1/standings/{the season's last standings date}): every team's record, and its
place in its division, its conference, the league and the wild-card race. The playoff bracket
seeded from them is compared with the playoff games played: the first-round pairings, the later
pairings given who won, which club had home ice in each series, and which games it hosted.

A playoff game id is YYYY03RSG: round R, series S within the round, game G of the series.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.season.simulate import has_home_ice
from core.season.standings import PlayoffSpec, Seeding, Standings, StandingsRules, TieError, rank
from sports.nhl.verify import Check

PLAYOFF_ENTRY = frozenset("xyzp")  # NHL.com clinch indicators of a playoff club ("e" is eliminated)
_RECORD = (
    ("games_played", "gamesPlayed"),
    ("wins", "wins"),
    ("losses", "losses"),
    ("ot_losses", "otLosses"),
    ("points", "points"),
    ("regulation_wins", "regulationWins"),
    ("regulation_ot_wins", "regulationPlusOtWins"),
    ("goals_for", "goalFor"),
    ("goals_against", "goalAgainst"),
)
_EXAMPLES = 3  # mismatches shown per failed check (display only)


@dataclass(frozen=True)
class PlayoffGame:
    game_id: int
    home: int  # league positions
    away: int
    home_won: bool

    @property
    def round(self) -> int:
        return self.game_id // 100 % 10

    @property
    def number(self) -> int:
        return self.game_id % 10


def check_season(
    season: int,
    standings: Standings,
    rules: StandingsRules,
    spec: PlayoffSpec,
    abbrevs: Sequence[str],
    official: Mapping[str, Any],
    playoff_games: Sequence[PlayoffGame],
) -> list[Check]:
    """Every Phase 7 acceptance check of one finished season. `abbrevs` follow the league's order."""
    league = standings.league
    rows = {row["teamAbbrev"]["default"]: row for row in official["standings"] if row["seasonId"] == season}
    positions = {abbrev: position for position, abbrev in enumerate(abbrevs)}
    missing = sorted(set(positions) ^ set(rows))
    if missing:
        return [Check(season, "teams vs NHL.com", False, f"not on both sides: {missing}", acceptance=True)]
    by_team = [rows[abbrev] for abbrev in abbrevs]
    checks = [
        _compare(season, "records vs NHL.com", abbrevs,
                 [tuple(int(getattr(standings.record, ours)[team]) for ours, _ in _RECORD) for team in range(len(abbrevs))],
                 [tuple(int(row[theirs]) for _, theirs in _RECORD) for row in by_team]),
        _compare(season, "alignment vs NHL.com", abbrevs,
                 [(league.conference[team], league.division[team]) for team in range(len(abbrevs))],
                 [(row["conferenceName"], row["divisionName"]) for row in by_team]),
    ]
    try:
        checks += _order_checks(season, standings, rules, abbrevs, by_team)
        seeding = spec.seed(standings, rules, None)
    except TieError as error:
        return [*checks, Check(season, "standings order", False, str(error), acceptance=True)]
    entered = {abbrev for abbrev, row in zip(abbrevs, by_team) if row.get("clinchIndicator") in PLAYOFF_ENTRY}
    seeded = {abbrevs[team] for team in seeding.bracket}
    checks.append(Check(season, "playoff clubs vs NHL.com", seeded == entered,
                        f"{len(seeded)} seeded, {len(entered)} clinched" + _differences(seeded, entered), acceptance=True))
    if playoff_games:
        checks += _bracket_checks(season, seeding, standings, rules, spec, abbrevs, playoff_games)
    return checks


def _order_checks(
    season: int, standings: Standings, rules: StandingsRules, abbrevs: Sequence[str], by_team: Sequence[Mapping[str, Any]]
) -> list[Check]:
    """Places in each division, conference, the league and the wild-card race."""
    league = standings.league
    groups: dict[str, list[tuple[list[int], str]]] = defaultdict(list)
    for conference in sorted(set(league.conference)):
        groups["conference order"].append((league.members(conference=conference), "conferenceSequence"))
        for division in sorted({league.division[t] for t in league.members(conference=conference)}):
            groups["division order"].append((league.members(conference=conference, division=division), "divisionSequence"))
        in_race = [t for t in league.members(conference=conference) if by_team[t]["wildcardSequence"] > 0]
        groups["wild-card order"].append((in_race, "wildcardSequence"))
    groups["league order"].append((league.members(), "leagueSequence"))
    checks = []
    for name, lists in groups.items():
        ours = [tuple(abbrevs[t] for t in rank(teams, standings, rules)) for teams, _ in lists]
        theirs = [tuple(abbrevs[t] for t in sorted(teams, key=lambda t: by_team[t][key])) for teams, key in lists]
        bad = [f"{' '.join(a)} vs {' '.join(b)}" for a, b in zip(ours, theirs) if a != b]
        detail = f"{len(lists) - len(bad)}/{len(lists)} agree" + ("; " + "; ".join(bad[:_EXAMPLES]) if bad else "")
        checks.append(Check(season, f"{name} vs NHL.com", not bad, detail, acceptance=True))
    return checks


def _bracket_checks(
    season: int,
    seeding: Seeding,
    standings: Standings,
    rules: StandingsRules,
    spec: PlayoffSpec,
    abbrevs: Sequence[str],
    games: Sequence[PlayoffGame],
) -> list[Check]:
    """Pairings and home ice, round by round, following the clubs that did win."""
    series: dict[tuple[int, frozenset[int]], list[PlayoffGame]] = defaultdict(list)
    for game in sorted(games, key=lambda g: g.game_id):
        series[game.round, frozenset((game.home, game.away))].append(game)
    rounds = sorted({round_number for round_number, _ in series})
    slots = list(zip(seeding.bracket, seeding.seed_rank))
    wrong_pairs, wrong_hosts, wrong_games, compared = [], [], [], 0
    for round_index, round_number in enumerate(rounds):
        played = {pair for number, pair in series if number == round_number}
        expected = {frozenset((a[0], b[0])) for a, b in zip(slots[0::2], slots[1::2])}
        if played != expected:
            wrong_pairs.append(f"round {round_number}: " + _differences(_named(expected, abbrevs), _named(played, abbrevs)))
            break
        advancing = []
        for first, second in zip(slots[0::2], slots[1::2]):
            first_hosts = has_home_ice(first, second, round_index, standings, rules, spec, None)
            host, visitor = (first, second) if first_hosts else (second, first)
            meetings =series[round_number, frozenset((first[0], second[0]))]
            compared += 1
            if meetings[0].home != host[0]:
                wrong_hosts.append(f"{abbrevs[meetings[0].home]} hosted game 1 against {abbrevs[visitor[0]]}")
            wrong_games += [g.game_id for g in meetings if (g.home == host[0]) != (g.number in spec.home_games)]
            wins = sum((g.home == host[0]) == g.home_won for g in meetings)
            advancing.append(host if wins > len(meetings) - wins else visitor)
        slots = advancing
    return [
        Check(season, "playoff pairings", not wrong_pairs,
              "; ".join(wrong_pairs) or f"{len(rounds)} rounds as seeded", acceptance=True),
        Check(season, "playoff home ice", not wrong_hosts, f"{compared - len(wrong_hosts)}/{compared} series"
              + ("; " + "; ".join(wrong_hosts[:_EXAMPLES]) if wrong_hosts else ""), acceptance=True),
        Check(season, "games hosted by home ice", not wrong_games,
              f"{sum(len(g) for g in series.values()) - len(wrong_games)} of {sum(len(g) for g in series.values())} games"
              + (f", e.g. {wrong_games[:_EXAMPLES]}" if wrong_games else ""), acceptance=False),
    ]


def _compare(season: int, name: str, abbrevs: Sequence[str], ours: Sequence[Any], theirs: Sequence[Any]) -> Check:
    bad = [f"{abbrev} {a} vs {b}" for abbrev, a, b in zip(abbrevs, ours, theirs) if a != b]
    detail = f"{len(abbrevs) - len(bad)}/{len(abbrevs)} teams agree" + ("; " + "; ".join(bad[:_EXAMPLES]) if bad else "")
    return Check(season, name, not bad, detail, acceptance=True)


def _named(pairs: set[frozenset[int]], abbrevs: Sequence[str]) -> set[str]:
    return {"-".join(sorted(abbrevs[team] for team in pair)) for pair in pairs}


def _differences(ours: set[Any], theirs: set[Any]) -> str:
    extra, missing = sorted(map(str, ours - theirs)), sorted(map(str, theirs - ours))
    return (f"; ours only {extra}" if extra else "") + (f"; theirs only {missing}" if missing else "")
