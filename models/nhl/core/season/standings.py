"""Standings: records and points from results, and ranking by the sport's tiebreakers.

A season is a League (its teams and how they are aligned) and a Schedule (its regular-season
games, in the order they are played). `Standings` holds one season's results, played or
simulated, and every team's totals.

`rank` orders clubs by points, then by the sport's tiebreakers (StandingsRules.tiebreakers, from
sports/<sport>/tiebreakers.py). Each criterion is applied only among the clubs still level after
the criteria before it; clubs it separates are never compared by a later one, and the clubs it
leaves level go on to the next. The playoff format (PlayoffSpec) is the sport's too: it seeds a
bracket from the standings, which the season simulator plays out.
"""

import itertools
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import Any

import numpy as np

from core.game_model.derived import REGULATION, SHOOTOUT

UNPLAYED = -1  # the end type of a game that has no result

Draw = Callable[[list[int]], list[int]]  # orders clubs level on every tiebreaker (a random draw in simulations)


class TieError(RuntimeError):
    """Clubs are level on every tiebreaker and nothing was given to draw between them."""


@dataclass(frozen=True)
class League:
    """A season's teams and alignment. Everything else indexes teams by position here."""

    teams: tuple[int, ...]  # team ids
    conference: tuple[str, ...]
    division: tuple[str, ...]

    def __post_init__(self) -> None:
        if not len(self.teams) == len(self.conference) == len(self.division):
            raise ValueError("one conference and one division per team")
        if len(set(self.teams)) != len(self.teams):
            raise ValueError("a team is listed twice")

    def position(self, team_id: int) -> int:
        return self.teams.index(team_id)

    def members(self, *, conference: str | None = None, division: str | None = None) -> list[int]:
        """Positions of the teams in a conference and/or division (every team if neither is given)."""
        return [
            team for team in range(len(self.teams))
            if conference in (None, self.conference[team]) and division in (None, self.division[team])
        ]


class Schedule:
    """A regular season's games in the order they are played. Teams are League positions."""

    def __init__(self, home: Sequence[int], away: Sequence[int]) -> None:
        self.home = np.array(home, dtype=np.int64)
        self.away = np.array(away, dtype=np.int64)
        if self.home.shape != self.away.shape or self.home.ndim != 1:
            raise ValueError("one home and one away team per game")
        if (self.home == self.away).any():
            raise ValueError("a team cannot play itself")
        self.home.flags.writeable = self.away.flags.writeable = False
        pairs: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
        for game, (home_team, away_team) in enumerate(zip(self.home.tolist(), self.away.tolist())):
            pairs[min(home_team, away_team), max(home_team, away_team)].append(game)
        self._pairs = {pair: np.array(games, dtype=np.int64) for pair, games in pairs.items()}

    def __len__(self) -> int:
        return len(self.home)

    def between(self, a: int, b: int) -> np.ndarray:
        """Indices of the games between teams a and b, in the order they are played."""
        return self._pairs.get((min(a, b), max(a, b)), np.empty(0, dtype=np.int64))


@dataclass(frozen=True)
class StandingsRules:
    points_win: int
    points_otl: int  # overtime or shootout loss
    # The sport's tiebreakers in order: each maps (tied clubs, standings) to one comparable value
    # per club, higher placing first.
    tiebreakers: tuple[Callable[[Sequence[int], "Standings"], Sequence[Any]], ...] = ()


@dataclass(frozen=True)
class Record:
    """Each team's regular-season totals. The last axis runs over teams (League positions); a
    leading axis, if there is one, over simulated seasons."""

    games_played: np.ndarray
    wins: np.ndarray
    losses: np.ndarray  # in regulation
    ot_losses: np.ndarray  # in overtime or a shootout
    regulation_wins: np.ndarray
    regulation_ot_wins: np.ndarray  # every win but a shootout win
    goals_for: np.ndarray  # final scores: a shootout winner is credited with one goal
    goals_against: np.ndarray
    points: np.ndarray

    def season(self, index: int) -> "Record":
        """One simulated season's totals."""
        return Record(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


def tally(
    schedule: Schedule,
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    end: np.ndarray,
    n_teams: int,
    rules: StandingsRules,
    forfeit: np.ndarray | None = None,
) -> Record:
    """Every team's totals. The game arrays may carry a leading axis of seasons; games whose end
    is UNPLAYED do not count.

    `forfeit` marks games past regulation whose loser gets nothing for it: a loss like one in
    regulation (the NHL's rule for a club that pulls its goalie in overtime and concedes into the
    empty net). The winner's win still counts as won in overtime.
    """
    end = np.asarray(end)
    lead = end.shape[:-1]
    seasons = int(np.prod(lead, dtype=np.int64))
    played = end != UNPLAYED
    home_goals = np.where(played, home_goals, 0)
    away_goals = np.where(played, away_goals, 0)
    home_won, away_won = played & (home_goals > away_goals), played & (away_goals > home_goals)
    late = played & (end != REGULATION) & ~_flags(forfeit, end.shape)
    offsets = (np.arange(seasons) * n_teams)[:, None]
    at_home = (offsets + schedule.home).ravel()
    on_road = (offsets + schedule.away).ravel()

    def total(home: np.ndarray, away: np.ndarray) -> np.ndarray:
        counts = (np.bincount(at_home, weights=np.ravel(home), minlength=seasons * n_teams)
                  + np.bincount(on_road, weights=np.ravel(away), minlength=seasons * n_teams))
        return np.rint(counts).astype(np.int64).reshape(*lead, n_teams)

    games_played = total(played, played)
    wins = total(home_won, away_won)
    ot_losses = total(away_won & late, home_won & late)
    return Record(
        games_played=games_played,
        wins=wins,
        losses=games_played - wins - ot_losses,
        ot_losses=ot_losses,
        regulation_wins=total(home_won & (end == REGULATION), away_won & (end == REGULATION)),
        regulation_ot_wins=total(home_won & (end != SHOOTOUT), away_won & (end != SHOOTOUT)),
        goals_for=total(home_goals, away_goals),
        goals_against=total(away_goals, home_goals),
        points=rules.points_win * wins + rules.points_otl * ot_losses,
    )


def _flags(forfeit: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape, dtype=bool) if forfeit is None else np.broadcast_to(np.asarray(forfeit, dtype=bool), shape)


class Standings:
    """One regular season: each game's result (final score and how it ended) and every team's totals."""

    def __init__(
        self,
        league: League,
        schedule: Schedule,
        home_goals: np.ndarray,
        away_goals: np.ndarray,
        end: np.ndarray,
        rules: StandingsRules,
        record: Record | None = None,
        forfeit: np.ndarray | None = None,
    ) -> None:
        """`record` may be passed when it is already tallied (the simulator tallies seasons in
        batches). `forfeit` is as for `tally`."""
        self.league = league
        self.schedule = schedule
        self.home_goals = np.asarray(home_goals)
        self.away_goals = np.asarray(away_goals)
        self.end = np.asarray(end)
        self.forfeit = _flags(forfeit, self.end.shape)
        self.rules = rules
        self.record = record if record is not None else tally(
            schedule, self.home_goals, self.away_goals, self.end, len(league.teams), rules, self.forfeit
        )

    @cached_property
    def game_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Points each game gave the home team and the away team; none for an unplayed game."""
        played = self.end != UNPLAYED
        home_won = played & (self.home_goals > self.away_goals)
        away_won = played & (self.away_goals > self.home_goals)
        late = played & (self.end != REGULATION) & ~self.forfeit
        win, otl = self.rules.points_win, self.rules.points_otl
        return win * home_won + otl * (away_won & late), win * away_won + otl * (home_won & late)

    def played_between(self, a: int, b: int) -> np.ndarray:
        """The games between a and b that have results, in the order they were played."""
        games = self.schedule.between(a, b)
        return games[self.end[games] != UNPLAYED]


def rank(teams: Sequence[int], standings: Standings, rules: StandingsRules, draw: Draw | None = None) -> list[int]:
    """`teams` (League positions) best first: by points, then by `rules.tiebreakers`.

    Clubs level after every tiebreaker are ordered by `draw`; without one that is a TieError.
    """
    return _separate(list(teams), standings, (_points, *rules.tiebreakers), draw)


def leader(teams: Sequence[int], standings: Standings, rules: StandingsRules, draw: Draw | None = None) -> int:
    """The first of `teams` by `rank`, which compares only the clubs on the most points."""
    most = max(int(standings.record.points[team]) for team in teams)
    return rank([team for team in teams if standings.record.points[team] == most], standings, rules, draw)[0]


def _points(group: Sequence[int], standings: Standings) -> list[int]:
    return [int(standings.record.points[team]) for team in group]


def _separate(group: list[int], standings: Standings, criteria: Sequence[Callable[..., Sequence[Any]]],
              draw: Draw | None) -> list[int]:
    if len(group) < 2:
        return group
    if not criteria:
        if draw is None:
            raise TieError(f"teams at positions {sorted(group)} are level on every tiebreaker")
        return list(draw(group))
    values = criteria[0](group, standings)
    order = sorted(range(len(group)), key=values.__getitem__, reverse=True)
    ranked: list[int] = []
    for _, level in itertools.groupby(order, key=values.__getitem__):
        ranked += _separate([group[i] for i in level], standings, criteria[1:], draw)
    return ranked


@dataclass(frozen=True)
class Seeding:
    """A playoff bracket. Slots 0 and 1 meet in the first round, 2 and 3, and so on; the winners
    of neighbouring pairs meet in the next round, until one club is left."""

    bracket: tuple[int, ...]  # League positions, in bracket order
    seed_rank: tuple[int, ...]  # per slot: lower was placed higher; home ice in the seeded rounds
    titles: Mapping[str, tuple[int, ...]] = field(default_factory=dict)  # e.g. division winners


@dataclass(frozen=True)
class PlayoffSpec:
    """The sport's playoff format."""

    seed: Callable[[Standings, StandingsRules, Draw | None], Seeding]  # qualification and bracket
    best_of: int
    home_games: tuple[int, ...]  # the games of a series (numbered from 1) the club with home ice hosts
    seeded_rounds: int  # home ice goes by seeding in these first rounds, then by regular-season record
