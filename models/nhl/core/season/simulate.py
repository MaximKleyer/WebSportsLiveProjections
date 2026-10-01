"""Monte Carlo season and playoff simulation.

A simulated season draws every team's rating once from its posterior (RatingsPosterior: the
ratings' uncertainty), plays the games left on the schedule at those ratings, ranks the clubs
by the sport's tiebreakers, seeds the playoffs by the sport's format and plays them out. Games
already played keep their results, and a playoff series under way starts from its score.

The posterior's spread can be scaled (`uncertainty_scale`: 0 leaves the ratings fixed, 1 takes
the posterior as it is). `fit_uncertainty_scale` estimates the scale from past seasons: how far
their teams' final points strayed from the simulated means, against the spread that games alone
and the posterior at full width give (method of moments, the variances coming from
`simulate_points`).

Results come from `derived.result_probabilities` of the sport's score distributions. A
ScoreDist for every game of every simulated season would take hours, so the distributions are
computed once on a grid of log means: a game at log means (x, y) is played at one of the four
grid points around it, each chosen with its bilinear weight, so its result follows the bilinear
interpolation of their distributions. A playoff game needs only who wins, which is read off a
grid of win probabilities the same way. At a grid step of 0.04 (4% in a scoring rate) either
moves a win probability by about a hundredth of a point.

Every simulated season has its own random stream, spawned from one seed, so a season's result
does not depend on how many are simulated or in what batches.
"""

import itertools
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.game_model import derived
from core.game_model.score_dist import ScoreDist
from core.ratings.poisson_ratings import RatingDraws, RatingsPosterior
from core.season.standings import (
    UNPLAYED,
    Draw,
    League,
    PlayoffSpec,
    Record,
    Schedule,
    Seeding,
    Standings,
    StandingsRules,
    rank,
    tally,
)

BATCH = 500  # simulated seasons played at once; bounds memory, never changes a result
_ROUND_OFF = 1e-9  # in grid steps: a box edge this close to a grid point needs no point beyond it


@dataclass(frozen=True)
class GameModel:
    """What the simulator needs of the sport's game model."""

    distribution: Callable[[float, float, bool], ScoreDist]  # (home mean, away mean, playoff game)
    p_shootout: float  # P(a regular-season game tied after regulation is decided by a shootout)
    p_home_shootout: float  # P(home wins a shootout)


@dataclass(frozen=True, eq=False)
class SeasonInputs:
    """A regular season as known at a snapshot, and what it takes to play out the rest of it.

    Game arrays follow the schedule; team axes follow the league. A game's log means are the
    ratings' (intercept, home ice unless the site is neutral, offense minus defense) plus its
    `adjustment`, which holds everything else the sport's model knows about the game.
    """

    league: League
    schedule: Schedule
    home_goals: np.ndarray  # final scores of the games played; ignored where end is UNPLAYED
    away_goals: np.ndarray
    end: np.ndarray  # derived.REGULATION, OVERTIME or SHOOTOUT; UNPLAYED for a game still to play
    home_ice: np.ndarray  # per game: 1, or 0 at a neutral site
    adjustment: np.ndarray  # (games, 2): log multipliers of the home and away means
    playoff_adjustment: np.ndarray  # (teams, teams, 2): the same for a playoff game, home team first
    posterior: RatingsPosterior  # its teams in league order
    model: GameModel
    # (team, opponent) -> playoff games won against it this postseason
    playoff_wins: Mapping[tuple[int, int], int] = field(default_factory=dict)
    forfeit: np.ndarray | None = None  # per game: its loser forfeited the point for losing late (see standings.tally)

    def __post_init__(self) -> None:
        games, teams = len(self.schedule), len(self.league.teams)
        if self.posterior.ratings.teams != self.league.teams:
            raise ValueError("the ratings posterior must list the league's teams in its order")
        for name in ("home_goals", "away_goals", "end", "home_ice"):
            if np.shape(getattr(self, name)) != (games,):
                raise ValueError(f"{name} needs one value per scheduled game")
        if np.shape(self.adjustment) != (games, 2) or np.shape(self.playoff_adjustment) != (teams, teams, 2):
            raise ValueError("adjustments need a home and an away value per game, and per pair of teams")
        forfeit = np.zeros(games, dtype=bool) if self.forfeit is None else np.asarray(self.forfeit, dtype=bool)
        if forfeit.shape != (games,) or (forfeit & (np.asarray(self.end) == UNPLAYED)).any():
            raise ValueError("forfeits are marked per scheduled game, and only on games played")
        object.__setattr__(self, "forfeit", forfeit)

    def standings(self, rules: StandingsRules) -> Standings:
        """The standings at the snapshot: the games played so far."""
        return Standings(self.league, self.schedule, self.home_goals, self.away_goals, self.end, rules,
                         forfeit=self.forfeit)


@dataclass(frozen=True, eq=False)
class Simulation:
    league: League
    current: Record  # the standings the simulation started from
    final: Record  # (seasons, teams): final regular-season records
    series_won: np.ndarray  # (seasons, teams): playoff series won; -1 for a club that missed the playoffs
    titles: Mapping[str, np.ndarray]  # title -> (seasons, teams): who won it
    rounds: int  # series the champion wins
    uncertainty_scale: float  # the posterior's spread was multiplied by this

    def summary(self) -> pd.DataFrame:
        """Per team: where it stands, its projected record and points, and its odds of every title and round."""
        final = self.final
        points = final.points
        low, high = np.percentile(points, [10, 90], axis=0)
        table = pd.DataFrame({
            "team_id": self.league.teams,
            "conference": self.league.conference,
            "division": self.league.division,
            "games_played": self.current.games_played,
            "wins": self.current.wins,
            "losses": self.current.losses,
            "ot_losses": self.current.ot_losses,
            "points": self.current.points,
            "wins_mean": final.wins.mean(axis=0),
            "losses_mean": final.losses.mean(axis=0),
            "ot_losses_mean": final.ot_losses.mean(axis=0),
            "points_mean": points.mean(axis=0),
            "points_p10": low,
            "points_p90": high,
            "playoffs": (self.series_won >= 0).mean(axis=0),
        })
        for name, won in self.titles.items():
            table[name] = won.mean(axis=0)
        for series in range(1, self.rounds + 1):
            table[f"series_{series}"] = (self.series_won >= series).mean(axis=0)
        return table


def simulate(
    inputs: SeasonInputs,
    rules: StandingsRules,
    playoffs: PlayoffSpec,
    n_sims: int,
    seed: int,
    *,
    uncertainty_scale: float,
    grid_step: float,
) -> Simulation:
    """Play out the rest of the season `n_sims` times, and the playoffs after it."""
    league, schedule = inputs.league, inputs.schedule
    n_teams = len(league.teams)
    streams = _streams(seed, n_sims)
    draws = _rating_draws(inputs.posterior, streams, uncertainty_scale)
    remaining = np.flatnonzero(inputs.end == UNPLAYED)
    batches = _batches(n_sims)

    season_box, playoff_box = _Box(), _Box()
    for rows in batches:  # first pass: which log means the games will need
        if len(remaining):
            season_box.cover(*_game_log_means(inputs, draws, rows, remaining))
        playoff_box.cover(*_playoff_log_means(inputs, draws, rows))
    season_grid = ResultGrid(inputs.model, season_box, grid_step) if len(remaining) else None
    playoff_grid = WinGrid(inputs.model, playoff_box, grid_step)

    records: list[Record] = []
    series_won = np.full((n_sims, n_teams), -1, dtype=np.int64)
    titles: defaultdict[str, np.ndarray] = defaultdict(lambda: np.zeros((n_sims, n_teams), dtype=bool))
    rounds = 0
    for rows in batches:
        home_goals, away_goals, end = _regular_season(inputs, season_grid, draws, rows, remaining, streams)
        record = tally(schedule, home_goals, away_goals, end, n_teams, rules, inputs.forfeit)
        records.append(record)
        win = playoff_grid.probability(*_playoff_log_means(inputs, draws, rows))
        series = series_win_probability(win, 1 - np.swapaxes(win, 1, 2), playoffs.best_of, playoffs.home_games)
        for i, sim in enumerate(rows.tolist()):
            stream = streams[sim]

            def draw(tied: list[int], stream: np.random.Generator = stream) -> list[int]:
                return [tied[k] for k in stream.permutation(len(tied))]

            standings = Standings(league, schedule, home_goals[i], away_goals[i], end[i], rules, record.season(i),
                                  inputs.forfeit)
            seeding = playoffs.seed(standings, rules, draw)
            for name, winners in seeding.titles.items():
                titles[name][sim, list(winners)] = True
            outcome = _play_bracket(
                seeding, standings, rules, playoffs, win[i], series[i], inputs.playoff_wins, stream, draw
            )
            for team, won in outcome.items():
                series_won[sim, team] = won
            rounds = max(rounds, max(outcome.values()))
    return Simulation(
        league, inputs.standings(rules).record, _stack(records), series_won, dict(titles), rounds, uncertainty_scale
    )


def simulate_points(
    inputs: SeasonInputs,
    rules: StandingsRules,
    n_sims: int,
    seed: int,
    *,
    scales: Sequence[float],
    grid_step: float,
) -> dict[float, np.ndarray]:
    """Final regular-season points, (seasons, teams), at each uncertainty scale: no playoffs.

    Every scale uses the same random numbers, so differences between scales are not noise.
    """
    remaining = np.flatnonzero(inputs.end == UNPLAYED)
    batches = _batches(n_sims)
    streams = _streams(seed, n_sims)
    z = _standard_normals(inputs.posterior, streams)
    uniforms = [np.stack([stream.random((len(remaining), 3)) for stream in streams[rows[0] : rows[-1] + 1]])
                for rows in batches]
    draws = {scale: inputs.posterior.from_normal(scale * z) for scale in scales}
    box = _Box()
    for scale_draws in draws.values():
        for rows in batches:
            if len(remaining):
                box.cover(*_game_log_means(inputs, scale_draws, rows, remaining))
    grid = ResultGrid(inputs.model, box, grid_step) if len(remaining) else None
    points = {}
    for scale, scale_draws in draws.items():
        batch_points = []
        for rows, batch_uniforms in zip(batches, uniforms):
            games = _regular_season(inputs, grid, scale_draws, rows, remaining, streams, batch_uniforms)
            batch_points.append(tally(inputs.schedule, *games, len(inputs.league.teams), rules, inputs.forfeit).points)
        points[scale] = np.concatenate(batch_points)
    return points


@dataclass(frozen=True)
class SpreadCheck:
    """One past season at one moment: what it did, and its simulated final points."""

    final_points: np.ndarray  # (teams,): what each team finished with
    fixed: np.ndarray  # (seasons, teams): simulated with the ratings fixed
    full: np.ndarray  # (seasons, teams): simulated with the posterior at full width


def fit_uncertainty_scale(checks: Sequence[SpreadCheck]) -> float | None:
    """The scale on the posterior's spread that makes simulated final points as spread out as the
    real ones strayed from their simulated means, by the method of moments.

    With ratings drawn at scale s, a team's final points vary by about V0 + s^2 (V1 - V0): V0 from
    the games alone (fixed ratings), V1 at full width. Summed over every team and check, the
    squared misses of the fixed-ratings means are matched to that. None without any checks; zero
    if the games alone already explain the misses.
    """
    if not checks:
        return None
    missed = sum(float(np.sum((c.final_points - c.fixed.mean(axis=0)) ** 2 - c.fixed.var(axis=0))) for c in checks)
    added = sum(float(np.sum(c.full.var(axis=0) - c.fixed.var(axis=0))) for c in checks)
    if added <= 0:
        raise ValueError("the posterior adds no spread to the simulated points")
    return math.sqrt(max(missed / added, 0.0))


def _streams(seed: int, n_sims: int) -> list[np.random.Generator]:
    """One random stream per simulated season: a season's draws do not depend on the batches."""
    return [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(n_sims)]


def _batches(n_sims: int) -> list[np.ndarray]:
    return [np.arange(start, min(start + BATCH, n_sims)) for start in range(0, n_sims, BATCH)]


def _standard_normals(posterior: RatingsPosterior, streams: Sequence[np.random.Generator]) -> np.ndarray:
    """Each season's rating draw, as standard normals: drawn first from its stream, whatever the scale."""
    return np.stack([stream.standard_normal(posterior.scale.shape[1]) for stream in streams])


def _rating_draws(posterior: RatingsPosterior, streams: Sequence[np.random.Generator], scale: float) -> RatingDraws:
    return posterior.from_normal(scale * _standard_normals(posterior, streams))


def _stack(records: Sequence[Record]) -> Record:
    return Record(**{name: np.concatenate([getattr(r, name) for r in records]) for name in Record.__dataclass_fields__})


def _game_log_means(
    inputs: SeasonInputs, draws: RatingDraws, rows: np.ndarray, games: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(seasons, games) log means of the home and the away team."""
    home, away = inputs.schedule.home[games], inputs.schedule.away[games]
    level = draws.intercept[rows, None]
    offense, defense = draws.offense[rows], draws.defense[rows]
    log_home = (level + draws.home[rows, None] * inputs.home_ice[games] + offense[:, home] - defense[:, away]
                + inputs.adjustment[games, 0])
    log_away = level + offense[:, away] - defense[:, home] + inputs.adjustment[games, 1]
    return log_home, log_away


def _playoff_log_means(inputs: SeasonInputs, draws: RatingDraws, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(seasons, home team, away team) log means of a playoff game between any two teams."""
    level = draws.intercept[rows, None, None]
    offense, defense = draws.offense[rows], draws.defense[rows]
    log_home = (level + draws.home[rows, None, None] + offense[:, :, None] - defense[:, None, :]
                + inputs.playoff_adjustment[None, :, :, 0])
    log_away = level + offense[:, None, :] - defense[:, :, None] + inputs.playoff_adjustment[None, :, :, 1]
    return log_home, log_away


def _regular_season(
    inputs: SeasonInputs,
    grid: "ResultGrid | None",
    draws: RatingDraws,
    rows: np.ndarray,
    remaining: np.ndarray,
    streams: Sequence[np.random.Generator],
    uniforms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every game's final score and end type in each season of the batch: played games as they
    were, the rest drawn (with `uniforms` if given, three per game, else from each season's stream)."""
    shape = (len(rows), len(inputs.schedule))
    home_goals = np.broadcast_to(inputs.home_goals, shape).copy()
    away_goals = np.broadcast_to(inputs.away_goals, shape).copy()
    end = np.broadcast_to(inputs.end, shape).copy()
    if grid is not None:
        if uniforms is None:
            uniforms = np.stack([streams[sim].random((len(remaining), 3)) for sim in rows.tolist()])
        chosen = grid.sample(*_game_log_means(inputs, draws, rows, remaining), uniforms)
        home_goals[:, remaining] = grid.layout.home[chosen]
        away_goals[:, remaining] = grid.layout.away[chosen]
        end[:, remaining] = grid.layout.end[chosen]
    return home_goals, away_goals, end


def _play_bracket(
    seeding: Seeding,
    standings: Standings,
    rules: StandingsRules,
    spec: PlayoffSpec,
    win: np.ndarray,
    series: np.ndarray,
    played: Mapping[tuple[int, int], int],
    stream: np.random.Generator,
    draw: Callable[[list[int]], list[int]],
) -> dict[int, int]:
    """Series won by each club in the bracket.

    `win[h, a]` is P(h beats a at home) and `series[h, a]` P(h, with home ice, wins a series from 0-0).
    """
    slots = list(zip(seeding.bracket, seeding.seed_rank))
    if len(slots) < 2 or len(slots) & (len(slots) - 1):
        raise ValueError(f"a bracket needs a power of two clubs, got {len(slots)}")
    won = dict.fromkeys(seeding.bracket, 0)
    for round_index in itertools.count():
        if len(slots) == 1:
            return won
        advancing = []
        for first, second in zip(slots[0::2], slots[1::2]):
            first_hosts = has_home_ice(first, second, round_index, standings, rules, spec, draw)
            host, visitor = (first, second) if first_hosts else (second, first)
            score =(played.get((host[0], visitor[0]), 0), played.get((visitor[0], host[0]), 0))
            p = series[host[0], visitor[0]] if score == (0, 0) else series_win_probability(
                win[host[0], visitor[0]], 1 - win[visitor[0], host[0]], spec.best_of, spec.home_games, score
            )
            winner = host if stream.random() < p else visitor
            won[winner[0]] += 1
            advancing.append(winner)
        slots = advancing
    raise AssertionError("unreachable")


def has_home_ice(
    first: tuple[int, int],
    second: tuple[int, int],
    round_index: int,
    standings: Standings,
    rules: StandingsRules,
    spec: PlayoffSpec,
    draw: Draw | None,
) -> bool:
    """Whether the first (club, seed rank) has home ice over the second in a series of this round
    (numbered from 0): the higher seed in the seeded rounds, the better regular-season record after."""
    if round_index < spec.seeded_rounds and first[1] != second[1]:
        return first[1] < second[1]
    return rank([first[0], second[0]], standings, rules, draw)[0] == first[0]


def series_win_probability(
    p_host: np.ndarray | float,
    p_visit: np.ndarray | float,
    best_of: int,
    home_games: Sequence[int],
    score: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """P(the club with home ice wins a best-of series), from `score` (its wins, the opponent's).

    It wins a game it hosts with `p_host` and one on the road with `p_visit`, and hosts the
    games numbered in `home_games`. Works on arrays.
    """
    need = best_of // 2 + 1
    p_host, p_visit = np.asarray(p_host, dtype=float), np.asarray(p_visit, dtype=float)
    if score[0] >= need or score[1] >= need:
        return np.full(np.broadcast(p_host, p_visit).shape, float(score[0] >= need))
    hosted = set(home_games)
    value: dict[tuple[int, int], np.ndarray] = {}
    for played in range(2 * need - 2, sum(score) - 1, -1):
        for won in range(max(0, played - need + 1), min(played, need - 1) + 1):
            lost = played - won
            p = p_host if played + 1 in hosted else p_visit
            after_win = 1.0 if won + 1 == need else value[won + 1, lost]
            after_loss = 0.0 if lost + 1 == need else value[won, lost + 1]
            value[won, lost] = p * after_win + (1 - p) * after_loss
    return value[score]


@dataclass
class _Box:
    """The smallest box holding every (x, y) seen."""

    low: list[float] = field(default_factory=lambda: [math.inf, math.inf])
    high: list[float] = field(default_factory=lambda: [-math.inf, -math.inf])

    def cover(self, x: np.ndarray, y: np.ndarray) -> None:
        for axis, values in enumerate((x, y)):
            self.low[axis] = min(self.low[axis], float(np.min(values)))
            self.high[axis] = max(self.high[axis], float(np.max(values)))


class _Grid:
    """Evenly spaced points covering a box of log means, and where any point falls among them."""

    def __init__(self, box: _Box, step: float) -> None:
        if not all(math.isfinite(value) for value in (*box.low, *box.high)):
            raise ValueError("no log means to cover")
        self.step = step
        self.start = tuple(math.floor(low / step) * step for low in box.low)
        self.size = tuple(
            max(math.ceil((high - start) / step - _ROUND_OFF) + 1, 2) for high, start in zip(box.high, self.start)
        )

    def points(self) -> list[tuple[float, float]]:
        """Row by row: x varies slowest."""
        return [(self.start[0] + i * self.step, self.start[1] + j * self.step)
                for i in range(self.size[0]) for j in range(self.size[1])]

    def locate(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lower grid indices (i, j) of the cell holding each point, and its position in it (0 to 1)."""
        cells = []
        for axis, values in enumerate((x, y)):
            position = (np.asarray(values) - self.start[axis]) / self.step
            index = np.clip(np.floor(position).astype(np.int64), 0, self.size[axis] - 2)
            cells.append((index, np.clip(position - index, 0.0, 1.0)))
        (i, tx), (j, ty) = cells
        return i, j, tx, ty


class ResultGrid:
    """Regular-season result probabilities on a grid of log means, sampled with bilinear weights."""

    def __init__(self, model: GameModel, box: _Box, step: float) -> None:
        self.grid = _Grid(box, step)
        rows = []
        for x, y in self.grid.points():
            dist = model.distribution(math.exp(x), math.exp(y), False)
            rows.append(derived.result_probabilities(dist, model.p_shootout, model.p_home_shootout))
        self.layout = derived.results(dist.max_goals)
        self.alias = AliasTable(np.array(rows))

    def sample(self, log_home: np.ndarray, log_away: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
        """Result indices (into `layout`) of games at these log means; `uniforms` has three per game."""
        i, j, tx, ty = self.grid.locate(log_home, log_away)
        i = i + (uniforms[..., 0] < tx)
        j = j + (uniforms[..., 1] < ty)
        return self.alias.sample(i * self.grid.size[1] + j, uniforms[..., 2])


class WinGrid:
    """P(home wins) of a playoff game on a grid of log means, read by bilinear interpolation."""

    def __init__(self, model: GameModel, box: _Box, step: float) -> None:
        self.grid = _Grid(box, step)
        values = [derived.p_home_win(model.distribution(math.exp(x), math.exp(y), True)) for x, y in self.grid.points()]
        self.values = np.array(values).reshape(self.grid.size)

    def probability(self, log_home: np.ndarray, log_away: np.ndarray) -> np.ndarray:
        i, j, tx, ty = self.grid.locate(log_home, log_away)
        v = self.values
        return ((1 - tx) * (1 - ty) * v[i, j] + tx * (1 - ty) * v[i + 1, j]
                + (1 - tx) * ty * v[i, j + 1] + tx * ty * v[i + 1, j + 1])


class AliasTable:
    """Walker's alias method: a draw from any row of `probabilities` in constant time."""

    def __init__(self, probabilities: np.ndarray) -> None:
        rows, width = probabilities.shape
        scaled = probabilities / probabilities.sum(axis=1, keepdims=True) * width
        self.width = width
        self.accept = np.ones((rows, width))
        self.alias = np.tile(np.arange(width), (rows, 1))
        for row in range(rows):
            mass = scaled[row].tolist()
            small = [k for k in range(width) if mass[k] < 1.0]
            large = [k for k in range(width) if mass[k] >= 1.0]
            while small and large:
                light, heavy = small.pop(), large.pop()
                self.accept[row, light] = mass[light]
                self.alias[row, light] = heavy
                mass[heavy] -= 1.0 - mass[light]
                (small if mass[heavy] < 1.0 else large).append(heavy)
            # Whatever is left holds (up to round-off) exactly one column's worth: always accepted.

    def sample(self, rows: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
        """One column per entry of `rows`, from one uniform each."""
        scaled = np.asarray(uniforms) * self.width
        column = np.minimum(scaled.astype(np.int64), self.width - 1)
        keep = scaled - column < self.accept[rows, column]
        return np.where(keep, column, self.alias[rows, column])
