"""Poisson team ratings: log goals = intercept + home + offense(attacker) - defense(defender).

Offense and defense are deviations from league average and sum to zero across teams. The fit
maximizes a weighted Poisson log-likelihood over three kinds of observations:

  * goals: a team's goals in one game, weight (1 - xg_weight) when the game also has xG, else 1;
  * xG: the same team-game's expected goals, weight xg_weight, with its own intercept, since xG
    measures a different quantity (e.g. only 5v5) on a different scale;
  * the prior: per team, `prior_games` pseudo-games against a league-average opponent, scored at
    the prior's expected rate, half at home and half away.

Every observation is down-weighted by 0.5 ** (age / half_life_games), with age in team-games
played since it. The prior sits before the season's first game, so its weight fades as games
accumulate.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

OBSERVATION_COLUMNS = ("attacker", "defender", "is_home", "goals", "xg", "age_games")


class RatingsError(RuntimeError):
    """The ratings fit did not converge."""


@dataclass(frozen=True)
class RatingsConfig:
    half_life_games: float
    xg_weight: float
    prior_games: float
    tolerance: float
    max_iterations: int


@dataclass(frozen=True)
class Prior:
    """Where each team starts: league scoring level, home ice, and team deviations (default 0)."""

    intercept: float
    home: float
    offense: Mapping[int, float]
    defense: Mapping[int, float]


@dataclass(frozen=True)
class Ratings:
    teams: tuple[int, ...]
    offense: tuple[float, ...]
    defense: tuple[float, ...]
    intercept: float  # log goals per team-game, average teams, no home ice
    home: float
    xg_intercept: float | None = None  # log xG per team-game on the same footing; None without xG

    def expected_goals(self, home_id: int, away_id: int) -> tuple[float, float]:
        """Poisson means (home, away) for a game between two rated teams."""
        home, away = self.teams.index(home_id), self.teams.index(away_id)
        return (
            float(np.exp(self.intercept + self.home + self.offense[home] - self.defense[away])),
            float(np.exp(self.intercept + self.offense[away] - self.defense[home])),
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"team_id": self.teams, "off": self.offense, "def": self.defense, "home_adv": self.home}
        )


def decay(age_games: np.ndarray | float, half_life_games: float) -> np.ndarray:
    return np.power(0.5, np.asarray(age_games, dtype=float) / half_life_games)


def games_since(game_dates: pd.Series, n_teams: int) -> pd.Series:
    """Age of each date's games, in team-games played since: 2 x games on later dates / teams.

    `game_dates` holds one date per game; the result is indexed by date.
    """
    per_date = game_dates.value_counts().sort_index()
    later = per_date[::-1].cumsum()[::-1] - per_date
    return 2 * later / n_teams


def goals_share(ratings: Ratings, xg_weight: float) -> float:
    """How much of a team's rating comes from actual goals rather than from xG.

    A rating is fit to goals and to xG at once, and a Poisson observation informs the fit in
    proportion to its weight times its mean. So whatever moves goals but not xG, a goalie for
    one, reaches the rating scaled by this share. Without xG in the fit the share is 1.
    """
    if ratings.xg_intercept is None or xg_weight <= 0:
        return 1.0
    from_goals = (1 - xg_weight) * math.exp(ratings.intercept)
    from_xg = xg_weight * math.exp(ratings.xg_intercept)
    return from_goals / (from_goals + from_xg)


def fit_ratings(
    observations: pd.DataFrame,
    teams: Sequence[int],
    prior: Prior,
    prior_age_games: float,
    config: RatingsConfig,
    start: Ratings | None = None,
) -> Ratings:
    """Weighted maximum-likelihood ratings for `teams` (see the module docstring).

    `start` (earlier ratings of the same teams, e.g. the previous day's) only speeds up the solve.
    """
    teams = tuple(teams)
    if len(teams) < 2:
        raise ValueError("ratings need at least two teams")
    index = {team: position for position, team in enumerate(teams)}
    unrated = set(observations["attacker"]).union(observations["defender"]) - set(teams)
    if unrated:
        raise ValueError(f"observations include teams that are not being rated: {sorted(unrated)}")
    attacker = observations["attacker"].map(index).to_numpy(dtype=int)
    defender = observations["defender"].map(index).to_numpy(dtype=int)
    is_home = observations["is_home"].to_numpy(float)
    goals = observations["goals"].to_numpy(float)
    xg = observations["xg"].to_numpy(float)
    weight = decay(observations["age_games"].to_numpy(), config.half_life_games)
    with_xg = ~np.isnan(xg) & (config.xg_weight > 0)
    has_xg = bool(with_xg.any())
    layout = _Layout(len(teams), has_xg)

    blocks = [
        layout.block(0, is_home, attacker, defender, goals, weight * np.where(with_xg, 1 - config.xg_weight, 1.0)),
        *_prior_blocks(layout, prior, teams, prior_age_games, config),
    ]
    if has_xg:
        blocks.append(layout.block(2, is_home[with_xg], attacker[with_xg], defender[with_xg], xg[with_xg],
                                   weight[with_xg] * config.xg_weight))
    X = np.vstack([block[0] for block in blocks])
    y = np.concatenate([block[1] for block in blocks])
    w = np.concatenate([block[2] for block in blocks])
    beta = _newton(X, y, w, layout.start(teams, prior, start, xg[with_xg]), config.tolerance, config.max_iterations)
    return layout.ratings(teams, beta)


class _Layout:
    """Parameter vector: intercept, home, [xG intercept], offense and defense (effect coded)."""

    def __init__(self, n_teams: int, has_xg: bool) -> None:
        self.n_teams = n_teams
        self.has_xg = has_xg
        self.first_team = 3 if has_xg else 2
        self.coding = np.vstack([np.eye(n_teams - 1), -np.ones(n_teams - 1)])  # team values sum to zero
        self.width = self.first_team + 2 * (n_teams - 1)

    def block(
        self,
        intercept_column: int,
        is_home: np.ndarray,
        attacker: np.ndarray | None,
        defender: np.ndarray | None,
        target: np.ndarray,
        weight: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.zeros((len(target), self.width))
        X[:, intercept_column] = 1.0
        X[:, 1] = is_home
        middle = self.first_team + self.n_teams - 1
        if attacker is not None:
            X[:, self.first_team : middle] = self.coding[attacker]
        if defender is not None:
            X[:, middle:] = -self.coding[defender]
        return X, target, weight

    def start(self, teams: tuple[int, ...], prior: Prior, previous: "Ratings | None", xg: np.ndarray) -> np.ndarray:
        beta = np.zeros(self.width)
        beta[0], beta[1] = prior.intercept, prior.home
        if self.has_xg:
            beta[2] = np.log(xg.mean())
        if previous is not None and previous.teams == teams:
            beta[0], beta[1] = previous.intercept, previous.home
            if self.has_xg and previous.xg_intercept is not None:
                beta[2] = previous.xg_intercept
            middle = self.first_team + self.n_teams - 1
            beta[self.first_team : middle] = previous.offense[:-1]
            beta[middle:] = previous.defense[:-1]
        return beta

    def ratings(self, teams: tuple[int, ...], beta: np.ndarray) -> Ratings:
        middle = self.first_team + self.n_teams - 1
        return Ratings(
            teams,
            tuple((self.coding @ beta[self.first_team : middle]).tolist()),
            tuple((self.coding @ beta[middle:]).tolist()),
            float(beta[0]),
            float(beta[1]),
            float(beta[2]) if self.has_xg else None,
        )


def _prior_blocks(
    layout: _Layout, prior: Prior, teams: tuple[int, ...], age_games: float, config: RatingsConfig
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per team: offense and defense pseudo-games at the prior's expected rates, half home, half away."""
    positions = np.arange(len(teams))
    offense = np.array([prior.offense.get(team, 0.0) for team in teams])
    defense = np.array([prior.defense.get(team, 0.0) for team in teams])
    weight = np.full(len(teams), config.prior_games / 2 * float(decay(age_games, config.half_life_games)))
    blocks = []
    for home in (0.0, 1.0):
        sides = np.full(len(teams), home)
        blocks.append(layout.block(0, sides, positions, None, np.exp(prior.intercept + prior.home * home + offense), weight))
        blocks.append(layout.block(0, 1 - sides, None, positions, np.exp(prior.intercept + prior.home * (1 - home) - defense), weight))
    return blocks


def _newton(X: np.ndarray, y: np.ndarray, w: np.ndarray, beta: np.ndarray, tolerance: float, max_iterations: int) -> np.ndarray:
    """Newton-Raphson for a weighted Poisson log-likelihood (concave, so it converges from a sane start)."""
    for _ in range(max_iterations):
        mean = np.exp(X @ beta)
        gradient = X.T @ (w * (y - mean))
        hessian = (X.T * (w * mean)) @ X
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < tolerance:
            return beta
    raise RatingsError(f"ratings did not converge in {max_iterations} iterations")
