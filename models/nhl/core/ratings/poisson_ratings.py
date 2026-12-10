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

The fit maximizes a likelihood that includes the prior's pseudo-games, so it is a posterior
mode. `ratings_posterior` gives the ratings' uncertainty as the normal approximation around it
(Laplace): its covariance is the inverse of the log-likelihood's curvature at the fit. Decayed
games inform it less, so a rating resting on old games is less certain.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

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

    def expected_goals(self, home_id: int, away_id: int, neutral: bool = False) -> tuple[float, float]:
        """Poisson means (home, away) for a game between two rated teams; no home ice at a neutral site."""
        home, away = self.teams.index(home_id), self.teams.index(away_id)
        return (
            float(np.exp(self.intercept + self.home * (not neutral) + self.offense[home] - self.defense[away])),
            float(np.exp(self.intercept + self.offense[away] - self.defense[home])),
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"team_id": self.teams, "off": self.offense, "def": self.defense, "home_adv": self.home}
        )


@dataclass(frozen=True, eq=False)
class RatingDraws:
    """Ratings drawn from their posterior, one row per draw; team columns follow `Ratings.teams`."""

    intercept: np.ndarray  # (draws,)
    home: np.ndarray  # (draws,)
    offense: np.ndarray  # (draws, teams)
    defense: np.ndarray  # (draws, teams)


@dataclass(frozen=True, eq=False)
class RatingsPosterior:
    """Ratings and their uncertainty: parameters = fitted + scale @ z, with z standard normal.

    The parameters run intercept, home, offense by team, defense by team (in `ratings.teams`
    order). Draws keep offense and defense summing to zero, as the fit does.
    """

    ratings: Ratings
    scale: np.ndarray  # (2 + 2 teams, parameters of the fit)

    @property
    def fitted(self) -> np.ndarray:
        r = self.ratings
        return np.concatenate([[r.intercept, r.home], r.offense, r.defense])

    @property
    def sd(self) -> np.ndarray:
        """Posterior standard deviation of each parameter, in the order of `fitted`."""
        return np.sqrt(np.sum(self.scale**2, axis=1))

    def draw(self, n: int, rng: np.random.Generator) -> RatingDraws:
        return self.from_normal(rng.standard_normal((n, self.scale.shape[1])))

    def from_normal(self, z: np.ndarray) -> RatingDraws:
        """The draws that standard normal rows `z` (one per draw, one column per parameter of the fit) map to."""
        return self._split(self.fitted + z @ self.scale.T)

    def at_fitted(self, n: int) -> RatingDraws:
        """`n` copies of the fitted ratings: no uncertainty."""
        return self._split(np.tile(self.fitted, (n, 1)))

    def _split(self, values: np.ndarray) -> RatingDraws:
        teams = len(self.ratings.teams)
        return RatingDraws(values[:, 0], values[:, 1], values[:, 2 : 2 + teams], values[:, 2 + teams :])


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
    design = _design(observations, teams, prior, prior_age_games, config)
    start_beta = design.layout.start(teams, prior, start, design.xg)
    beta = _newton(design.X, design.y, design.w, start_beta, config.tolerance, config.max_iterations)
    return design.layout.ratings(teams, beta)


def ratings_posterior(
    observations: pd.DataFrame,
    teams: Sequence[int],
    prior: Prior,
    prior_age_games: float,
    config: RatingsConfig,
    ratings: Ratings,
) -> RatingsPosterior:
    """The uncertainty of `ratings`, which `fit_ratings` fit on these same inputs.

    Laplace: the posterior is taken as normal around the fit, with the inverse of the weighted
    log-likelihood's Hessian there as covariance. The xG intercept is integrated out.
    """
    teams = tuple(teams)
    if ratings.teams != teams:
        raise ValueError("the ratings are of other teams")
    design = _design(observations, teams, prior, prior_age_games, config)
    beta = design.layout.parameters(ratings)
    root = np.linalg.cholesky(_information(design.X, design.w, beta))  # information = root @ root.T
    # beta = fit + inv(root.T) @ z has covariance inv(root @ root.T): the inverse information.
    spread = solve_triangular(root.T, np.eye(len(beta)), lower=False)
    return RatingsPosterior(ratings, design.layout.natural() @ spread)


@dataclass(frozen=True, eq=False)
class _Design:
    layout: "_Layout"
    X: np.ndarray
    y: np.ndarray
    w: np.ndarray
    xg: np.ndarray  # the xG observations in the fit, for the solver's start


def _design(
    observations: pd.DataFrame, teams: tuple[int, ...], prior: Prior, prior_age_games: float, config: RatingsConfig
) -> _Design:
    """The weighted Poisson regression behind the ratings: one row per observation."""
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
    return _Design(
        layout,
        np.vstack([block[0] for block in blocks]),
        np.concatenate([block[1] for block in blocks]),
        np.concatenate([block[2] for block in blocks]),
        xg[with_xg],
    )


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

    def parameters(self, ratings: Ratings) -> np.ndarray:
        """The parameter vector behind `ratings` (the inverse of `ratings`)."""
        if self.has_xg != (ratings.xg_intercept is not None):
            raise ValueError("the ratings were fit with and without xG observations at once")
        xg = [ratings.xg_intercept] if self.has_xg else []
        return np.array([ratings.intercept, ratings.home, *xg, *ratings.offense[:-1], *ratings.defense[:-1]])

    def natural(self) -> np.ndarray:
        """Maps the parameter vector to intercept, home, offense by team, defense by team."""
        middle = self.first_team + self.n_teams - 1
        out = np.zeros((2 + 2 * self.n_teams, self.width))
        out[0, 0] = out[1, 1] = 1.0
        out[2 : 2 + self.n_teams, self.first_team : middle] = self.coding
        out[2 + self.n_teams :, middle:] = self.coding
        return out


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


def _information(X: np.ndarray, w: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Minus the Hessian of the weighted Poisson log-likelihood at `beta`."""
    return (X.T * (w * np.exp(X @ beta))) @ X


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
