"""NHL score distributions: regulation goals, empty-net goals, overtime and the shootout.

Regulation goals (excluding empty-net goals) are bivariate Poisson with the game's means (the
ratings' means after the adapter's goalie and situational adjustment) and a fitted
shared-scoring correlation. Empty-net goals are a post-adjustment: a team leading by m
in `empty_net_leads` scores into the empty net with fitted probability q_m, turning an m-goal
lead into m + 1. (The spec names 1 -> 2; 2- and 3-goal leads also get extended - 67% and 32% of
the time in 2021-26 - and leaving them out would short every expected total.)

A game tied after regulation goes to overtime. P(home wins OT) is a logistic function of
lambda_home - lambda_away, fit on past overtime games. Regular-season games still tied after
overtime go to a shootout, nearly 50/50; playoff games have no shootout.

Every parameter is fit on games from earlier seasons, using the means predicted for them then.
The distribution also carries the Platt scaling of its moneyline, fit by the adapter.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.special import expit, gammaln

from core.eval.calibration import PlattScaling
from core.game_model.score_dist import ScoreDist, bivariate_poisson, shift_leads


class GameModelError(RuntimeError):
    """The game model parameters could not be fit."""


@dataclass(frozen=True)
class GameParams:
    correlation: float  # shared-scoring correlation of regulation goals
    empty_net: tuple[float, ...]  # P(leader scores into the empty net), per lead in empty_net_leads
    ot_intercept: float
    ot_slope: float  # per goal of lambda_home - lambda_away
    ot_decided: float  # regular season: share of tied games settled in overtime rather than a shootout
    shootout_home: float  # P(home wins a shootout)


@dataclass(frozen=True)
class GameRecord:
    """A finished game with the regulation means that were predicted for it."""

    lam_home: float
    lam_away: float
    home_goals: int  # regulation, excluding empty-net goals
    away_goals: int
    home_empty_net: int  # regulation empty-net goals
    away_empty_net: int
    end_type: str
    home_won: bool
    playoff: bool


def score_distribution(
    lam_home: float,
    lam_away: float,
    params: GameParams,
    *,
    playoff: bool,
    max_goals: int,
    empty_net_leads: Sequence[int],
    calibration: PlattScaling = PlattScaling(),
) -> ScoreDist:
    p = bivariate_poisson(lam_home, lam_away, params.correlation, max_goals)
    p = shift_leads(p, dict(zip(empty_net_leads, params.empty_net)))
    ot_win = p_home_ot_win(lam_home, lam_away, params, playoff=playoff)
    return ScoreDist(p, ot_win, calibration.intercept, calibration.slope)


def p_home_ot_win(lam_home: float, lam_away: float, params: GameParams, *, playoff: bool) -> float:
    """P(home wins | tied after regulation)."""
    overtime = float(expit(params.ot_intercept + params.ot_slope * (lam_home - lam_away)))
    if playoff:
        return overtime
    return params.ot_decided * overtime + (1 - params.ot_decided) * params.shootout_home


def fit_game_params(records: Sequence[GameRecord], empty_net_leads: Sequence[int]) -> GameParams:
    """Maximum-likelihood (or frequency) estimates of every GameParams field from `records`."""
    tied = [r for r in records if r.end_type in ("OT", "SO") and not r.playoff]
    shootouts = [r for r in records if r.end_type == "SO"]
    if not tied or not shootouts:
        raise GameModelError("need regular-season overtime and shootout games to fit")
    intercept, slope = _fit_overtime([r for r in records if r.end_type == "OT"])
    return GameParams(
        correlation=_fit_correlation(records),
        empty_net=tuple(empty_net_rate(records, lead) for lead in empty_net_leads),
        ot_intercept=intercept,
        ot_slope=slope,
        ot_decided=sum(r.end_type == "OT" for r in tied) / len(tied),
        shootout_home=sum(r.home_won for r in shootouts) / len(shootouts),
    )


def _fit_correlation(records: Sequence[GameRecord]) -> float:
    lam_home = np.array([r.lam_home for r in records])
    lam_away = np.array([r.lam_away for r in records])
    home = np.array([r.home_goals for r in records])
    away = np.array([r.away_goals for r in records])
    upper = float(np.min(np.sqrt(np.minimum(lam_home, lam_away) / np.maximum(lam_home, lam_away))))
    result = minimize_scalar(
        lambda rho: -_bivariate_log_likelihood(home, away, lam_home, lam_away, rho),
        bounds=(0.0, upper * (1 - np.finfo(float).eps ** 0.5)),
        method="bounded",
    )
    if not result.success:
        raise GameModelError("the score correlation did not converge")
    return float(result.x)


def _bivariate_log_likelihood(
    home: np.ndarray, away: np.ndarray, lam_home: np.ndarray, lam_away: np.ndarray, rho: float
) -> float:
    shared = rho * np.sqrt(lam_home * lam_away)
    total = np.zeros(len(home))
    for common in range(int(np.minimum(home, away).max()) + 1):
        possible = (home >= common) & (away >= common)
        term = np.where(
            possible,
            np.exp(
                _log_pmf(common, shared)
                + _log_pmf(np.maximum(home - common, 0), lam_home - shared)
                + _log_pmf(np.maximum(away - common, 0), lam_away - shared)
            ),
            0.0,
        )
        total += term
    return float(np.log(total).sum())


def _log_pmf(k: np.ndarray | int, lam: np.ndarray | float) -> np.ndarray:
    """Poisson log-pmf that is exact at lam = 0 (the certain count 0)."""
    k = np.asarray(k, dtype=float)
    lam = np.asarray(lam, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(lam > 0, k * np.log(np.where(lam > 0, lam, 1.0)) - lam - gammaln(k + 1), np.where(k == 0, 0.0, -np.inf))


def empty_net_rate(records: Sequence[GameRecord], lead: int) -> float:
    """Share of games with a regulation lead of `lead` (before empty-net goals) the leader extended."""
    leaders = [
        r.home_empty_net > 0 if r.home_goals > r.away_goals else r.away_empty_net > 0
        for r in records
        if abs(r.home_goals - r.away_goals) == lead
    ]
    return sum(leaders) / len(leaders) if leaders else 0.0


def _fit_overtime(games: Sequence[GameRecord]) -> tuple[float, float]:
    """Logistic P(home wins in OT) on lambda_home - lambda_away."""
    outcome = np.array([r.home_won for r in games], dtype=float)
    difference = np.array([r.lam_home - r.lam_away for r in games])
    result = sm.Logit(outcome, sm.add_constant(difference, has_constant="add")).fit(disp=False)
    if not result.mle_retvals["converged"]:
        raise GameModelError("the overtime model did not converge")
    return float(result.params[0]), float(result.params[1])
