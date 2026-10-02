"""NHL score distributions: regulation goals, empty-net goals, overtime and the shootout.

Regulation goals (excluding empty-net goals) are bivariate Poisson with the game's means (the
ratings' means after the adapter's goalie and situational adjustment) and a fitted
shared-scoring correlation. Tied scores are then inflated by a fitted factor: games finish
regulation level about 23% of the time where the bivariate Poisson says 17%, because a
trailing team presses and a leading one sits back. Correlation and tie inflation are fit
together by maximum likelihood. Empty-net goals are a post-adjustment: a team leading by m in
other goals, for m in `empty_net_leads`, scores one empty-net goal or two with fitted
frequencies, turning the m-goal lead into m + 1 or m + 2. (The spec names 1 -> 2. In 2021-26 a
leader extended 2- and 3-goal leads 67% and 32% of the time; an extended 1-goal lead averaged
1.17 empty-net goals; and 4% of games level in other goals were decided in regulation by an
empty-net goal. Leaving any of it out shorts every expected total: one goal at leads 1-3
reaches 88% of the empty-net goals, up to two at leads 0-4 reaches 99.8%.) A level score's
empty-net goals go to the home team with its overtime chance, so they decide the game as
overtime would have and leave the moneyline as it was.

A game tied after regulation goes to overtime. P(home wins OT) is a logistic function of
lambda_home - lambda_away, fit on past overtime games. Regular-season games still tied after
overtime go to a shootout, nearly 50/50; playoff games have no shootout.

Every parameter is fit on games from earlier seasons, using the means predicted for them then.
The distribution also carries the Platt scaling of its moneyline, fit by the adapter.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln

from core.eval.calibration import PlattScaling
from core.game_model.score_dist import ScoreDist, regulation_scores, shift_leads, tie_terms, tied_poisson_bases

# Where the regulation-score fit searches: far wider than any fitted value; not model parameters.
_TIE_INFLATION_BOUNDS = (-2.0, 2.0)
_CORRELATION_HEADROOM = 0.9  # share of the largest correlation the means allow; tie inflation moves the means
_START = (0.05, 0.0)  # correlation, tie inflation
_SIMPLEX_STEPS = ((0.10, 0.0), (0.05, 0.3))  # the other two corners of the starting simplex
_PARAMETER_TOLERANCE = 1e-5  # far below the estimates' standard errors (about 0.03)
_LIKELIHOOD_TOLERANCE = 1e-4  # in log-likelihood units
_OUT_OF_BOUNDS = 1e30  # the objective at a trial point with no valid means


class GameModelError(RuntimeError):
    """The game model parameters could not be fit."""


@dataclass(frozen=True)
class GameParams:
    correlation: float  # shared-scoring correlation of regulation goals
    tie_inflation: float  # log of the factor that scales every tied regulation score
    empty_net: tuple[float, ...]  # P(the leader scores into the empty net), per lead in empty_net_leads
    ot_intercept: float
    ot_slope: float  # per goal of lambda_home - lambda_away
    ot_decided: float  # regular season: share of tied games settled in overtime rather than a shootout
    shootout_home: float  # P(home wins a shootout)
    empty_net_twice: tuple[float, ...] = ()  # P(it scores two or more), per lead; empty for never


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
    p = regulation_scores(lam_home, lam_away, params.correlation, params.tie_inflation, max_goals)
    ot_win = p_home_ot_win(lam_home, lam_away, params, playoff=playoff)
    twice = params.empty_net_twice or (0.0,) * len(params.empty_net)
    shifts = {lead: (once - two, two) for lead, once, two in zip(empty_net_leads, params.empty_net, twice, strict=True)}
    p = shift_leads(p, shifts, level_home=ot_win)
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
    correlation, tie_inflation = _fit_regulation_scores(records)
    return GameParams(
        correlation=correlation,
        tie_inflation=tie_inflation,
        empty_net=tuple(empty_net_rate(records, lead) for lead in empty_net_leads),
        ot_intercept=intercept,
        ot_slope=slope,
        ot_decided=sum(r.end_type == "OT" for r in tied) / len(tied),
        shootout_home=sum(r.home_won for r in shootouts) / len(shootouts),
        empty_net_twice=tuple(empty_net_rate(records, lead, at_least=2) for lead in empty_net_leads),
    )


def _fit_regulation_scores(records: Sequence[GameRecord]) -> tuple[float, float]:
    """Maximum-likelihood (correlation, tie inflation) for the regulation scores of `records`.

    Each game's expected goals stay at its predicted means whatever the tie inflation: the
    likelihood is taken under `regulation_scores`, as the predictions are.
    """
    lam_home = np.array([r.lam_home for r in records])
    lam_away = np.array([r.lam_away for r in records])
    home = np.array([r.home_goals for r in records])
    away = np.array([r.away_goals for r in records])
    ties = int(np.sum(home == away))
    upper = float(np.min(np.sqrt(np.minimum(lam_home, lam_away) / np.maximum(lam_home, lam_away))))

    def negative_log_likelihood(theta: np.ndarray) -> float:
        rho, inflation = theta
        try:
            base_home, base_away = tied_poisson_bases(lam_home, lam_away, rho, inflation)
            tie_chance, _ = tie_terms(base_home, base_away, rho)
        except ValueError:  # no valid means at this trial point: steer the search away
            return _OUT_OF_BOUNDS
        return -(
            _bivariate_log_likelihood(home, away, base_home, base_away, rho)
            + inflation * ties
            - np.log1p(np.expm1(inflation) * tie_chance).sum()
        )

    # Nelder-Mead: a gradient step can land where no valid means exist, and a simplex just backs off.
    result = minimize(
        negative_log_likelihood,
        x0=np.array(_START),
        bounds=[(0.0, upper * _CORRELATION_HEADROOM), _TIE_INFLATION_BOUNDS],
        method="Nelder-Mead",
        options={"initial_simplex": np.array([_START, *_SIMPLEX_STEPS]), "xatol": _PARAMETER_TOLERANCE,
                 "fatol": _LIKELIHOOD_TOLERANCE},
    )
    if not result.success:
        raise GameModelError(f"the regulation-score fit did not converge: {result.message}")
    return float(result.x[0]), float(result.x[1])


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


def empty_net_rate(records: Sequence[GameRecord], lead: int, *, at_least: int = 1) -> float:
    """Share of games with a regulation lead of `lead` in other goals in which the leader scored at
    least `at_least` empty-net goals. Level (lead 0), it is whoever scored them."""
    def scored(r: GameRecord) -> int:
        if lead == 0:
            return r.home_empty_net + r.away_empty_net
        return r.home_empty_net if r.home_goals > r.away_goals else r.away_empty_net

    games = [scored(r) >= at_least for r in records if abs(r.home_goals - r.away_goals) == lead]
    return sum(games) / len(games) if games else 0.0


def _fit_overtime(games: Sequence[GameRecord]) -> tuple[float, float]:
    """Logistic P(home wins in OT) on lambda_home - lambda_away."""
    import statsmodels.api as sm  # here, not at the top: it takes half a second to load

    outcome = np.array([r.home_won for r in games], dtype=float)
    difference = np.array([r.lam_home - r.lam_away for r in games])
    result = sm.Logit(outcome, sm.add_constant(difference, has_constant="add")).fit(disp=False)
    if not result.mle_retvals["converged"]:
        raise GameModelError("the overtime model did not converge")
    return float(result.params[0]), float(result.params[1])
