"""Market probabilities from a ScoreDist. This is the only module that computes them.

Moneyline includes overtime and the shootout. A game tied after regulation is decided by
exactly one goal in the final score (the overtime goal, or +1 for the shootout winner). The
moneyline is then passed through the distribution's win calibration (Platt scaling).
Puck line and totals arrive in Phase 6.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit

from core.game_model.score_dist import ScoreDist


def p_home_regulation_win(dist: ScoreDist) -> float:
    return float(np.tril(dist.p_reg, k=-1).sum())


def p_away_regulation_win(dist: ScoreDist) -> float:
    return float(np.triu(dist.p_reg, k=1).sum())


def p_regulation_tie(dist: ScoreDist) -> float:
    return float(np.trace(dist.p_reg))


def p_home_win_uncalibrated(dist: ScoreDist) -> float:
    """Home wins in regulation, or the game is tied and home wins overtime or the shootout."""
    return p_home_regulation_win(dist) + p_regulation_tie(dist) * dist.p_home_ot_win


def p_home_win(dist: ScoreDist) -> float:
    """Moneyline: the uncalibrated probability after the distribution's Platt scaling."""
    return float(platt_scale(p_home_win_uncalibrated(dist), dist.win_intercept, dist.win_slope))


def platt_scale(probability: ArrayLike, intercept: float, slope: float) -> np.ndarray:
    """Platt scaling: logit(p) -> intercept + slope * logit(p). Certain outcomes stay certain."""
    p = np.asarray(probability, dtype=float)
    if intercept == 0.0 and slope == 1.0:
        return p  # exactly unchanged, not unchanged up to round-off
    inner = (p > 0) & (p < 1)
    scaled = expit(intercept + slope * logit(np.where(inner, p, 0.5)))
    return np.where(inner, scaled, p)


def expected_regulation_goals(dist: ScoreDist) -> tuple[float, float]:
    goals = np.arange(dist.max_goals + 1)
    return float(dist.p_reg.sum(axis=1) @ goals), float(dist.p_reg.sum(axis=0) @ goals)


def expected_total(dist: ScoreDist) -> float:
    """Expected goals in the final score: regulation, plus one if the game goes past regulation."""
    home, away = expected_regulation_goals(dist)
    return home + away + p_regulation_tie(dist)
