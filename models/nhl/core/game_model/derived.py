"""Market probabilities from a ScoreDist. This is the only module that computes them.

The final score. A game tied after regulation is decided by exactly one goal in the final
score (the overtime goal, or +1 for the shootout winner), so it ends k + 1 to k. The
moneyline, the puck line and the total are all read off the final-score distribution, graded
as core.betting.markets grades a bet.

Calibration. The ScoreDist carries Platt scaling for its moneyline. It is applied to the whole
final-score distribution: every home-win score is scaled by p_calibrated / p_uncalibrated and
every away-win score by (1 - p_calibrated) / (1 - p_uncalibrated). That is the smallest change
(in Kullback-Leibler terms) that gives the calibrated moneyline, and it leaves the shape of each
side's wins alone, so the puck line and the total agree with the moneyline.

The last row and column of the regulation matrix hold "max_goals or more" and are read as
exactly max_goals. That can be a few tenths of a percent of the probability for a high-scoring
team, but for lines well inside max_goals (every NHL line, with max_goals 10) it moves market
probabilities by a few millionths. Expected goals read that way come out low by about a
thousandth of a goal.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit

from core.betting.markets import MONEYLINE, margin
from core.game_model.score_dist import ScoreDist


@dataclass(frozen=True)
class Outcome:
    """How a bet on one side of a market ends. The three sum to one."""

    win: float
    push: float
    loss: float

    @property
    def win_if_decided(self) -> float:
        """P(win) given the bet does not push: a push returns the stake."""
        return self.win / (self.win + self.loss)


def p_home_regulation_win(dist: ScoreDist) -> float:
    """Uncalibrated, from the regulation matrix."""
    return float(np.tril(dist.p_reg, k=-1).sum())


def p_away_regulation_win(dist: ScoreDist) -> float:
    """Uncalibrated, from the regulation matrix."""
    return float(np.triu(dist.p_reg, k=1).sum())


def p_regulation_tie(dist: ScoreDist) -> float:
    """P(overtime): uncalibrated, from the regulation matrix."""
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


def final_scores(dist: ScoreDist) -> np.ndarray:
    """P[home final, away final], overtime and shootout included, calibrated.

    One row and column larger than the regulation matrix: a tie at max_goals ends one above it.
    """
    size = dist.max_goals + 1
    scores = np.zeros((size + 1, size + 1))
    scores[:size, :size] = dist.p_reg
    ties = np.diag(dist.p_reg).copy()
    level = np.arange(size)
    scores[level, level] = 0.0
    scores[level + 1, level] += ties * dist.p_home_ot_win
    scores[level, level + 1] += ties * (1 - dist.p_home_ot_win)
    raw = p_home_win_uncalibrated(dist)
    calibrated = p_home_win(dist)
    if calibrated != raw and 0 < raw < 1:
        home_wins = np.tril(np.ones_like(scores, dtype=bool), k=-1)
        scores = np.where(home_wins, scores * (calibrated / raw), scores * ((1 - calibrated) / (1 - raw)))
    return scores


def market_outcome(dist: ScoreDist, market: str, side: str, line: float | None) -> Outcome:
    """Win, push and loss probabilities of a bet on `side` of `market` at `line`."""
    scores = final_scores(dist)
    home, away = np.indices(scores.shape)
    ahead = margin(market, side, line, home, away)
    win, push = float(scores[ahead > 0].sum()), float(scores[ahead == 0].sum())
    if market == MONEYLINE:
        return Outcome(win, 0.0, 1.0 - win)
    return Outcome(win, push, max(1.0 - win - push, 0.0))


def p_home_puck_line(dist: ScoreDist, handicap: float) -> float:
    """P(home covers giving `handicap` goals), e.g. 1.5: home wins by two or more."""
    return market_outcome(dist, "puckline", "home", -handicap).win


def expected_regulation_goals(dist: ScoreDist) -> tuple[float, float]:
    """Uncalibrated, from the regulation matrix."""
    goals = np.arange(dist.max_goals + 1)
    return float(dist.p_reg.sum(axis=1) @ goals), float(dist.p_reg.sum(axis=0) @ goals)


def expected_total(dist: ScoreDist) -> float:
    """Expected goals in the final score, calibrated: overtime and shootout winners get one more."""
    scores = final_scores(dist)
    home, away = np.indices(scores.shape)
    return float((scores * (home + away)).sum())
