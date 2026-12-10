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

Results. Standings need more than the final score: how the game was decided (regulation,
overtime or shootout). `result_probabilities` splits the final-score distribution that way,
calibrated the same way, for the season simulation.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit

from core.betting.markets import MONEYLINE, margin
from core.game_model.score_dist import SUM_TOLERANCE, ScoreDist

END_TYPES = ("REG", "OT", "SO")  # how a game is decided, as `games.end_type` spells it; results code them by position
REGULATION, OVERTIME, SHOOTOUT = range(len(END_TYPES))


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
    return _calibrated(dist, scores, np.tril(np.ones_like(scores, dtype=bool), k=-1))


def _calibrated(dist: ScoreDist, p: np.ndarray, home_wins: np.ndarray) -> np.ndarray:
    """Scale the home-win entries of `p` by p_calibrated / p_uncalibrated, the rest by the complement's ratio."""
    raw = p_home_win_uncalibrated(dist)
    calibrated = p_home_win(dist)
    if calibrated != raw and 0 < raw < 1:
        return np.where(home_wins, p * (calibrated / raw), p * ((1 - calibrated) / (1 - raw)))
    return p


@dataclass(frozen=True, eq=False)
class Results:
    """Every way a game can finish, one entry each: its final score and how it was decided."""

    home: np.ndarray  # final home goals
    away: np.ndarray  # final away goals
    end: np.ndarray  # REGULATION, OVERTIME or SHOOTOUT

    @property
    def home_won(self) -> np.ndarray:
        return self.home > self.away


@lru_cache
def results(max_goals: int) -> Results:
    """The results of a game with regulation goals 0..max_goals each, in a fixed order.

    First every untied regulation score, row by row; then, for each tied score k in turn, home
    wins k + 1 to k in overtime, home wins in a shootout, away wins in overtime, away wins in a
    shootout.
    """
    size = max_goals + 1
    home, away = np.indices((size, size))
    decided = home != away
    level = np.arange(size)
    tied = ((level + 1, level, OVERTIME), (level + 1, level, SHOOTOUT), (level, level + 1, OVERTIME),
            (level, level + 1, SHOOTOUT))
    layout = Results(
        home=np.concatenate([home[decided], *(scored for scored, _, _ in tied)]),
        away=np.concatenate([away[decided], *(conceded for _, conceded, _ in tied)]),
        end=np.concatenate([np.full(int(decided.sum()), REGULATION), *(np.full(size, end) for _, _, end in tied)]),
    )
    for values in (layout.home, layout.away, layout.end):
        values.flags.writeable = False
    return layout


def result_probabilities(dist: ScoreDist, p_shootout: float, p_home_shootout: float) -> np.ndarray:
    """P of each of `results(dist.max_goals)`, calibrated as `final_scores` is.

    `p_shootout` is P(a game tied after regulation is decided by a shootout), zero where there
    are none (the playoffs); `p_home_shootout` is P(home wins the shootout). Home shootout wins
    are part of `dist.p_home_ot_win` and the rest of it was won in overtime, so the two can never
    ask for more shootout wins than the overtime split holds.
    """
    home_shootout = p_shootout * p_home_shootout
    away_shootout = p_shootout * (1 - p_home_shootout)
    home_overtime = dist.p_home_ot_win - home_shootout
    away_overtime = 1 - dist.p_home_ot_win - away_shootout
    if min(home_overtime, away_overtime) < -SUM_TOLERANCE:
        raise ValueError(
            f"shootouts ({p_shootout}, home wins {p_home_shootout}) exceed the overtime split {dist.p_home_ot_win}"
        )
    size = dist.max_goals + 1
    home, away = np.indices((size, size))
    ties = np.diag(dist.p_reg)
    p = np.concatenate([
        dist.p_reg[home != away],
        ties * max(home_overtime, 0.0),
        ties * home_shootout,
        ties * max(away_overtime, 0.0),
        ties * away_shootout,
    ])
    return _calibrated(dist, p, results(dist.max_goals).home_won)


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


def expected_score(dist: ScoreDist) -> tuple[float, float]:
    """Expected (home, away) goals in the final score, calibrated: an overtime or shootout winner gets one more."""
    scores = final_scores(dist)
    home, away = np.indices(scores.shape)
    return float((scores * home).sum()), float((scores * away).sum())


def expected_total(dist: ScoreDist) -> float:
    """Expected goals in the final score, calibrated: overtime and shootout winners get one more."""
    scores = final_scores(dist)
    home, away = np.indices(scores.shape)
    return float((scores * (home + away)).sum())
