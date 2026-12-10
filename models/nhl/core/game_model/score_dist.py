"""ScoreDist: one game's regulation score distribution plus its overtime split, and its builders.

Every market probability is derived from a ScoreDist in derived.py.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, i0e, i1e, xlogy

# Numerical tolerance for "probabilities sum to one"; not a model parameter.
SUM_TOLERANCE = 1e-9
# Numerical settings of the solve for tie-inflated means; not model parameters.
_BASE_TOLERANCE = 1e-12
_BASE_MAX_ITERATIONS = 100
_HEADER = 3  # floats before the matrix in a serialized ScoreDist
_LEGACY_HEADER = 1  # before win calibration existed: p_home_ot_win only


@dataclass(frozen=True, eq=False)
class ScoreDist:
    """P[home_goals, away_goals] in regulation, P(home wins | tied after regulation), and the
    calibration of the win probability.

    Goals run 0..max_goals for each team (0-10 for the NHL); the last row and column hold
    "max_goals or more". The matrix is copied and made read-only on construction.

    The calibration is Platt scaling of the moneyline derived from the matrix and the overtime
    split: logit(p) becomes win_intercept + win_slope * logit(p). The defaults leave it as is.
    """

    p_reg: np.ndarray
    p_home_ot_win: float
    win_intercept: float = 0.0
    win_slope: float = 1.0

    def __post_init__(self) -> None:
        p_reg = np.array(self.p_reg, dtype=float)
        _validate_matrix(p_reg)
        if not 0.0 <= self.p_home_ot_win <= 1.0:
            raise ValueError(f"p_home_ot_win must be in [0, 1], got {self.p_home_ot_win}")
        if not math.isfinite(self.win_intercept) or not (math.isfinite(self.win_slope) and self.win_slope > 0):
            raise ValueError(
                f"win calibration needs a finite intercept and a positive slope, got {self.win_intercept}, {self.win_slope}"
            )
        p_reg.flags.writeable = False
        object.__setattr__(self, "p_reg", p_reg)

    @property
    def max_goals(self) -> int:
        return self.p_reg.shape[0] - 1

    def to_bytes(self) -> bytes:
        """p_home_ot_win, win_intercept and win_slope, then the matrix row by row, as float64."""
        header = [self.p_home_ot_win, self.win_intercept, self.win_slope]
        return np.concatenate([header, self.p_reg.ravel()]).astype("<f8").tobytes()

    @classmethod
    def from_bytes(cls, blob: bytes) -> "ScoreDist":
        """Also reads the older layout without calibration (two squares never differ by two)."""
        values = np.frombuffer(blob, dtype="<f8")
        size = math.isqrt(max(len(values) - _HEADER, 0))
        if size and size * size == len(values) - _HEADER:
            return cls(values[_HEADER:].reshape(size, size), *(float(value) for value in values[:_HEADER]))
        size = math.isqrt(max(len(values) - _LEGACY_HEADER, 0))
        if size and size * size == len(values) - _LEGACY_HEADER:
            return cls(values[_LEGACY_HEADER:].reshape(size, size), float(values[0]))
        raise ValueError(f"not a serialized ScoreDist: {len(values)} values")


def _validate_matrix(p_reg: np.ndarray) -> None:
    if p_reg.ndim != 2 or p_reg.shape[0] != p_reg.shape[1]:
        raise ValueError(f"p_reg must be a square matrix, got shape {p_reg.shape}")
    if not np.isfinite(p_reg).all() or (p_reg < 0).any():
        raise ValueError("p_reg must hold finite, non-negative probabilities")
    total = p_reg.sum()
    if abs(total - 1.0) > SUM_TOLERANCE:
        raise ValueError(f"p_reg must sum to 1, got {total!r}")


def bivariate_poisson(lam_home: float, lam_away: float, correlation: float, max_goals: int) -> np.ndarray:
    """Joint pmf of home = A + C, away = B + C with independent Poissons A, B, C.

    C is shared scoring (a common pace), so the correlation is positive:
    Cov = lambda_C = correlation * sqrt(lam_home * lam_away), and each margin stays Poisson.
    Scores of max_goals or more are folded into the last row and column using those exact
    Poisson marginals, so the matrix sums to one.
    """
    shared = correlation * math.sqrt(lam_home * lam_away)
    if not 0 <= shared < min(lam_home, lam_away):
        raise ValueError(f"correlation {correlation} is outside [0, sqrt(min/max lambda))")
    goals = np.arange(max_goals)
    home_only = _poisson_pmf(goals, lam_home - shared)
    away_only = _poisson_pmf(goals, lam_away - shared)
    common_goals = _poisson_pmf(goals, shared) if shared > 0 else (goals == 0).astype(float)
    inner = np.zeros((max_goals, max_goals))
    for common, weight in enumerate(common_goals):
        if weight == 0:
            break
        inner[common:, common:] += weight * np.outer(home_only[: max_goals - common], away_only[: max_goals - common])
    p = np.zeros((max_goals + 1, max_goals + 1))
    p[:max_goals, :max_goals] = inner
    p[max_goals, :max_goals] = _poisson_pmf(goals, lam_away) - inner.sum(axis=0)
    p[:max_goals, max_goals] = _poisson_pmf(goals, lam_home) - inner.sum(axis=1)
    p[max_goals, max_goals] = 1.0 - p.sum()
    return np.clip(p, 0.0, None)


def _poisson_pmf(k: np.ndarray, mu: float) -> np.ndarray:
    """scipy.stats.poisson.pmf's own formula for whole k >= 0 and mu > 0, without its argument checks."""
    return np.exp(xlogy(k, mu) - gammaln(k + 1) - mu)


def inflate_ties(p: np.ndarray, log_factor: float) -> np.ndarray:
    """Scale every tied score (the diagonal) by exp(log_factor), then renormalise.

    A Dixon-Coles-style correction for scores that draw level more often than steady scoring
    rates allow: a trailing team presses and a leading one sits back. Every other score keeps
    its proportion to the rest.
    """
    out = np.array(p, dtype=float)
    diagonal = np.arange(out.shape[0])
    out[diagonal, diagonal] *= math.exp(log_factor)
    return out / out.sum()


def regulation_scores(
    lam_home: float, lam_away: float, correlation: float, tie_inflation: float, max_goals: int
) -> np.ndarray:
    """A bivariate Poisson with inflated ties whose expected goals are still lam_home and lam_away.

    Inflating ties takes probability from every other score, and tied scores run lower than the
    rest, so on its own it would cut the expected goals. The Poisson means underneath are raised
    until the finished distribution's means are the ones asked for (`tied_poisson_bases`).
    """
    base_home, base_away = tied_poisson_bases(lam_home, lam_away, correlation, tie_inflation)
    return inflate_ties(bivariate_poisson(float(base_home), float(base_away), correlation, max_goals), tie_inflation)


def tied_poisson_bases(
    lam_home: ArrayLike, lam_away: ArrayLike, correlation: float, tie_inflation: float
) -> tuple[np.ndarray, np.ndarray]:
    """The bivariate Poisson means whose tie-inflated distribution has means (lam_home, lam_away).

    Works on arrays. With k = exp(tie_inflation), T the probability of a tie and E[home; tie] the
    expected home goals over tied scores (`tie_terms`), inflating the ties gives
    E[home] = (base + (k - 1) E[home; tie]) / (1 + (k - 1) T). A fixed-point iteration solves for
    the bases; each step removes about nine tenths of the error.
    """
    target_home, target_away = np.asarray(lam_home, dtype=float), np.asarray(lam_away, dtype=float)
    base_home, base_away = target_home.copy(), target_away.copy()
    extra = math.expm1(tie_inflation)
    if extra == 0:
        return base_home, base_away
    for _ in range(_BASE_MAX_ITERATIONS):
        tie, tied_goals = tie_terms(base_home, base_away, correlation)
        normaliser = 1 + extra * tie
        step_home = target_home - (base_home + extra * tied_goals) / normaliser
        step_away = target_away - (base_away + extra * tied_goals) / normaliser
        base_home, base_away = base_home + step_home, base_away + step_away
        if max(np.max(np.abs(step_home)), np.max(np.abs(step_away))) < _BASE_TOLERANCE:
            return base_home, base_away
    raise ValueError(f"no bivariate Poisson means reproduce these goals with tie inflation {tie_inflation}")


def tie_terms(base_home: ArrayLike, base_away: ArrayLike, correlation: float) -> tuple[np.ndarray, np.ndarray]:
    """P(tie) and E[home goals; tie] under a bivariate Poisson, in closed form. Works on arrays.

    With home = A + C and away = B + C the scores are level exactly when A = B, so with a, b
    the means of A and B and r = sqrt(a b): P(tie) = exp(-a - b) I0(2r) and
    E[A; A = B] = exp(-a - b) r I1(2r). The shared goals C add their mean times P(tie).
    """
    home, away = np.asarray(base_home, dtype=float), np.asarray(base_away, dtype=float)
    shared = correlation * np.sqrt(home * away)
    a, b = home - shared, away - shared
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError(f"correlation {correlation} leaves a team scoring fewer goals than it shares")
    root = np.sqrt(a * b)
    scale = np.exp(2 * root - a - b)  # i0e(x) = I0(x) exp(-x), and likewise i1e: they never overflow
    tie = i0e(2 * root) * scale
    return tie, i1e(2 * root) * scale * root + shared * tie


def shift_leads(p: np.ndarray, shifts: Mapping[int, Sequence[float]], level_home: float = 0.5) -> np.ndarray:
    """Move each m-goal lead's probability further: `shifts[m][k - 1]` of it to the (m + k)-goal lead.

    The leader scores k goals into an empty net. A level score (m = 0) has no leader: what moves
    goes to the home team with probability `level_home`, to the away team otherwise. Amounts come
    from the input matrix, so a shifted lead is not shifted again. A lead pushed past the last row
    or column (which holds "max_goals or more") lands on it; a leader already there stays put.
    """
    out = np.array(p, dtype=float)
    last = p.shape[0] - 1
    for lead, shares in shifts.items():
        if lead < 0 or min(shares, default=0.0) < 0 or sum(shares) > 1 + SUM_TOLERANCE:
            raise ValueError(f"lead {lead}: shares {tuple(shares)} must be non-negative and sum to at most 1")
        for low in range(last + 1 - lead):
            high = low + lead
            if high == last:
                continue
            for goals, share in enumerate(shares, start=1):
                to = min(high + goals, last)
                if lead == 0:
                    moved = share * p[low, low]
                    out[low, low] -= moved
                    out[to, low] += level_home * moved
                    out[low, to] += (1 - level_home) * moved
                    continue
                moved = share * p[high, low]  # home leads
                out[high, low] -= moved
                out[to, low] += moved
                moved = share * p[low, high]  # away leads
                out[low, high] -= moved
                out[low, to] += moved
    return out
