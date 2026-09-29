"""ScoreDist: one game's regulation score distribution plus its overtime split, and its builders.

Every market probability is derived from a ScoreDist in derived.py.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

# Numerical tolerance for "probabilities sum to one"; not a model parameter.
SUM_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class ScoreDist:
    """P[home_goals, away_goals] in regulation, and P(home wins | tied after regulation).

    Goals run 0..max_goals for each team (0-10 for the NHL); the last row and column hold
    "max_goals or more". The matrix is copied and made read-only on construction.
    """

    p_reg: np.ndarray
    p_home_ot_win: float

    def __post_init__(self) -> None:
        p_reg = np.array(self.p_reg, dtype=float)
        _validate_matrix(p_reg)
        if not 0.0 <= self.p_home_ot_win <= 1.0:
            raise ValueError(f"p_home_ot_win must be in [0, 1], got {self.p_home_ot_win}")
        p_reg.flags.writeable = False
        object.__setattr__(self, "p_reg", p_reg)

    @property
    def max_goals(self) -> int:
        return self.p_reg.shape[0] - 1

    def to_bytes(self) -> bytes:
        """p_home_ot_win followed by the matrix, row by row, as float64."""
        return np.concatenate([[self.p_home_ot_win], self.p_reg.ravel()]).astype("<f8").tobytes()

    @classmethod
    def from_bytes(cls, blob: bytes) -> "ScoreDist":
        values = np.frombuffer(blob, dtype="<f8")
        size = math.isqrt(len(values) - 1)
        return cls(values[1:].reshape(size, size), float(values[0]))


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
    home_only = poisson.pmf(goals, lam_home - shared)
    away_only = poisson.pmf(goals, lam_away - shared)
    inner = np.zeros((max_goals, max_goals))
    for common in range(max_goals):
        weight = poisson.pmf(common, shared) if shared > 0 else float(common == 0)
        if weight == 0:
            break
        inner[common:, common:] += weight * np.outer(home_only[: max_goals - common], away_only[: max_goals - common])
    p = np.zeros((max_goals + 1, max_goals + 1))
    p[:max_goals, :max_goals] = inner
    p[max_goals, :max_goals] = poisson.pmf(goals, lam_away) - inner.sum(axis=0)
    p[:max_goals, max_goals] = poisson.pmf(goals, lam_home) - inner.sum(axis=1)
    p[max_goals, max_goals] = 1.0 - p.sum()
    return np.clip(p, 0.0, None)


def shift_leads(p: np.ndarray, shifts: Mapping[int, float]) -> np.ndarray:
    """Move `shifts[m]` of each m-goal lead's probability to the (m + 1)-goal lead.

    The leader scores into an empty net. Amounts come from the input matrix, so a shifted lead is
    not shifted again; a leader already at the last row or column stays put.
    """
    out = p.copy()
    last = p.shape[0] - 1
    for lead, share in shifts.items():
        for low in range(last + 1 - lead):
            high = low + lead
            if high < last:
                moved = share * p[high, low]  # home leads
                out[high, low] -= moved
                out[high + 1, low] += moved
                moved = share * p[low, high]  # away leads
                out[low, high] -= moved
                out[low, high + 1] += moved
    return out
