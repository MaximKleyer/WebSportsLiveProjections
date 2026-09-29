"""ScoreDist: one game's regulation score distribution plus its overtime split.

Every market probability is derived from a ScoreDist in derived.py. The builders
(bivariate Poisson, empty-net and OT adjustments) arrive in Phases 3 and 5.
"""

from dataclasses import dataclass

import numpy as np

# Numerical tolerance for "probabilities sum to one"; not a model parameter.
SUM_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class ScoreDist:
    """P[home_goals, away_goals] in regulation, and P(home wins | tied after regulation).

    Goals run 0..max_goals for each team (0-10 for the NHL). The matrix is copied and
    made read-only on construction.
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


def _validate_matrix(p_reg: np.ndarray) -> None:
    if p_reg.ndim != 2 or p_reg.shape[0] != p_reg.shape[1]:
        raise ValueError(f"p_reg must be a square matrix, got shape {p_reg.shape}")
    if not np.isfinite(p_reg).all() or (p_reg < 0).any():
        raise ValueError("p_reg must hold finite, non-negative probabilities")
    total = p_reg.sum()
    if abs(total - 1.0) > SUM_TOLERANCE:
        raise ValueError(f"p_reg must sum to 1, got {total!r}")
