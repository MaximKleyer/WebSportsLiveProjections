"""Calibration: reliability bins, and Platt scaling of a probability forecast."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logit

from core.game_model.derived import platt_scale

# Numerical settings of the Platt fit; not model parameters.
_SOLVER_TOLERANCE = 1e-10
_SOLVER_MAX_ITERATIONS = 1000


@dataclass(frozen=True)
class ReliabilityBin:
    count: int
    mean_predicted: float
    observed_rate: float


@dataclass(frozen=True)
class PlattScaling:
    """logit(p) -> intercept + slope * logit(p). The default changes nothing."""

    intercept: float = 0.0
    slope: float = 1.0

    def apply(self, predicted: ArrayLike) -> np.ndarray:
        return platt_scale(predicted, self.intercept, self.slope)


class CalibrationError(ValueError):
    """The forecasts cannot be Platt-scaled."""


def fit_platt(predicted: ArrayLike, outcome: ArrayLike) -> PlattScaling:
    """Maximum-likelihood Platt scaling of `predicted` against binary outcomes.

    A logistic regression of the outcome on logit(predicted), with no penalty. Fit it on
    forecasts made before the ones it will be applied to.
    """
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(outcome)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("predicted and outcome must be 1-D arrays of the same length")
    if ((p <= 0) | (p >= 1)).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("probabilities must lie strictly inside (0, 1) and outcomes must be 0 or 1")
    if len(np.unique(y)) < 2 or np.ptp(p) == 0:
        raise CalibrationError("Platt scaling needs both outcomes and more than one distinct prediction")
    from sklearn.linear_model import LogisticRegression  # here, not at the top: it takes most of a second to load

    model = LogisticRegression(C=np.inf, tol=_SOLVER_TOLERANCE, max_iter=_SOLVER_MAX_ITERATIONS)
    model.fit(logit(p).reshape(-1, 1), y.astype(int))
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        raise CalibrationError(f"Platt slope {slope:.3f} is not positive: the forecasts point the wrong way")
    return PlattScaling(float(model.intercept_[0]), slope)


def equal_count_bins(predicted: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Row positions of each non-empty bin, in increasing order of predicted probability."""
    order = np.argsort(predicted, kind="stable")
    return [chunk for chunk in np.array_split(order, n_bins) if len(chunk)]


def reliability_bins(predicted: ArrayLike, outcome: ArrayLike, n_bins: int) -> list[ReliabilityBin]:
    """Equal-count bins of predictions, in increasing order of predicted probability."""
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("predicted and outcome must be 1-D arrays of the same length")
    return [
        ReliabilityBin(len(chunk), float(p[chunk].mean()), float(y[chunk].mean()))
        for chunk in equal_count_bins(p, n_bins)
    ]
