"""Forecast metrics: log loss, Brier score, accuracy and ECE for probabilities, MAE for totals."""

import math

import numpy as np
from numpy.typing import ArrayLike

from core.eval.calibration import equal_count_bins, reliability_bins


def log_loss(predicted: ArrayLike, outcome: ArrayLike) -> float:
    """Mean negative log-likelihood of binary outcomes under the predicted probabilities."""
    p, y = _binary(predicted, outcome)
    tiny = np.finfo(float).eps  # keeps log() finite for predictions of exactly 0 or 1
    p = np.clip(p, tiny, 1 - tiny)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def brier_score(predicted: ArrayLike, outcome: ArrayLike) -> float:
    """Mean squared difference between the predicted probability and the 0/1 outcome."""
    p, y = _binary(predicted, outcome)
    return float(np.mean((p - y) ** 2))


def accuracy(predicted: ArrayLike, outcome: ArrayLike) -> float:
    """Share of outcomes on the side the prediction favours; a prediction of exactly 0.5 scores half."""
    p, y = _binary(predicted, outcome)
    return float(np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == (y == 1))))


def expected_calibration_error(predicted: ArrayLike, outcome: ArrayLike, n_bins: int) -> float:
    """Count-weighted mean |observed rate - mean prediction| over equal-count bins."""
    bins = reliability_bins(predicted, outcome, n_bins)
    total = sum(item.count for item in bins)
    return sum(item.count * abs(item.observed_rate - item.mean_predicted) for item in bins) / total


def calibration_noise(predicted: ArrayLike, n_bins: int) -> float:
    """The ECE to expect from sampling noise alone, if every prediction were exactly right.

    A bin of n outcomes drawn from its predictions has an observed rate with standard deviation
    sqrt(sum p (1 - p)) / n, and the mean absolute value of a normal deviate is sqrt(2 / pi) of
    its standard deviation. An ECE near this value is indistinguishable from perfect calibration.
    """
    p = np.asarray(predicted, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("predicted must be a non-empty 1-D array")
    spread = sum(math.sqrt(float(np.sum(p[chunk] * (1 - p[chunk])))) for chunk in equal_count_bins(p, n_bins))
    return math.sqrt(2 / math.pi) * spread / p.size


def mean_absolute_error(predicted: ArrayLike, actual: ArrayLike) -> float:
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(actual, dtype=float)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("predicted and actual must be non-empty and the same shape")
    return float(np.mean(np.abs(x - y)))


def _binary(predicted: ArrayLike, outcome: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if p.shape != y.shape or p.size == 0:
        raise ValueError("predicted and outcome must be non-empty and the same shape")
    if ((p < 0) | (p > 1)).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("probabilities must lie in [0, 1] and outcomes must be 0 or 1")
    return p, y
