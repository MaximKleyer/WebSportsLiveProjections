"""Probability metrics. Brier score, win accuracy and totals MAE arrive in Phase 4."""

import numpy as np
from numpy.typing import ArrayLike

from core.eval.calibration import reliability_bins


def log_loss(predicted: ArrayLike, outcome: ArrayLike) -> float:
    """Mean negative log-likelihood of binary outcomes under the predicted probabilities."""
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if p.shape != y.shape or p.size == 0:
        raise ValueError("predicted and outcome must be non-empty and the same shape")
    if ((p < 0) | (p > 1)).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("probabilities must lie in [0, 1] and outcomes must be 0 or 1")
    tiny = np.finfo(float).eps  # keeps log() finite for predictions of exactly 0 or 1
    p = np.clip(p, tiny, 1 - tiny)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def expected_calibration_error(predicted: ArrayLike, outcome: ArrayLike, n_bins: int) -> float:
    """Count-weighted mean |observed rate - mean prediction| over equal-count bins."""
    bins = reliability_bins(predicted, outcome, n_bins)
    total = sum(item.count for item in bins)
    return sum(item.count * abs(item.observed_rate - item.mean_predicted) for item in bins) / total
