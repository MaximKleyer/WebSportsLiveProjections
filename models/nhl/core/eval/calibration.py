"""Calibration: reliability bins now; Platt scaling of win probability arrives in Phase 5."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ReliabilityBin:
    count: int
    mean_predicted: float
    observed_rate: float


def reliability_bins(predicted: ArrayLike, outcome: ArrayLike, n_bins: int) -> list[ReliabilityBin]:
    """Equal-count bins of predictions, in increasing order of predicted probability."""
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("predicted and outcome must be 1-D arrays of the same length")
    order = np.argsort(p, kind="stable")
    return [
        ReliabilityBin(len(chunk), float(p[chunk].mean()), float(y[chunk].mean()))
        for chunk in np.array_split(order, n_bins)
        if len(chunk)
    ]
