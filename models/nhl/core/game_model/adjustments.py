"""Fitted multiplicative adjustments to a scoring rate.

An adjusted rate is rate * exp(sum of coefficient * (term - typical term)). The rate being
adjusted was itself estimated from games played in the usual mix of situations, so only a
departure from the typical value of a term moves it. "Typical" is the term's mean over the games
the coefficients were fit on, kept per group (for example: the home team attacking, the away
team attacking), because the groups meet different situations.

The coefficients are fit by Poisson regression of goals on the terms, with the unadjusted rate as
exposure and one intercept per group. The intercepts soak up any overall bias in the rates and
are then dropped. Each coefficient has a normal prior (a ridge penalty around the prior mean):
one season holds few games of any one situation, and an unpenalized fit would chase their noise.
With nothing to fit on, the coefficients are the prior means.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

# Numerical settings of the Newton solve; not model parameters.
_TOLERANCE = 1e-10
_MAX_ITERATIONS = 50


class AdjustmentError(RuntimeError):
    """The adjustment coefficients could not be fit."""


@dataclass(frozen=True)
class RateAdjustment:
    names: tuple[str, ...]
    coefficients: tuple[float, ...]
    typical: Mapping[str, tuple[float, ...]] = field(default_factory=dict)  # group -> mean of each term

    def log_factor(self, terms: Sequence[float], group: str) -> float:
        """Log of the multiplier for one rate. A term that is unknown (NaN) counts as typical."""
        if len(terms) != len(self.names):
            raise ValueError(f"expected {len(self.names)} terms, got {len(terms)}")
        typical = self.typical.get(group, (0.0,) * len(self.names))
        return sum(
            coefficient * (term - usual)
            for coefficient, term, usual in zip(self.coefficients, terms, typical)
            if not math.isnan(term)
        )


def prior_adjustment(names: Sequence[str], prior_mean: Sequence[float]) -> RateAdjustment:
    """The adjustment before anything has been fit: the prior means, and typical terms of zero."""
    if len(prior_mean) != len(names):
        raise ValueError("one prior mean per term")
    return RateAdjustment(tuple(names), tuple(float(mean) for mean in prior_mean))


def fit_rate_adjustment(
    names: Sequence[str],
    goals: Sequence[float],
    expected: Sequence[float],
    terms: Sequence[Sequence[float]],
    groups: Sequence[str],
    prior_mean: Sequence[float],
    prior_sd: Sequence[float],
) -> RateAdjustment:
    """Penalized Poisson fit of `goals` on `terms`, one row per rate, with exposure `expected`.

    `terms` may hold NaN where a term is unknown; such a value is replaced by its group's mean, so
    it neither moves that row nor the coefficient. A term that never varies keeps its prior mean.
    """
    y = np.asarray(goals, dtype=float)
    exposure = np.asarray(expected, dtype=float)
    x = np.asarray(terms, dtype=float).reshape(len(y), len(names))
    labels = np.asarray(groups)
    mean, sd = np.asarray(prior_mean, dtype=float), np.asarray(prior_sd, dtype=float)
    if len(y) == 0 or not (len(exposure) == len(labels) == len(y)):
        raise ValueError("goals, expected, terms and groups must be non-empty and the same length")
    if mean.shape != (len(names),) or sd.shape != (len(names),):
        raise ValueError("one prior mean and one prior sd per term")
    if (exposure <= 0).any() or (sd <= 0).any():
        raise ValueError("expected rates and prior sds must be positive")
    present = sorted(set(labels.tolist()))
    typical = {}
    centred = np.zeros_like(x)
    for group in present:
        rows = labels == group
        known = ~np.isnan(x[rows])
        means = np.where(known.any(axis=0), np.nansum(x[rows], axis=0) / np.maximum(known.sum(axis=0), 1), 0.0)
        typical[group] = tuple(means.tolist())
        centred[rows] = np.where(known, x[rows] - means, 0.0)
    intercepts = np.column_stack([labels == group for group in present]).astype(float)
    design = np.hstack([intercepts, centred])
    centre = np.concatenate([np.zeros(len(present)), mean])
    precision = np.concatenate([np.zeros(len(present)), sd**-2.0])
    theta = _newton(y, np.log(exposure), design, centre, precision)
    return RateAdjustment(tuple(names), tuple(theta[len(present):].tolist()), typical)


def _newton(
    y: np.ndarray, offset: np.ndarray, design: np.ndarray, centre: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """Newton-Raphson for a Poisson log-likelihood plus normal priors (concave)."""
    theta = centre.copy()
    for _ in range(_MAX_ITERATIONS):
        mean = np.exp(offset + design @ theta)
        gradient = design.T @ (y - mean) - precision * (theta - centre)
        hessian = (design.T * mean) @ design + np.diag(precision)
        step = np.linalg.solve(hessian, gradient)
        theta = theta + step
        if np.max(np.abs(step)) < _TOLERANCE:
            return theta
    raise AdjustmentError(f"rate adjustments did not converge in {_MAX_ITERATIONS} iterations")
