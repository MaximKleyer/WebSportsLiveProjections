"""Fitted rate adjustments: what the fit recovers, what the priors do, and how typical values centre it."""

import math

import numpy as np
import pytest

from core.game_model.adjustments import RateAdjustment, fit_rate_adjustment, prior_adjustment

NAMES = ("tired", "travel")
TRUE = (0.08, -0.05)
WIDE, TIGHT = (10.0, 10.0), (1e-4, 1e-4)


def simulate(n: int = 40_000, bias: float = 1.0, seed: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Goals at `expected` x bias x exp(TRUE . terms); away rows are tired twice as often as home rows."""
    rng = np.random.default_rng(seed)
    groups = np.where(np.arange(n) % 2 == 0, "home", "away")
    tired = (rng.uniform(size=n) < np.where(groups == "home", 0.1, 0.2)).astype(float)
    travel = rng.integers(0, 4, size=n).astype(float)
    terms = np.column_stack([tired, travel])
    expected = rng.uniform(2.4, 3.2, size=n)
    goals = rng.poisson(expected * bias * np.exp(terms @ np.array(TRUE)))
    return goals, expected, terms, groups


def test_recovers_the_true_coefficients() -> None:
    goals, expected, terms, groups = simulate()
    fitted = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.0, 0.0), WIDE)
    assert fitted.names == NAMES
    assert fitted.coefficients == pytest.approx(TRUE, abs=0.027)  # standard errors 0.009 and 0.003


def test_an_overall_bias_in_the_rates_goes_to_the_intercepts_not_the_coefficients() -> None:
    goals, expected, terms, groups = simulate(bias=0.9)
    fitted = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.0, 0.0), WIDE)
    assert fitted.coefficients == pytest.approx(TRUE, abs=0.027)


def test_typical_values_are_the_means_of_each_group() -> None:
    goals, expected, terms, groups = simulate()
    fitted = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.0, 0.0), WIDE)
    assert fitted.typical["home"] == pytest.approx(terms[groups == "home"].mean(axis=0))
    assert fitted.typical["away"] == pytest.approx(terms[groups == "away"].mean(axis=0))
    assert fitted.typical["away"][0] > fitted.typical["home"][0]  # away teams are tired more often


def test_a_tight_prior_holds_the_coefficients_at_its_mean() -> None:
    goals, expected, terms, groups = simulate(4000)
    fitted = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.5, -1.0), TIGHT)
    assert fitted.coefficients == pytest.approx((0.5, -1.0), abs=1e-3)


def test_a_prior_pulls_a_noisy_coefficient_toward_its_mean() -> None:
    goals, expected, terms, groups = simulate(600)
    free = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.0, 0.0), WIDE)
    held = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.0, 0.0), (0.02, 0.02))
    assert all(abs(h) < abs(f) for h, f in zip(held.coefficients, free.coefficients))


def test_a_term_that_never_varies_keeps_its_prior_mean() -> None:
    goals, expected, terms, groups = simulate(2000)
    terms[:, 1] = 0.0  # no goalie ratings yet, say
    fitted = fit_rate_adjustment(NAMES, goals, expected, terms, groups, (0.0, -1.0), (0.05, 0.5))
    assert fitted.coefficients[1] == pytest.approx(-1.0)
    assert fitted.typical["home"][1] == 0.0


def test_unknown_terms_count_as_typical() -> None:
    goals, expected, terms, groups = simulate(4000)
    holes = terms.copy()
    holes[::3, 0] = math.nan
    fitted = fit_rate_adjustment(NAMES, goals, expected, holes, groups, (0.0, 0.0), WIDE)
    known_home = ~np.isnan(holes[:, 0]) & (groups == "home")
    assert fitted.typical["home"][0] == pytest.approx(holes[known_home, 0].mean())
    unknown = fitted.log_factor((math.nan, 2.0), "home")
    assert unknown == pytest.approx(fitted.coefficients[1] * (2.0 - fitted.typical["home"][1]))

    all_unknown = np.full_like(terms, math.nan)
    nothing = fit_rate_adjustment(NAMES, goals, expected, all_unknown, groups, (0.0, -1.0), (0.05, 0.5))
    assert nothing.coefficients == pytest.approx((0.0, -1.0))
    assert nothing.log_factor((math.nan, math.nan), "away") == 0.0


def test_log_factor_by_hand() -> None:
    adjustment = RateAdjustment(NAMES, (0.1, -0.2), {"home": (0.25, 1.0), "away": (0.5, 1.5)})
    assert adjustment.log_factor((1.0, 3.0), "home") == pytest.approx(0.1 * 0.75 - 0.2 * 2.0)
    assert adjustment.log_factor((1.0, 3.0), "away") == pytest.approx(0.1 * 0.5 - 0.2 * 1.5)
    assert adjustment.log_factor((0.25, 1.0), "home") == pytest.approx(0.0)  # the typical game is not adjusted
    assert adjustment.log_factor((1.0, 3.0), "elsewhere") == pytest.approx(0.1 - 0.6)  # no typical values: zero


def test_prior_adjustment_is_the_prior_means_with_nothing_typical() -> None:
    adjustment = prior_adjustment(NAMES, (0.0, -1.0))
    assert adjustment.coefficients == (0.0, -1.0)
    assert adjustment.log_factor((1.0, 0.04), "home") == pytest.approx(-0.04)


@pytest.mark.parametrize(
    ("goals", "expected", "terms", "groups", "prior_mean", "prior_sd", "message"),
    [
        ([], [], [], [], (0.0, 0.0), WIDE, "non-empty"),
        ([1, 2], [2.0], [[0, 0], [0, 0]], ["home", "away"], (0.0, 0.0), WIDE, "same length"),
        ([1, 2], [2.0, 0.0], [[0, 0], [0, 0]], ["home", "away"], (0.0, 0.0), WIDE, "positive"),
        ([1, 2], [2.0, 2.0], [[0, 0], [0, 0]], ["home", "away"], (0.0, 0.0), (0.0, 1.0), "positive"),
        ([1, 2], [2.0, 2.0], [[0, 0], [0, 0]], ["home", "away"], (0.0,), WIDE, "one prior"),
    ],
)
def test_bad_input_is_rejected(goals, expected, terms, groups, prior_mean, prior_sd, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fit_rate_adjustment(NAMES, goals, expected, terms, groups, prior_mean, prior_sd)


def test_the_wrong_number_of_terms_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected 2 terms"):
        prior_adjustment(NAMES, (0.0, 0.0)).log_factor((1.0,), "home")
    with pytest.raises(ValueError, match="one prior mean"):
        prior_adjustment(NAMES, (0.0,))
