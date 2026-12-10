import numpy as np
import pytest
from scipy.stats import poisson

from core.game_model.score_dist import (
    ScoreDist,
    bivariate_poisson,
    inflate_ties,
    regulation_scores,
    shift_leads,
    tie_terms,
    tied_poisson_bases,
)


def uniform(size: int = 11) -> np.ndarray:
    return np.full((size, size), 1 / size**2)


def test_valid_distribution() -> None:
    dist = ScoreDist(p_reg=uniform(), p_home_ot_win=0.52)
    assert dist.max_goals == 10
    assert dist.p_reg.sum() == pytest.approx(1.0)


def test_matrix_is_copied_and_read_only() -> None:
    source = uniform()
    dist = ScoreDist(p_reg=source, p_home_ot_win=0.5)
    source[0, 0] = 5.0
    assert dist.p_reg[0, 0] == pytest.approx(1 / 121)
    with pytest.raises(ValueError, match="read-only"):
        dist.p_reg[0, 0] = 0.0


@pytest.mark.parametrize(
    ("p_reg", "p_home_ot_win", "message"),
    [
        (np.full((11, 10), 1 / 110), 0.5, "square"),
        (np.full(121, 1 / 121), 0.5, "square"),
        (uniform() * 0.99, 0.5, "sum to 1"),
        (np.where(np.eye(11, dtype=bool), -1 / 121, 12 / (121 * 10)), 0.5, "non-negative"),
        (np.where(np.eye(11, dtype=bool), np.nan, 1 / 110), 0.5, "finite"),
        (uniform(), 1.2, "p_home_ot_win"),
        (uniform(), float("nan"), "p_home_ot_win"),
    ],
)
def test_invalid_distributions_are_rejected(p_reg: np.ndarray, p_home_ot_win: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ScoreDist(p_reg=p_reg, p_home_ot_win=p_home_ot_win)


@pytest.mark.parametrize(("intercept", "slope"), [(0.0, 0.0), (0.0, -1.2), (float("nan"), 1.0), (0.1, float("inf"))])
def test_win_calibration_needs_a_finite_intercept_and_a_positive_slope(intercept: float, slope: float) -> None:
    with pytest.raises(ValueError, match="win calibration"):
        ScoreDist(uniform(), 0.5, win_intercept=intercept, win_slope=slope)


def test_win_calibration_defaults_to_none() -> None:
    dist = ScoreDist(uniform(), 0.5)
    assert (dist.win_intercept, dist.win_slope) == (0.0, 1.0)


def test_bytes_round_trip() -> None:
    dist = ScoreDist(bivariate_poisson(3.1, 2.6, 0.05, 10), p_home_ot_win=0.53, win_intercept=-0.04, win_slope=1.15)
    copy = ScoreDist.from_bytes(dist.to_bytes())
    assert np.array_equal(copy.p_reg, dist.p_reg)
    assert (copy.p_home_ot_win, copy.win_intercept, copy.win_slope) == (0.53, -0.04, 1.15)


def test_bytes_written_before_calibration_existed_still_load() -> None:
    p_reg = bivariate_poisson(3.1, 2.6, 0.05, 10)
    legacy = np.concatenate([[0.53], p_reg.ravel()]).astype("<f8").tobytes()  # p_home_ot_win, then the matrix
    dist = ScoreDist.from_bytes(legacy)
    assert np.array_equal(dist.p_reg, p_reg)
    assert (dist.p_home_ot_win, dist.win_intercept, dist.win_slope) == (0.53, 0.0, 1.0)


@pytest.mark.parametrize("floats", [0, 1, 3, 6, 120])  # neither 3 + n x n nor the older 1 + n x n
def test_bytes_of_the_wrong_length_are_rejected(floats: int) -> None:
    with pytest.raises(ValueError, match="not a serialized ScoreDist"):
        ScoreDist.from_bytes(np.zeros(floats).astype("<f8").tobytes())


def test_independent_goals_are_a_product_of_poissons() -> None:
    p = bivariate_poisson(3.0, 2.5, correlation=0.0, max_goals=10)
    goals = np.arange(10)
    assert p[:10, :10] == pytest.approx(np.outer(poisson.pmf(goals, 3.0), poisson.pmf(goals, 2.5)))


@pytest.mark.parametrize("correlation", [0.0, 0.1])
def test_bivariate_poisson_sums_to_one_with_exact_poisson_margins(correlation: float) -> None:
    p = bivariate_poisson(3.2, 2.7, correlation, max_goals=10)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    goals = np.arange(10)
    assert p.sum(axis=1)[:10] == pytest.approx(poisson.pmf(goals, 3.2))
    assert p.sum(axis=0)[:10] == pytest.approx(poisson.pmf(goals, 2.7))
    assert p[10, :].sum() == pytest.approx(poisson.sf(9, 3.2))  # the "10 or more" home row


def test_correlation_sets_the_covariance() -> None:
    lam_home, lam_away, rho = 2.0, 1.5, 0.2
    p = bivariate_poisson(lam_home, lam_away, rho, max_goals=40)  # negligible tail at these means
    goals = np.arange(41)
    mean_home, mean_away = p.sum(axis=1) @ goals, p.sum(axis=0) @ goals
    covariance = goals @ p @ goals - mean_home * mean_away
    assert covariance == pytest.approx(rho * np.sqrt(lam_home * lam_away), rel=1e-6)


def test_correlation_must_leave_positive_individual_scoring() -> None:
    with pytest.raises(ValueError, match="correlation"):
        bivariate_poisson(3.0, 1.0, correlation=0.9, max_goals=10)


def test_inflate_ties_by_hand() -> None:
    p = np.array([[0.2, 0.1], [0.3, 0.4]])
    inflated = inflate_ties(p, np.log(2.0))
    # Ties 0.2 and 0.4 double to 0.4 and 0.8; everything is then divided by 1.6.
    assert inflated == pytest.approx(np.array([[0.4, 0.1], [0.3, 0.8]]) / 1.6)
    assert inflated[1, 0] / inflated[0, 1] == pytest.approx(3.0)  # other scores keep their proportions
    assert inflate_ties(p, 0.0) == pytest.approx(p)
    assert np.array_equal(p, np.array([[0.2, 0.1], [0.3, 0.4]]))  # the input is not changed


@pytest.mark.parametrize("correlation", [0.0, 0.1])
def test_tie_terms_match_the_matrix(correlation: float) -> None:
    lam_home, lam_away = np.array([3.1, 2.4]), np.array([2.6, 3.3])
    tie, tied_home_goals = tie_terms(lam_home, lam_away, correlation)
    matrices = [bivariate_poisson(h, a, correlation, 40) for h, a in zip(lam_home, lam_away)]
    assert tie == pytest.approx([np.trace(p) for p in matrices], rel=1e-9)
    assert tied_home_goals == pytest.approx([np.arange(41) @ np.diag(p) for p in matrices], rel=1e-9)


@pytest.mark.parametrize(("correlation", "inflation"), [(0.0, 0.4), (0.05, 0.4), (0.05, -0.3)])
def test_regulation_scores_inflate_ties_and_keep_both_means(correlation: float, inflation: float) -> None:
    p = regulation_scores(3.2, 2.7, correlation, inflation, max_goals=40)
    goals = np.arange(41)
    assert p.sum() == pytest.approx(1.0)
    assert (p.sum(axis=1) @ goals, p.sum(axis=0) @ goals) == pytest.approx((3.2, 2.7), abs=1e-9)
    plain_tie = np.trace(bivariate_poisson(3.2, 2.7, correlation, 40))
    assert (np.trace(p) > plain_tie) == (inflation > 0)


def test_without_inflation_the_bases_are_the_means() -> None:
    bases = tied_poisson_bases(np.array([3.2, 2.5]), np.array([2.7, 3.0]), 0.05, 0.0)
    assert [base.tolist() for base in bases] == [[3.2, 2.5], [2.7, 3.0]]
    assert np.array_equal(regulation_scores(3.2, 2.7, 0.05, 0.0, 10), bivariate_poisson(3.2, 2.7, 0.05, 10))


def test_shift_leads_by_hand() -> None:
    p = np.full((3, 3), 1 / 9)
    shifted = shift_leads(p, {1: (0.5,)})
    # 1-0 and 0-1 give half their mass to 2-0 and 0-2; 2-1 and 1-2 are already at the last row/column.
    expected = np.full((3, 3), 1 / 9)
    expected[1, 0] -= 1 / 18
    expected[2, 0] += 1 / 18
    expected[0, 1] -= 1 / 18
    expected[0, 2] += 1 / 18
    assert shifted == pytest.approx(expected)
    assert shifted.sum() == pytest.approx(1.0)


def test_shift_leads_does_not_cascade() -> None:
    p = np.zeros((5, 5))
    p[1, 0] = 1.0
    shifted = shift_leads(p, {1: (1.0,), 2: (1.0,)})  # a 1-goal lead becomes 2, and stops there
    assert shifted[2, 0] == pytest.approx(1.0)
    assert shifted[3, 0] == 0.0


def test_a_lead_can_grow_by_two() -> None:
    p = np.zeros((6, 6))
    p[1, 0] = p[2, 4] = 0.5  # home leads 1-0; away leads 4-2
    shifted = shift_leads(p, {1: (0.5, 0.25), 2: (0.2, 0.1)})
    assert (shifted[1, 0], shifted[2, 0], shifted[3, 0]) == pytest.approx((0.125, 0.25, 0.125))
    assert (shifted[2, 4], shifted[2, 5]) == pytest.approx((0.35, 0.15))  # 4-2 to 5-2 and 6-2: both "5 or more"
    assert shifted.sum() == pytest.approx(1.0)


def test_a_level_score_goes_to_home_or_away() -> None:
    p = np.zeros((4, 4))
    p[1, 1] = 1.0
    shifted = shift_leads(p, {0: (0.3, 0.1)}, level_home=0.75)
    assert shifted[1, 1] == pytest.approx(0.6)
    assert (shifted[2, 1], shifted[3, 1]) == pytest.approx((0.225, 0.075))  # home wins 2-1, 3-1
    assert (shifted[1, 2], shifted[1, 3]) == pytest.approx((0.075, 0.025))


@pytest.mark.parametrize("shares", [(0.7, 0.4), (-0.1,)])
def test_shift_shares_must_be_probabilities(shares: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="shares"):
        shift_leads(np.full((3, 3), 1 / 9), {1: shares})
