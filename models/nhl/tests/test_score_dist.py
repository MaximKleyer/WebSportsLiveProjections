import numpy as np
import pytest
from scipy.stats import poisson

from core.game_model.score_dist import ScoreDist, bivariate_poisson, shift_leads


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


def test_bytes_round_trip() -> None:
    dist = ScoreDist(bivariate_poisson(3.1, 2.6, 0.05, 10), p_home_ot_win=0.53)
    copy = ScoreDist.from_bytes(dist.to_bytes())
    assert np.array_equal(copy.p_reg, dist.p_reg)
    assert copy.p_home_ot_win == dist.p_home_ot_win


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


def test_shift_leads_by_hand() -> None:
    p = np.full((3, 3), 1 / 9)
    shifted = shift_leads(p, {1: 0.5})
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
    shifted = shift_leads(p, {1: 1.0, 2: 1.0})  # a 1-goal lead becomes 2, and stops there
    assert shifted[2, 0] == pytest.approx(1.0)
    assert shifted[3, 0] == 0.0
