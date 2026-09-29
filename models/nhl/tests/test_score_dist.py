import numpy as np
import pytest

from core.game_model.score_dist import ScoreDist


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
