"""derived.py against hand-computed cases (CLAUDE.md rule 5)."""

import numpy as np
import pytest

from core.game_model import derived
from core.game_model.score_dist import ScoreDist

# Rows are home goals 0-2, columns away goals 0-2.
MATRIX = np.array([
    [0.10, 0.05, 0.05],
    [0.20, 0.10, 0.05],
    [0.10, 0.25, 0.10],
])
DIST = ScoreDist(MATRIX, p_home_ot_win=0.6)


def test_regulation_outcomes() -> None:
    assert derived.p_home_regulation_win(DIST) == pytest.approx(0.20 + 0.10 + 0.25)
    assert derived.p_away_regulation_win(DIST) == pytest.approx(0.05 + 0.05 + 0.05)
    assert derived.p_regulation_tie(DIST) == pytest.approx(0.10 + 0.10 + 0.10)


def test_moneyline_includes_overtime_and_shootout() -> None:
    assert derived.p_home_win(DIST) == pytest.approx(0.55 + 0.30 * 0.6)


def test_moneyline_sides_sum_to_one() -> None:
    p_away_win = derived.p_away_regulation_win(DIST) + derived.p_regulation_tie(DIST) * (1 - DIST.p_home_ot_win)
    assert derived.p_home_win(DIST) + p_away_win == pytest.approx(1.0)


def test_expected_goals_and_total() -> None:
    # Home: 1 x 0.35 + 2 x 0.45 = 1.25; away: 1 x 0.40 + 2 x 0.20 = 0.80; ties add one goal.
    assert derived.expected_regulation_goals(DIST) == pytest.approx((1.25, 0.80))
    assert derived.expected_total(DIST) == pytest.approx(1.25 + 0.80 + 0.30)
