"""derived.py against hand-computed cases (CLAUDE.md rule 5)."""

import numpy as np
import pytest

from core.eval.calibration import PlattScaling
from core.game_model import derived
from core.game_model.score_dist import ScoreDist
from sports.nhl.game_model import GameParams, score_distribution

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


def test_moneyline_is_platt_scaled_by_the_distributions_calibration() -> None:
    calibrated = ScoreDist(MATRIX, p_home_ot_win=0.6, win_intercept=-0.1, win_slope=1.2)
    assert derived.p_home_win_uncalibrated(calibrated) == pytest.approx(0.73)
    # logit(0.73) = ln(0.73 / 0.27) = 0.99462; -0.1 + 1.2 x 0.99462 = 1.09355; expit gives 0.74905.
    assert derived.p_home_win(calibrated) == pytest.approx(0.74905, abs=1e-5)


def test_an_uncalibrated_distribution_gives_the_same_moneyline_exactly() -> None:
    assert derived.p_home_win(DIST) == derived.p_home_win_uncalibrated(DIST)


def test_platt_scale_by_hand() -> None:
    scaled = derived.platt_scale([0.5, 0.8, 0.0, 1.0], intercept=0.2, slope=0.5)
    # 0.5 -> expit(0.2) = 1 / (1 + 0.818731); 0.8 -> expit(0.2 + 0.5 ln 4) = 1 / (1 + 0.818731 / 2).
    # Certain outcomes stay certain.
    assert scaled == pytest.approx([0.549834, 0.709539, 0.0, 1.0], abs=1e-6)


def test_moneyline_sides_sum_to_one() -> None:
    p_away_win = derived.p_away_regulation_win(DIST) + derived.p_regulation_tie(DIST) * (1 - DIST.p_home_ot_win)
    assert derived.p_home_win(DIST) + p_away_win == pytest.approx(1.0)


def test_expected_goals_and_total() -> None:
    # Home: 1 x 0.35 + 2 x 0.45 = 1.25; away: 1 x 0.40 + 2 x 0.20 = 0.80; ties add one goal.
    assert derived.expected_regulation_goals(DIST) == pytest.approx((1.25, 0.80))
    assert derived.expected_total(DIST) == pytest.approx(1.25 + 0.80 + 0.30)


def test_expected_final_score_by_hand() -> None:
    # From FINAL below: home rows sum to 0.14, 0.35, 0.45, 0.06 (0-3 goals), away columns to 0.36, 0.40, 0.20, 0.04.
    home, away = derived.expected_score(DIST)
    assert (home, away) == pytest.approx((0.35 + 2 * 0.45 + 3 * 0.06, 0.40 + 2 * 0.20 + 3 * 0.04))
    assert home + away == pytest.approx(derived.expected_total(DIST))


# The final scores of DIST, by hand. Ties at 0-0, 1-1 and 2-2 (0.10 each) end one goal apart,
# 60% for the home team: 1-0 gets 0.20 + 0.06, 0-1 gets 0.05 + 0.04, and so on.
FINAL = np.array([
    [0.00, 0.09, 0.05, 0.00],
    [0.26, 0.00, 0.09, 0.00],
    [0.10, 0.31, 0.00, 0.04],
    [0.00, 0.00, 0.06, 0.00],
])
# The same, calibrated to a 0.8 moneyline: home wins x 0.8 / 0.73, away wins x 0.2 / 0.27.
TO_EIGHTY = ScoreDist(MATRIX, p_home_ot_win=0.6, win_intercept=float(np.log(4) - np.log(0.73 / 0.27)))
HOME_UP, AWAY_UP = 0.8 / 0.73, 0.2 / 0.27


def test_final_scores_by_hand() -> None:
    assert derived.final_scores(DIST) == pytest.approx(FINAL)
    assert np.tril(derived.final_scores(DIST), k=-1).sum() == pytest.approx(derived.p_home_win(DIST))


def test_calibration_rescales_each_sides_wins() -> None:
    assert derived.p_home_win(TO_EIGHTY) == pytest.approx(0.8)
    scaled = derived.final_scores(TO_EIGHTY)
    home_wins = np.tril(np.ones_like(FINAL, dtype=bool), k=-1)
    assert scaled == pytest.approx(np.where(home_wins, FINAL * HOME_UP, FINAL * AWAY_UP))
    assert scaled.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("side", "line", "expected"),
    [
        ("home", -1.5, (0.10, 0.0, 0.90)),  # only 2-0 is a two-goal home win
        ("away", 1.5, (0.90, 0.0, 0.10)),
        ("home", 1.5, (0.95, 0.0, 0.05)),  # home loses by two only at 0-2
        ("away", -1.5, (0.05, 0.0, 0.95)),
        ("home", -1.0, (0.10, 0.63, 0.27)),  # a whole-goal line pushes on 1-0, 2-1 and 3-2
    ],
)
def test_puck_line_by_hand(side: str, line: float, expected: tuple[float, float, float]) -> None:
    outcome = derived.market_outcome(DIST, "puckline", side, line)
    assert (outcome.win, outcome.push, outcome.loss) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("side", "line", "expected"),
    [
        # Final totals: 1 (0.35), 2 (0.15), 3 (0.40), 5 (0.10).
        ("over", 2.5, (0.50, 0.0, 0.50)),
        ("under", 2.5, (0.50, 0.0, 0.50)),
        ("over", 3.0, (0.10, 0.40, 0.50)),  # a whole-number line pushes at 3
        ("under", 3.0, (0.50, 0.40, 0.10)),
        ("over", 0.5, (1.00, 0.0, 0.00)),
    ],
)
def test_totals_by_hand(side: str, line: float, expected: tuple[float, float, float]) -> None:
    outcome = derived.market_outcome(DIST, "total", side, line)
    assert (outcome.win, outcome.push, outcome.loss) == pytest.approx(expected)


def test_calibrated_puck_line_and_total_by_hand() -> None:
    assert derived.market_outcome(TO_EIGHTY, "puckline", "home", -1.5).win == pytest.approx(0.10 * HOME_UP)
    # Totals of 3 or more: home wins 3-2 region 0.31 + 0.06, away wins 0.09 + 0.04.
    over = derived.market_outcome(TO_EIGHTY, "total", "over", 2.5)
    assert over.win == pytest.approx(0.37 * HOME_UP + 0.13 * AWAY_UP)
    assert derived.market_outcome(TO_EIGHTY, "ml", "home", None).win == pytest.approx(0.8)


def test_moneyline_outcome_is_the_calibrated_moneyline() -> None:
    home = derived.market_outcome(TO_EIGHTY, "ml", "home", None)
    away = derived.market_outcome(TO_EIGHTY, "ml", "away", None)
    assert home.win == pytest.approx(derived.p_home_win(TO_EIGHTY), abs=1e-12)
    assert (home.push, away.push) == (0.0, 0.0)
    assert home.win + away.win == pytest.approx(1.0)


REALISTIC = [
    score_distribution(lam_home, lam_away, GameParams(0.03, 0.37, (0.47, 0.65, 0.3), 0.0, 0.5, 0.68, 0.5),
                       playoff=False, max_goals=10, empty_net_leads=(1, 2, 3), calibration=PlattScaling(-0.02, 1.15))
    for lam_home, lam_away in ((3.4, 2.4), (2.8, 2.9), (2.2, 3.3))
]


@pytest.mark.parametrize("dist", REALISTIC)
@pytest.mark.parametrize("line", [1.5, -1.5, 2.5, -2.5, 1.0, -2.0])
def test_both_sides_of_a_puck_line_sum_to_one(dist: ScoreDist, line: float) -> None:
    home = derived.market_outcome(dist, "puckline", "home", line)
    away = derived.market_outcome(dist, "puckline", "away", -line)
    assert home.win + away.win + home.push == pytest.approx(1.0, abs=1e-12)
    assert home.push == pytest.approx(away.push, abs=1e-15)
    assert home.win == pytest.approx(away.loss, abs=1e-12)


@pytest.mark.parametrize("dist", REALISTIC)
@pytest.mark.parametrize("line", [4.5, 5.0, 5.5, 6.0, 6.5, 7.5])
def test_over_under_and_push_sum_to_one(dist: ScoreDist, line: float) -> None:
    over = derived.market_outcome(dist, "total", "over", line)
    under = derived.market_outcome(dist, "total", "under", line)
    assert over.win + under.win + over.push == pytest.approx(1.0, abs=1e-12)
    assert (over.push > 0) == float(line).is_integer()


@pytest.mark.parametrize("dist", REALISTIC)
def test_expected_total_is_the_mean_of_the_final_total(dist: ScoreDist) -> None:
    scores = derived.final_scores(dist)
    home, away = np.indices(scores.shape)
    totals = np.bincount((home + away).ravel(), weights=scores.ravel())
    assert derived.expected_total(dist) == pytest.approx(totals @ np.arange(len(totals)))
    # P(over x.5) steps down through the same distribution.
    assert derived.market_outcome(dist, "total", "over", 5.5).win == pytest.approx(totals[6:].sum())


def test_puck_line_helper_is_home_giving_the_handicap() -> None:
    assert derived.p_home_puck_line(DIST, 1.5) == pytest.approx(0.10)


def test_a_push_does_not_count_against_the_win_probability() -> None:
    outcome = derived.market_outcome(DIST, "total", "over", 3.0)
    assert outcome.win_if_decided == pytest.approx(0.10 / 0.60)


@pytest.mark.parametrize(("lam_home", "lam_away"), [(3.6, 2.4), (2.2, 3.3)])
def test_the_ten_or_more_boundary_does_not_change_how_bets_grade(lam_home: float, lam_away: float) -> None:
    params = GameParams(0.03, 0.37, (0.47, 0.65, 0.3), 0.0, 0.5, 0.68, 0.5)
    ten, forty = (
        score_distribution(lam_home, lam_away, params, playoff=False, max_goals=cap, empty_net_leads=(1, 2, 3))
        for cap in (10, 40)
    )
    assert ten.p_reg[-1, :].sum() + ten.p_reg[:, -1].sum() > 1e-3  # a real tail, read as exactly 10
    for market, side, line in [("ml", "home", None), ("puckline", "home", -1.5), ("puckline", "away", -1.5),
                               ("total", "over", 5.5), ("total", "over", 6.0), ("total", "under", 7.5)]:
        short, long = derived.market_outcome(ten, market, side, line), derived.market_outcome(forty, market, side, line)
        assert (short.win, short.push) == pytest.approx((long.win, long.push), abs=1e-5)
    assert derived.expected_total(ten) == pytest.approx(derived.expected_total(forty), abs=0.005)


def test_an_uncalibrated_expected_total_is_regulation_goals_plus_the_overtime_goal() -> None:
    home, away = derived.expected_regulation_goals(REALISTIC[1])
    plain = ScoreDist(REALISTIC[1].p_reg, REALISTIC[1].p_home_ot_win)
    assert derived.expected_total(plain) == pytest.approx(home + away + derived.p_regulation_tie(plain))


# DIST's results when 40% of ties go to a shootout, which each side wins half the time: of the
# home team's 0.6 of each tie, 0.2 is shootout wins and 0.4 overtime wins; of the away team's
# 0.4, 0.2 and 0.2. Ties are 0.10 at each of 0-0, 1-1 and 2-2.
REG, OT, SO = derived.REGULATION, derived.OVERTIME, derived.SHOOTOUT
RESULTS = {
    (0, 1, REG): 0.05, (0, 2, REG): 0.05, (1, 0, REG): 0.20, (1, 2, REG): 0.05, (2, 0, REG): 0.10, (2, 1, REG): 0.25,
    (1, 0, OT): 0.04, (2, 1, OT): 0.04, (3, 2, OT): 0.04,
    (1, 0, SO): 0.02, (2, 1, SO): 0.02, (3, 2, SO): 0.02,
    (0, 1, OT): 0.02, (1, 2, OT): 0.02, (2, 3, OT): 0.02,
    (0, 1, SO): 0.02, (1, 2, SO): 0.02, (2, 3, SO): 0.02,
}


def by_result(dist: ScoreDist, p_shootout: float, p_home_shootout: float) -> dict[tuple[int, int, int], float]:
    layout = derived.results(dist.max_goals)
    p = derived.result_probabilities(dist, p_shootout, p_home_shootout)
    return {(int(h), int(a), int(e)): float(x) for h, a, e, x in zip(layout.home, layout.away, layout.end, p)}


def test_results_by_hand() -> None:
    assert by_result(DIST, p_shootout=0.4, p_home_shootout=0.5) == pytest.approx(RESULTS)


def test_calibrated_results_scale_each_sides_wins() -> None:
    expected = {result: p * (HOME_UP if result[0] > result[1] else AWAY_UP) for result, p in RESULTS.items()}
    assert by_result(TO_EIGHTY, p_shootout=0.4, p_home_shootout=0.5) == pytest.approx(expected)


@pytest.mark.parametrize("dist", [DIST, TO_EIGHTY, *REALISTIC])
def test_results_add_up_to_the_final_scores_and_the_moneyline(dist: ScoreDist) -> None:
    layout = derived.results(dist.max_goals)
    p = derived.result_probabilities(dist, p_shootout=0.3, p_home_shootout=0.55)
    scores = np.zeros_like(derived.final_scores(dist))
    np.add.at(scores, (layout.home, layout.away), p)
    assert scores == pytest.approx(derived.final_scores(dist), abs=1e-15)
    assert p[layout.home_won].sum() == pytest.approx(derived.p_home_win(dist), abs=1e-12)
    if derived.p_home_win(dist) == derived.p_home_win_uncalibrated(dist):
        assert p[layout.end != REG].sum() == pytest.approx(derived.p_regulation_tie(dist), abs=1e-15)


def test_without_shootouts_every_tie_is_decided_in_overtime() -> None:
    layout = derived.results(DIST.max_goals)
    p = derived.result_probabilities(DIST, p_shootout=0.0, p_home_shootout=0.5)
    assert p[layout.end == SO].sum() == 0.0
    assert p[(layout.end == OT) & layout.home_won].sum() == pytest.approx(0.30 * 0.6)


def test_more_shootout_wins_than_the_overtime_split_holds_is_an_error() -> None:
    with pytest.raises(ValueError, match="shootouts"):
        derived.result_probabilities(DIST, p_shootout=1.0, p_home_shootout=0.7)  # 0.7 of ties > 0.6 home wins
