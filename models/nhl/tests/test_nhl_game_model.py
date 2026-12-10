from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from core.eval.calibration import PlattScaling
from core.game_model import derived
from sports.nhl.game_model import (
    GameModelError,
    GameParams,
    GameRecord,
    empty_net_rate,
    fit_game_params,
    p_home_ot_win,
    score_distribution,
)

LEADS = (1, 2, 3)
PARAMS = GameParams(0.05, 0.0, (0.45, 0.65, 0.3), 0.05, 0.5, 0.68, 0.5)


def record(home: int, away: int, *, lam=(3.0, 2.7), end="REG", home_won=None, en=(0, 0), playoff=False) -> GameRecord:
    won = home > away if home_won is None else home_won
    return GameRecord(lam[0], lam[1], home, away, en[0], en[1], end, won, playoff)


def simulate(n: int, rho: float, tie_inflation: float = 0.0, seed: int = 4) -> list[GameRecord]:
    """Bivariate Poisson regulation scores with ties inflated; ties split 2:1 between OT and shootout.

    Inflated ties by rejection: a draw is kept with probability exp(tie_inflation) scaled so the
    larger of the tie and non-tie weights is 1.
    """
    rng = np.random.default_rng(seed)
    keep_tie, keep_other = (1.0, np.exp(-tie_inflation)) if tie_inflation > 0 else (np.exp(tie_inflation), 1.0)
    records = []
    for index in range(n):
        lam_home, lam_away = rng.uniform(2.4, 3.4), rng.uniform(2.2, 3.2)
        shared = rho * np.sqrt(lam_home * lam_away)
        while True:
            common = rng.poisson(shared)
            home, away = rng.poisson(lam_home - shared) + common, rng.poisson(lam_away - shared) + common
            if rng.uniform() < (keep_tie if home == away else keep_other):
                break
        end = "REG" if home != away else ("OT" if index % 3 else "SO")
        home_won = home > away if end == "REG" else bool(rng.uniform() < expit(0.1 + 0.8 * (lam_home - lam_away)))
        records.append(record(home, away, lam=(lam_home, lam_away), end=end, home_won=home_won))
    return records


def test_correlation_is_recovered() -> None:
    params = fit_game_params(simulate(6000, rho=0.10), LEADS)
    assert params.correlation == pytest.approx(0.10, abs=0.03)


def test_independent_scores_fit_near_zero_correlation_and_no_tie_inflation() -> None:
    params = fit_game_params(simulate(6000, rho=0.0), LEADS)
    assert params.correlation < 0.03
    assert params.tie_inflation == pytest.approx(0.0, abs=0.1)


def test_tie_inflation_is_recovered() -> None:
    params = fit_game_params(simulate(6000, rho=0.02, tie_inflation=0.4), LEADS)
    assert params.tie_inflation == pytest.approx(0.4, abs=0.1)
    assert params.correlation == pytest.approx(0.02, abs=0.04)




def test_empty_net_rates_are_frequencies_by_lead() -> None:
    records = [
        record(3, 2, en=(1, 0)), record(2, 3, en=(0, 0)),  # one-goal leads: one of two extended
        record(4, 2, en=(1, 0)), record(1, 3, en=(0, 1)), record(5, 3, en=(0, 0)),  # two-goal: two of three
        record(2, 2, end="OT", home_won=True),
    ]
    assert [empty_net_rate(records, lead) for lead in LEADS] == pytest.approx([0.5, 2 / 3, 0.0])


def test_second_empty_net_goals_and_level_scores_are_counted() -> None:
    records = [
        record(3, 2, en=(2, 0)), record(2, 3, en=(0, 1)), record(4, 3),  # one-goal leads: 2, 1 and 0 empty-netters
        record(2, 2, en=(1, 0)), record(1, 1, en=(0, 2)), record(2, 2, end="OT"), record(0, 0, end="SO"),
    ]
    assert [empty_net_rate(records, 1, at_least=k) for k in (1, 2)] == pytest.approx([2 / 3, 1 / 3])
    assert [empty_net_rate(records, 0, at_least=k) for k in (1, 2)] == pytest.approx([0.5, 0.25])  # either team
    games = simulate(2000, rho=0.0) + records
    params = fit_game_params(games, (0, 1))
    assert params.empty_net == pytest.approx(tuple(empty_net_rate(games, lead) for lead in (0, 1)))
    assert params.empty_net_twice == pytest.approx(tuple(empty_net_rate(games, lead, at_least=2) for lead in (0, 1)))
    assert 0 < params.empty_net_twice[1] < params.empty_net[1]


def test_empty_net_goals_add_goals_but_never_change_the_winner() -> None:
    leads = (0, 1, 2, 3, 4)
    none = replace(PARAMS, empty_net=(0.0,) * 5, empty_net_twice=(0.0,) * 5)
    some = replace(PARAMS, empty_net=(0.04, 0.47, 0.67, 0.32, 0.05), empty_net_twice=(0.01, 0.08, 0.02, 0.0, 0.0))
    for playoff in (False, True):
        base = score_distribution(3.1, 2.7, none, playoff=playoff, max_goals=10, empty_net_leads=leads)
        with_en = score_distribution(3.1, 2.7, some, playoff=playoff, max_goals=10, empty_net_leads=leads)
        assert derived.p_home_win(with_en) == pytest.approx(derived.p_home_win(base), abs=1e-12)
        assert derived.p_regulation_tie(with_en) == pytest.approx(derived.p_regulation_tie(base) * 0.96)
        # Every lead (and level score) adds its expected empty-net goals, once + twice; a level
        # score's goal replaces the overtime goal it would have got, so it adds only the second.
        assert derived.expected_total(with_en) > derived.expected_total(base) + 0.3


def test_overtime_and_shootout_rates() -> None:
    params = fit_game_params(simulate(6000, rho=0.0), LEADS)
    assert params.ot_slope > 0  # the stronger team wins overtime more often
    assert params.ot_decided == pytest.approx(2 / 3, abs=0.03)
    assert params.shootout_home == pytest.approx(0.56, abs=0.08)  # simulated shootouts favour the stronger side


def test_fitting_needs_overtime_and_shootouts() -> None:
    with pytest.raises(GameModelError):
        fit_game_params([record(3, 2), record(1, 4)], LEADS)


def test_playoff_overtime_has_no_shootout() -> None:
    overtime = float(expit(PARAMS.ot_intercept + PARAMS.ot_slope * 0.4))
    assert p_home_ot_win(3.2, 2.8, PARAMS, playoff=True) == pytest.approx(overtime)
    assert p_home_ot_win(3.2, 2.8, PARAMS, playoff=False) == pytest.approx(0.68 * overtime + 0.32 * 0.5)


def test_score_distribution_inflates_ties_but_keeps_the_expected_goals() -> None:
    no_empty_net = {"empty_net": (0.0, 0.0, 0.0)}
    plain = score_distribution(3.0, 2.8, replace(PARAMS, **no_empty_net), playoff=False, max_goals=10,
                               empty_net_leads=LEADS)
    drawn = score_distribution(3.0, 2.8, replace(PARAMS, tie_inflation=0.4, **no_empty_net), playoff=False,
                               max_goals=10, empty_net_leads=LEADS)
    assert derived.p_regulation_tie(drawn) > derived.p_regulation_tie(plain) * 1.3
    # Both lose the same few ten-thousandths to the "10 or more" row and column.
    assert derived.expected_regulation_goals(drawn) == pytest.approx(derived.expected_regulation_goals(plain), abs=1e-4)
    assert derived.expected_regulation_goals(drawn) == pytest.approx((3.0, 2.8), abs=1e-3)


def test_score_distribution_adds_empty_net_goals_to_leads() -> None:
    no_empty_net = GameParams(0.05, 0.0, (0.0, 0.0, 0.0), 0.05, 0.5, 0.68, 0.5)
    base = score_distribution(3.0, 2.8, no_empty_net, playoff=False, max_goals=10, empty_net_leads=LEADS)
    with_en = score_distribution(3.0, 2.8, PARAMS, playoff=False, max_goals=10, empty_net_leads=LEADS)
    assert derived.p_regulation_tie(with_en) == pytest.approx(derived.p_regulation_tie(base))  # ties untouched
    assert derived.expected_total(with_en) > derived.expected_total(base)
    one_goal = lambda d: sum(d.p_reg[i + 1, i] + d.p_reg[i, i + 1] for i in range(10))  # noqa: E731
    # Leads already at the "10 or more" boundary stay put, a ~1e-6 exception.
    assert one_goal(with_en) == pytest.approx(one_goal(base) * (1 - 0.45), rel=1e-4)


def test_score_distribution_carries_the_win_calibration() -> None:
    plain = score_distribution(3.0, 2.8, PARAMS, playoff=False, max_goals=10, empty_net_leads=LEADS)
    scaled = score_distribution(
        3.0, 2.8, PARAMS, playoff=False, max_goals=10, empty_net_leads=LEADS, calibration=PlattScaling(-0.05, 1.2)
    )
    assert (plain.win_intercept, plain.win_slope) == (0.0, 1.0)
    assert (scaled.win_intercept, scaled.win_slope) == (-0.05, 1.2)
    assert np.array_equal(scaled.p_reg, plain.p_reg)  # calibration moves the moneyline, not the scores
    assert derived.p_home_win_uncalibrated(scaled) == derived.p_home_win(plain)
    assert derived.p_home_win(scaled) != derived.p_home_win(plain)
