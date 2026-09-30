"""core.eval.report: scoring forecasts side by side, and the always-home baseline."""

import math

import pandas as pd
import pytest

from core.eval import report

OUTCOMES = pd.DataFrame({
    "game_id": [1, 2, 3, 4, 5, 6],
    "season": [2021, 2021, 2022, 2022, 2023, 2023],
    "home_won": [1, 1, 0, 1, 0, 0],
    "actual_total": [5, 7, 4, 6, 3, 9],
})


def forecast(p_home_win: list[float], expected_total: list[float]) -> pd.DataFrame:
    return OUTCOMES.assign(p_home_win=p_home_win, expected_total=expected_total)[list(report.FORECAST_COLUMNS)]


def test_score_by_hand() -> None:
    games = forecast([0.8, 0.6, 0.6, 0.5, 0.4, 0.7], [6.0] * 6)
    scores = report.score(games[games["season"] == 2022], n_bins=1)  # p 0.6 lost, p 0.5 won
    assert scores.games == 2
    assert scores.log_loss == pytest.approx(-(math.log(0.4) + math.log(0.5)) / 2)
    assert scores.brier == pytest.approx((0.36 + 0.25) / 2)
    assert scores.accuracy == pytest.approx(0.25)  # a miss, and half for the 50% call
    assert scores.ece == pytest.approx(abs(0.5 - 0.55))
    assert scores.totals_mae == pytest.approx(1.0)  # |6 - 4| and |6 - 6|
    assert scores.totals_bias == pytest.approx(1.0)


def test_always_home_uses_only_earlier_seasons() -> None:
    baseline = report.always_home(OUTCOMES)
    assert baseline["season"].tolist() == [2022, 2022, 2023, 2023]  # nothing precedes 2021
    assert baseline["p_home_win"].tolist() == pytest.approx([1.0, 1.0, 0.75, 0.75])
    assert baseline["expected_total"].tolist() == pytest.approx([6.0, 6.0, 5.5, 5.5])


def test_always_home_ignores_the_season_it_predicts_and_later_ones() -> None:
    changed = OUTCOMES.copy()
    changed.loc[changed["season"] >= 2022, ["home_won", "actual_total"]] = [1, 20]
    before = report.always_home(OUTCOMES)
    after = report.always_home(changed)
    season_2022 = before["season"] == 2022
    assert before.loc[season_2022, "p_home_win"].equals(after.loc[season_2022, "p_home_win"])
    assert before.loc[season_2022, "expected_total"].equals(after.loc[season_2022, "expected_total"])


def test_always_home_without_an_earlier_season_is_empty() -> None:
    assert report.always_home(OUTCOMES[OUTCOMES["season"] == 2021]).empty


def test_compare_scores_each_season_and_pools_them() -> None:
    model = forecast([0.8, 0.6, 0.3, 0.7, 0.4, 0.2], [6.0, 6.0, 5.0, 6.0, 5.0, 8.0])
    comparison = report.compare({"Model": model, "Home": report.always_home(OUTCOMES)}, [2022, 2023], n_bins=2)
    assert comparison.seasons == (2022, 2023)
    assert [comparison.by_season["Model"][season].games for season in (2022, 2023)] == [2, 2]
    assert comparison.pooled["Model"].games == 4  # 2021 is left out
    assert comparison.pooled["Model"].accuracy == 1.0
    assert comparison.pooled["Home"].accuracy == 0.25
    assert comparison.pooled["Model"].log_loss < comparison.pooled["Home"].log_loss


def test_compare_rejects_forecasts_of_different_games() -> None:
    model = forecast([0.5] * 6, [6.0] * 6)
    with pytest.raises(ValueError, match="different games.*Short"):
        report.compare({"Model": model, "Short": model.iloc[:-1]}, [2022, 2023], n_bins=2)
    with pytest.raises(ValueError, match="repeat games.*Twice"):
        report.compare({"Twice": pd.concat([model, model])}, [2022], n_bins=2)
    with pytest.raises(ValueError, match="no forecasts"):
        report.compare({"Model": model}, [2030], n_bins=2)


def test_tables_have_a_row_per_forecast_and_per_season() -> None:
    model = forecast([0.8, 0.6, 0.3, 0.7, 0.4, 0.2], [6.0] * 6)
    comparison = report.compare({"Model": model, "Home": report.always_home(OUTCOMES)}, [2022, 2023], n_bins=2)
    pooled = report.pooled_table(comparison)
    assert [line.split(" | ")[0] for line in pooled[2:]] == ["| Model", "| Home"]
    by_season = report.season_table(comparison, "accuracy", ".0%", lambda season: f"S{season}")
    assert by_season[0] == "| Season | Games | Model | Home |"
    assert by_season[2:] == ["| S2022 | 2 | 100% | 50% |", "| S2023 | 2 | 100% | 0% |", "| All | 4 | 100% | 25% |"]
