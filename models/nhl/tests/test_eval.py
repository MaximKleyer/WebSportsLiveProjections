import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.special import expit, logit

from core.eval.calibration import CalibrationError, PlattScaling, ReliabilityBin, fit_platt, reliability_bins
from core.eval.metrics import (
    accuracy,
    brier_score,
    calibration_noise,
    expected_calibration_error,
    log_loss,
    mean_absolute_error,
)
from core.eval.plots import reliability_svg

SVG = "{http://www.w3.org/2000/svg}"


def test_log_loss_by_hand() -> None:
    assert log_loss([0.9, 0.2], [1, 0]) == pytest.approx(-(math.log(0.9) + math.log(0.8)) / 2)


def test_log_loss_is_finite_for_certain_predictions() -> None:
    assert math.isfinite(log_loss([0.0, 1.0], [1, 0]))


def test_brier_score_by_hand() -> None:
    assert brier_score([0.9, 0.2, 0.5], [1, 1, 0]) == pytest.approx((0.01 + 0.64 + 0.25) / 3)


def test_accuracy_counts_the_favoured_side_and_half_for_a_coin_flip() -> None:
    assert accuracy([0.9, 0.6, 0.3, 0.5], [1, 0, 0, 1]) == pytest.approx((1 + 0 + 1 + 0.5) / 4)


@pytest.mark.parametrize("metric", [log_loss, brier_score, accuracy])
@pytest.mark.parametrize(("predicted", "outcome"), [([0.5], [1, 0]), ([1.2], [1]), ([0.5], [2]), ([], [])])
def test_probability_metrics_reject_bad_input(metric, predicted: list[float], outcome: list[int]) -> None:
    with pytest.raises(ValueError):
        metric(predicted, outcome)


def test_mean_absolute_error_by_hand() -> None:
    assert mean_absolute_error([5.5, 6.0, 6.5], [4, 6, 9]) == pytest.approx((1.5 + 0 + 2.5) / 3)
    with pytest.raises(ValueError):
        mean_absolute_error([1.0], [1, 2])


def test_calibration_noise_by_hand() -> None:
    # Two bins of two games: sqrt(2 * 0.2 * 0.8) and sqrt(2 * 0.5 * 0.5), over 4 games, times sqrt(2 / pi).
    expected = math.sqrt(2 / math.pi) * (math.sqrt(0.32) + math.sqrt(0.5)) / 4
    assert calibration_noise([0.5, 0.2, 0.5, 0.2], n_bins=2) == pytest.approx(expected)


def test_calibration_noise_matches_the_ece_of_simulated_calibrated_forecasts() -> None:
    rng = np.random.default_rng(7)
    predicted = rng.uniform(0.3, 0.7, size=1400)
    simulated = [expected_calibration_error(predicted, rng.uniform(size=1400) < predicted, n_bins=10) for _ in range(400)]
    assert calibration_noise(predicted, n_bins=10) == pytest.approx(np.mean(simulated), rel=0.05)


def forecasts(n: int, intercept: float, slope: float, seed: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Forecasts whose true win probability is their own Platt scaling by (intercept, slope)."""
    rng = np.random.default_rng(seed)
    predicted = expit(rng.normal(0.15, 0.4, size=n))
    truth = expit(intercept + slope * logit(predicted))
    return predicted, (rng.uniform(size=n) < truth).astype(int)


def test_platt_scaling_by_hand() -> None:
    scaled = PlattScaling(intercept=0.1, slope=1.2).apply([0.6, 0.5])
    assert scaled == pytest.approx([expit(0.1 + 1.2 * math.log(1.5)), expit(0.1)])


def test_default_platt_scaling_changes_nothing_at_all() -> None:
    predicted = np.array([0.0, 0.123456789, 0.5, 1.0])
    assert np.array_equal(PlattScaling().apply(predicted), predicted)  # exactly, not up to round-off


def test_certain_outcomes_stay_certain() -> None:
    assert PlattScaling(-0.3, 1.4).apply([0.0, 1.0]).tolist() == [0.0, 1.0]


def test_fit_platt_recovers_the_scaling_of_underconfident_forecasts() -> None:
    predicted, outcome = forecasts(200_000, intercept=-0.1, slope=1.3)
    fitted = fit_platt(predicted, outcome)
    assert (fitted.intercept, fitted.slope) == pytest.approx((-0.1, 1.3), abs=0.03)
    assert log_loss(fitted.apply(predicted), outcome) < log_loss(predicted, outcome)


def test_fit_platt_leaves_calibrated_forecasts_alone() -> None:
    fitted = fit_platt(*forecasts(200_000, intercept=0.0, slope=1.0))
    assert (fitted.intercept, fitted.slope) == pytest.approx((0.0, 1.0), abs=0.03)


def test_fit_platt_takes_boolean_outcomes() -> None:
    predicted, outcome = forecasts(5000, intercept=0.0, slope=1.0)
    assert fit_platt(predicted, outcome.astype(bool)) == fit_platt(predicted, outcome)


@pytest.mark.parametrize(
    ("predicted", "outcome"),
    [
        ([0.4, 0.6, 0.7], [1, 1, 1]),  # one outcome only
        ([0.6, 0.6, 0.6], [1, 0, 1]),  # one prediction only
        ([0.3, 0.4, 0.6, 0.7] * 50, [1, 1, 0, 0] * 50),  # the forecasts point the wrong way
    ],
)
def test_fit_platt_refuses_forecasts_it_cannot_scale(predicted: list[float], outcome: list[int]) -> None:
    with pytest.raises(CalibrationError):
        fit_platt(predicted, outcome)


@pytest.mark.parametrize(("predicted", "outcome"), [([0.5, 1.0], [0, 1]), ([0.5], [0, 1]), ([0.4, 0.6], [0, 2])])
def test_fit_platt_rejects_bad_input(predicted: list[float], outcome: list[int]) -> None:
    with pytest.raises(ValueError):
        fit_platt(predicted, outcome)


def test_reliability_bins_are_equal_count_and_ordered() -> None:
    bins = reliability_bins([0.4, 0.1, 0.3, 0.2], [1, 0, 1, 0], n_bins=2)
    assert bins == [ReliabilityBin(2, pytest.approx(0.15), 0.0), ReliabilityBin(2, pytest.approx(0.35), 1.0)]


def test_expected_calibration_error_by_hand() -> None:
    # Bins: mean 0.15 observed 0 (gap 0.15), mean 0.35 observed 1 (gap 0.65), equal weight.
    assert expected_calibration_error([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1], n_bins=2) == pytest.approx(0.4)


def curve(*points: tuple[float, float]) -> list[ReliabilityBin]:
    return [ReliabilityBin(100, predicted, observed) for predicted, observed in points]


def test_reliability_svg_draws_unfilled_lines_with_tooltips() -> None:
    svg = reliability_svg(
        {"Model": curve((0.05, 0.05), (0.2, 0.18)), "Baseline": curve((0.05, 0.07), (0.15, 0.1))},
        title="Calibration", subtitle="test", x_label="Predicted", y_label="Observed", unit="shots",
    )
    root = ET.fromstring(svg)
    lines = root.findall(f".//{SVG}polyline")
    assert len(lines) == 2
    assert all(line.get("fill") == "none" for line in lines)
    assert len(root.findall(f".//{SVG}g/{SVG}title")) == 4  # one hover tooltip per point
    labels = [text.text for text in root.iter(f"{SVG}text")]
    assert labels.count("Model") == 2  # legend and end label
    assert labels.count("Baseline") == 2


def test_colliding_end_labels_are_left_to_the_legend() -> None:
    svg = reliability_svg(
        {"Model": curve((0.05, 0.05), (0.2, 0.18)), "Baseline": curve((0.05, 0.07), (0.19, 0.18))},
        title="Calibration", subtitle="test", x_label="Predicted", y_label="Observed", unit="shots",
    )
    labels = [text.text for text in ET.fromstring(svg).iter(f"{SVG}text")]
    assert labels.count("Model") == 1 and labels.count("Baseline") == 1


def test_reliability_svg_supports_at_most_two_series() -> None:
    with pytest.raises(ValueError, match="one or two"):
        reliability_svg(
            {name: curve((0.1, 0.1)) for name in "abc"}, title="t", subtitle="s", x_label="x", y_label="y", unit="shots"
        )
