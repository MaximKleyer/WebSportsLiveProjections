import math
import xml.etree.ElementTree as ET

import pytest

from core.eval.calibration import ReliabilityBin, reliability_bins
from core.eval.metrics import expected_calibration_error, log_loss
from core.eval.plots import reliability_svg

SVG = "{http://www.w3.org/2000/svg}"


def test_log_loss_by_hand() -> None:
    assert log_loss([0.9, 0.2], [1, 0]) == pytest.approx(-(math.log(0.9) + math.log(0.8)) / 2)


def test_log_loss_is_finite_for_certain_predictions() -> None:
    assert math.isfinite(log_loss([0.0, 1.0], [1, 0]))


@pytest.mark.parametrize(("predicted", "outcome"), [([0.5], [1, 0]), ([1.2], [1]), ([0.5], [2]), ([], [])])
def test_log_loss_rejects_bad_input(predicted: list[float], outcome: list[int]) -> None:
    with pytest.raises(ValueError):
        log_loss(predicted, outcome)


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
        title="Calibration", subtitle="test", x_label="Predicted",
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
        title="Calibration", subtitle="test", x_label="Predicted",
    )
    labels = [text.text for text in ET.fromstring(svg).iter(f"{SVG}text")]
    assert labels.count("Model") == 1 and labels.count("Baseline") == 1


def test_reliability_svg_supports_at_most_two_series() -> None:
    with pytest.raises(ValueError, match="one or two"):
        reliability_svg({name: curve((0.1, 0.1)) for name in "abc"}, title="t", subtitle="s", x_label="x")
