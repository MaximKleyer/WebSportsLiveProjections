"""Backtest report: score forecasts of the same games side by side, per season and pooled.

A forecast is a DataFrame with one row per game and the columns in FORECAST_COLUMNS:
`p_home_win` (moneyline, including overtime and the shootout) and `expected_total` are the
predictions; `home_won` and `actual_total` (goals in the final score) are what happened.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from core.eval import metrics

FORECAST_COLUMNS = ("game_id", "season", "p_home_win", "expected_total", "home_won", "actual_total")
OUTCOME_COLUMNS = ("game_id", "season", "home_won", "actual_total")
POOLED = "All"


@dataclass(frozen=True)
class Scores:
    games: int
    log_loss: float
    brier: float
    accuracy: float
    ece: float
    ece_noise: float  # the ECE sampling noise alone would produce (metrics.calibration_noise)
    totals_mae: float
    totals_bias: float  # mean predicted total minus mean actual total


@dataclass(frozen=True)
class Comparison:
    """Scores by forecast name, then by season; `pooled` scores all the seasons together."""

    seasons: tuple[int, ...]
    by_season: Mapping[str, Mapping[int, Scores]]
    pooled: Mapping[str, Scores]


def score(forecast: pd.DataFrame, n_bins: int) -> Scores:
    p, won = forecast["p_home_win"].to_numpy(float), forecast["home_won"].to_numpy(int)
    predicted, actual = forecast["expected_total"].to_numpy(float), forecast["actual_total"].to_numpy(float)
    return Scores(
        games=len(forecast),
        log_loss=metrics.log_loss(p, won),
        brier=metrics.brier_score(p, won),
        accuracy=metrics.accuracy(p, won),
        ece=metrics.expected_calibration_error(p, won, n_bins),
        ece_noise=metrics.calibration_noise(p, n_bins),
        totals_mae=metrics.mean_absolute_error(predicted, actual),
        totals_bias=float(predicted.mean() - actual.mean()),
    )


@dataclass(frozen=True)
class EventScores:
    """How well a forecast of one yes-or-no event did: a puck line covered, an over, overtime."""

    games: int
    mean_predicted: float
    observed_rate: float
    log_loss: float
    ece: float
    ece_noise: float


def score_event(predicted: Sequence[float], happened: Sequence[bool], n_bins: int) -> EventScores:
    p = pd.Series(predicted, dtype=float).to_numpy()
    y = pd.Series(happened, dtype=int).to_numpy()
    return EventScores(
        games=len(p),
        mean_predicted=float(p.mean()),
        observed_rate=float(y.mean()),
        log_loss=metrics.log_loss(p, y),
        ece=metrics.expected_calibration_error(p, y, n_bins),
        ece_noise=metrics.calibration_noise(p, n_bins),
    )


def always_home(outcomes: pd.DataFrame) -> pd.DataFrame:
    """The "always pick home" baseline as a forecast.

    Every game of a season gets the home win rate and the mean total of all earlier seasons, so
    it is walk-forward like the model. A season with nothing earlier gets no forecast.
    """
    seasons = sorted(outcomes["season"].unique())
    parts = []
    for season in seasons[1:]:
        earlier = outcomes[outcomes["season"] < season]
        part = outcomes.loc[outcomes["season"] == season, list(OUTCOME_COLUMNS)].copy()
        part["p_home_win"] = float(earlier["home_won"].mean())
        part["expected_total"] = float(earlier["actual_total"].mean())
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=list(FORECAST_COLUMNS))
    return pd.concat(parts, ignore_index=True)[list(FORECAST_COLUMNS)]


def compare(forecasts: Mapping[str, pd.DataFrame], seasons: Sequence[int], n_bins: int) -> Comparison:
    """Score every forecast on `seasons`. They must cover exactly the same games there."""
    kept = {name: frame[frame["season"].isin(seasons)] for name, frame in forecasts.items()}
    games = {name: sorted(frame["game_id"]) for name, frame in kept.items()}
    reference = next(iter(games.values()))
    if not reference:
        raise ValueError(f"no forecasts for seasons {list(seasons)}")
    uneven = [name for name, ids in games.items() if ids != reference or len(set(ids)) != len(ids)]
    if uneven:
        raise ValueError(f"forecasts cover different games, or repeat games: {uneven}")
    return Comparison(
        seasons=tuple(seasons),
        by_season={
            name: {season: score(frame[frame["season"] == season], n_bins) for season in seasons}
            for name, frame in kept.items()
        },
        pooled={name: score(frame, n_bins) for name, frame in kept.items()},
    )


def pooled_table(comparison: Comparison) -> list[str]:
    """Markdown: one row per forecast, every metric, all seasons together."""
    lines = [
        "| Forecast | Games | Log loss | Brier | Accuracy | ECE | ECE from noise alone | Totals MAE | Totals bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in comparison.pooled.items():
        lines.append(
            f"| {name} | {s.games:,} | {s.log_loss:.4f} | {s.brier:.4f} | {s.accuracy:.1%} | {s.ece:.2%}"
            f" | {s.ece_noise:.2%} | {s.totals_mae:.3f} | {s.totals_bias:+.3f} |"
        )
    return lines


def season_table(comparison: Comparison, metric: str, spec: str, season_label: Callable[[int], str]) -> list[str]:
    """Markdown: one row per season (then pooled), one column per forecast, for a single Scores field."""
    names = list(comparison.pooled)
    lines = [
        "| Season | Games | " + " | ".join(names) + " |",
        "|---|---:|" + "---:|" * len(names),
    ]
    for season in comparison.seasons:
        row = [comparison.by_season[name][season] for name in names]
        lines.append(_row(season_label(season), row, metric, spec))
    lines.append(_row(POOLED, [comparison.pooled[name] for name in names], metric, spec))
    return lines


def _row(label: str, scores: Sequence[Scores], metric: str, spec: str) -> str:
    cells = " | ".join(format(getattr(item, metric), spec) for item in scores)
    return f"| {label} | {scores[0].games:,} | {cells} |"
