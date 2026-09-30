"""`nhl report`: score the stored walk-forward backtest against two baselines (Phase 4).

Forecasts compared, on the same games:

  * the model, under the current config;
  * "goals only": the same model with `ratings.xg_weight` 0, so ratings see no xG;
  * "always home": every game gets the home win rate and mean total of all earlier seasons.

The model and the goals-only baseline are read from `predictions` by model_version. A version
with no complete stored run is backtested first; so is any version that does not pin the code
(an uncommitted working tree, or no git), because its stored predictions may come from
different code.

Only complete seasons after the burn-in are scored. Calibration is judged on those seasons
pooled; a single season's ECE is reported too, but is too noisy to judge by (see
metrics.calibration_noise).
"""

import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from core.config import Config, model_version, pins_code
from core.data import db
from core.eval import report
from core.eval.calibration import ReliabilityBin, reliability_bins
from core.eval.plots import reliability_svg
from core.game_model import derived
from core.game_model.score_dist import ScoreDist
from pipelines import backtest_run
from sports.nhl.xg import season_label

MODEL, GOALS_ONLY, ALWAYS_HOME = "Model", "Goals only", "Always home"
GOALS_ONLY_OVERRIDE = {"ratings.xg_weight": 0.0}
# Scores fields broken out by season, with their number format.
SEASON_TABLES = (
    ("Win log loss", "log_loss", ".4f"),
    ("Brier score", "brier", ".4f"),
    ("Win accuracy", "accuracy", ".1%"),
    ("ECE", "ece", ".2%"),
    ("Totals MAE (goals)", "totals_mae", ".3f"),
)

_OUTCOMES_SQL = """
SELECT game_id, season, home_score > away_score AS home_won, home_score + away_score AS actual_total
FROM games WHERE home_score IS NOT NULL ORDER BY start_ts, game_id
"""
# The newest stored prediction of each finished game under one model_version.
_STORED_SQL = """
SELECT p.game_id, g.season, p.p_home_win, p.dist_blob,
       g.home_score > g.away_score AS home_won, g.home_score + g.away_score AS actual_total
FROM predictions p JOIN games g ON g.game_id = p.game_id
WHERE p.pred_id IN (SELECT max(pred_id) FROM predictions WHERE model_version = :version GROUP BY game_id)
  AND g.home_score IS NOT NULL
ORDER BY g.start_ts, g.game_id
"""
_SEASONS_SQL = """
SELECT season, sum(home_score IS NULL) AS unplayed, sum(home_score IS NOT NULL) AS finished
FROM games GROUP BY season ORDER BY season
"""


class NothingToScore(ValueError):
    """No complete season after the burn-in has finished games."""


@dataclass(frozen=True)
class BacktestReport:
    versions: Mapping[str, str]  # forecast name -> model_version, for the two that are stored
    backtested: tuple[str, ...]  # forecasts that had to be run rather than read back
    comparison: report.Comparison
    bins: Mapping[str, Sequence[ReliabilityBin]]  # win-probability reliability, all scored seasons
    skipped: Mapping[int, str]  # season -> why it is not scored


def run(
    conn: sqlite3.Connection,
    config: Config,
    *,
    rerun: bool = False,
    version_of: Callable[[Config], str] = model_version,
) -> BacktestReport:
    finished, scored, skipped = _seasons(conn, config["backtest.burn_in_seasons"])
    if not scored:
        raise NothingToScore("no complete season after the burn-in to score")
    forecasts: dict[str, pd.DataFrame] = {}
    versions: dict[str, str] = {}
    backtested = []
    for name, variant in ((MODEL, config), (GOALS_ONLY, config.override(GOALS_ONLY_OVERRIDE))):
        versions[name] = version = version_of(variant)
        if rerun or not pins_code(version) or not _covers(stored_forecast(conn, version), conn, scored):
            backtest_run.run(conn, variant, finished, version)
            backtested.append(name)
        forecasts[name] = stored_forecast(conn, version)
    forecasts[ALWAYS_HOME] = report.always_home(db.frame(conn, _OUTCOMES_SQL))
    n_bins = config["backtest.calibration_bins"]
    comparison = report.compare(forecasts, scored, n_bins)
    bins = {
        name: reliability_bins(*_win_columns(forecasts[name], scored), n_bins) for name in (MODEL, GOALS_ONLY)
    }
    return BacktestReport(versions, tuple(backtested), comparison, bins, skipped)


def stored_forecast(conn: sqlite3.Connection, version: str) -> pd.DataFrame:
    """The newest stored prediction of every finished game under `version`, as a report forecast."""
    rows = db.frame(conn, _STORED_SQL, {"version": version})
    rows["expected_total"] = [derived.expected_total(ScoreDist.from_bytes(blob)) for blob in rows["dist_blob"]]
    return rows[list(report.FORECAST_COLUMNS)]


def _seasons(conn: sqlite3.Connection, burn_in: int) -> tuple[list[int], list[int], dict[int, str]]:
    """Seasons with finished games, the ones to score, and why the others are not scored."""
    rows = [row for row in conn.execute(_SEASONS_SQL) if row["finished"]]
    skipped = {row["season"]: "burn-in (no prior, no xG, neutral game parameters)" for row in rows[:burn_in]}
    for row in rows[burn_in:]:
        if row["unplayed"]:
            scheduled = row["finished"] + row["unplayed"]
            skipped[row["season"]] = f"in progress ({row['finished']:,} of {scheduled:,} scheduled games played)"
    finished = [row["season"] for row in rows]
    return finished, [season for season in finished if season not in skipped], skipped


def _covers(forecast: pd.DataFrame, conn: sqlite3.Connection, seasons: Sequence[int]) -> bool:
    """Whether `forecast` has every finished game of `seasons`."""
    marks = ", ".join("?" * len(seasons))
    wanted = {row[0] for row in conn.execute(
        f"SELECT game_id FROM games WHERE home_score IS NOT NULL AND season IN ({marks})", list(seasons))}
    return wanted <= set(forecast["game_id"])


def _win_columns(forecast: pd.DataFrame, seasons: Sequence[int]) -> tuple[pd.Series, pd.Series]:
    kept = forecast[forecast["season"].isin(seasons)]
    return kept["p_home_win"], kept["home_won"]


# --- Output -------------------------------------------------------------------------------------


def beats_baselines(result: BacktestReport) -> bool:
    """Whether the model's pooled win log loss is below both baselines'."""
    pooled = result.comparison.pooled
    return all(pooled[MODEL].log_loss < pooled[name].log_loss for name in (GOALS_ONLY, ALWAYS_HOME))


def calibration_svg(result: BacktestReport) -> str:
    seasons = result.comparison.seasons
    n_bins = len(result.bins[MODEL])
    return reliability_svg(
        result.bins,
        title="Win probability calibration, walk-forward backtest",
        subtitle=f"{season_label(seasons[0])} to {season_label(seasons[-1])}; no goalie adjustment, no Platt scaling",
        x_label=f"Predicted home win probability (mean of each of {n_bins} equal-count bins)",
        y_label="Observed home win rate",
        unit="games",
    )


def report_markdown(result: BacktestReport) -> str:
    comparison = result.comparison
    model = comparison.pooled[MODEL]
    n_bins = len(result.bins[MODEL])
    season_noise = max(scores.ece_noise for scores in comparison.by_season[MODEL].values())
    lines = [
        "# Walk-forward backtest: model against baselines",
        "",
        f"Seasons {season_label(comparison.seasons[0])} to {season_label(comparison.seasons[-1])}, regular season and"
        f" playoffs, {model.games:,} games.",
        "Every game is predicted from what was known before its own day. No goalie adjustment and no probability",
        "calibration yet (Phase 5).",
        "",
        f"- **{MODEL}**: `{result.versions[MODEL]}`, ratings from goals blended with 5v5 xG.",
        f"- **{GOALS_ONLY}**: `{result.versions[GOALS_ONLY]}`, the same model with `ratings.xg_weight: 0`.",
        f"- **{ALWAYS_HOME}**: every game gets the home win rate and the mean total of all earlier seasons.",
        "",
        f"The model's pooled win log loss is {'below' if beats_baselines(result) else '**not** below'} both baselines'.",
        "",
        "## All scored seasons",
        "",
        *report.pooled_table(comparison),
        "",
        "Accuracy is the share of games won by the side given more than 50%. Totals compare the expected goals",
        "in the final score (overtime and shootout winners get +1) with the actual total; bias is predicted",
        "minus actual.",
        "",
        f"Calibration is judged on the pooled seasons, in {n_bins} equal-count bins. \"ECE from noise alone\" is the",
        "ECE a perfectly calibrated forecast would show at the same sample size and bin count. For a single",
        f"season it is as high as {season_noise:.1%}, so a season's ECE at or below that level says nothing against",
        "its calibration.",
    ]
    for title, metric, spec in SEASON_TABLES:
        lines += ["", f"## {title} by season", "", *report.season_table(comparison, metric, spec, season_label)]
    lines += [
        "",
        "## Win probability calibration",
        "",
        "Plot: [backtest_calibration.svg](backtest_calibration.svg). The same bins as a table:",
        "",
        f"| Bin | Games | {MODEL}: predicted | observed | {GOALS_ONLY}: predicted | observed |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for index, (ours, base) in enumerate(zip(result.bins[MODEL], result.bins[GOALS_ONLY]), start=1):
        lines.append(
            f"| {index} | {ours.count:,} | {ours.mean_predicted:.1%} | {ours.observed_rate:.1%}"
            f" | {base.mean_predicted:.1%} | {base.observed_rate:.1%} |"
        )
    lines += ["", "## Seasons not scored", ""]
    lines += [f"- {season_label(season)}: {reason}" for season, reason in result.skipped.items()] or ["None."]
    lines.append("")
    return "\n".join(lines)
