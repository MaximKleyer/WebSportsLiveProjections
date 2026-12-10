"""`nhl report`: score the walk-forward backtest of the model against its baselines.

Forecasts compared, on the same games:

  * the model, under the current config;
  * "starters unknown": the model without the actual starting goalie, its one leak;
  * "ratings only": no goalie or situational adjustment and no calibration (the Phase 3 model);
  * "goals only": the model with `ratings.xg_weight` 0, so ratings see no xG;
  * "always home": every game gets the home win rate and mean total of all earlier seasons.

All but the last are backtests. A forecast stored under its exact model_version is read back
from `predictions`; one with no complete stored run is backtested first, and stored only if its
version pins the code (see pipelines.backtest_run). Backtests that share ratings settings fit
the ratings once.

Only complete seasons after the burn-in are scored. Calibration is judged on those seasons
pooled; a single season's ECE is reported too, but is too noisy to judge by (see
metrics.calibration_noise).
"""

import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from core.betting import markets
from core.config import Config, model_version, pins_code
from core.data import db
from core.eval import report
from core.eval.calibration import ReliabilityBin, reliability_bins
from core.eval.plots import reliability_svg
from core.game_model import derived
from core.game_model.score_dist import ScoreDist
from pipelines import backtest_run
from sports.nhl.adapter import RatingsCache
from sports.nhl.xg import season_label

MODEL, NO_STARTERS, RATINGS_ONLY, GOALS_ONLY = "Model", "Starters unknown", "Ratings only", "Goals only"
ALWAYS_HOME = "Always home"
# Each baseline backtest is the model's config with these settings changed.
VARIANTS: Mapping[str, Mapping[str, object]] = {
    NO_STARTERS: {"goalie.use_actual_starters": False},
    RATINGS_ONLY: {"goalie.enabled": False, "situational.enabled": False, "calibration.enabled": False},
    GOALS_ONLY: {"ratings.xg_weight": 0.0},
}
# Scores fields broken out by season, with their number format.
SEASON_TABLES = (
    ("Win log loss", "log_loss", ".4f"),
    ("Brier score", "brier", ".4f"),
    ("Win accuracy", "accuracy", ".1%"),
    ("ECE", "ece", ".2%"),
    ("Totals MAE (goals)", "totals_mae", ".3f"),
)
_CALIBRATION_COLUMNS = ["win_intercept", "win_slope"]
OVERTIME = "Overtime"

_OUTCOMES_SQL = """
SELECT game_id, season, home_score > away_score AS home_won, home_score + away_score AS actual_total,
       home_score, away_score, end_type
FROM games WHERE home_score IS NOT NULL ORDER BY start_ts, game_id
"""
# The newest stored prediction of each game under one model_version.
_STORED_SQL = """
SELECT game_id, p_home_win, dist_blob FROM predictions
WHERE pred_id IN (SELECT max(pred_id) FROM predictions WHERE model_version = :version GROUP BY game_id)
"""
_SEASONS_SQL = """
SELECT season, sum(home_score IS NULL) AS unplayed, sum(home_score IS NOT NULL) AS finished
FROM games GROUP BY season ORDER BY season
"""
# Finished games of the scored seasons in which a team had no starter announced before that day's
# snapshot, so a backtest with `goalie.use_actual_starters` used the goalie who did start.
_ACTUAL_STARTER_GAMES_SQL = """
SELECT count(DISTINCT g.game_id) FROM games g
JOIN goalie_starts a ON a.game_id = g.game_id AND a.status = 'actual'
WHERE g.home_score IS NOT NULL AND g.season IN ({seasons})
  AND NOT EXISTS (
      SELECT 1 FROM goalie_starts p
      WHERE p.game_id = a.game_id AND p.team_id = a.team_id AND p.status IN ('projected', 'confirmed')
        AND p.snapshot_ts < strftime('%Y-%m-%dT%H:%M:%SZ', (SELECT min(start_ts) FROM games d WHERE d.date = g.date), ?)
  )
"""


class NothingToScore(ValueError):
    """No complete season after the burn-in has finished games."""


@dataclass(frozen=True)
class MarketEvent:
    """A yes-or-no event the model prices: one side of a market covering, or overtime (no market)."""

    name: str
    market: str | None
    side: str | None
    line: float | None

    def probability(self, dist: ScoreDist) -> float:
        if self.market is None:
            return derived.p_regulation_tie(dist)
        return derived.market_outcome(dist, self.market, self.side, self.line).win

    def happened(self, home_score: int, away_score: int, end_type: str) -> bool:
        if self.market is None:
            return end_type != "REG"
        return markets.grade(self.market, self.side, self.line, home_score, away_score) == "win"


def market_events(config: Config) -> list[MarketEvent]:
    """The puck line both ways, the totals lines in `backtest.total_lines` (half goals, so nothing
    pushes), and overtime."""
    handicap = config["betting.puck_line"]
    lines = config["backtest.total_lines"]
    if any(line % 1 != 0.5 for line in (handicap, *lines)):
        raise ValueError("the report's puck line and total lines must be half goals, so no bet pushes")
    return [
        MarketEvent(f"Home -{handicap:g} covers", markets.PUCK_LINE, "home", -handicap),
        MarketEvent(f"Away -{handicap:g} covers", markets.PUCK_LINE, "away", -handicap),
        *(MarketEvent(f"Over {line:g}", markets.TOTAL, "over", line) for line in lines),
        MarketEvent(OVERTIME, None, None, None),
    ]


@dataclass(frozen=True)
class BacktestReport:
    versions: Mapping[str, str]  # forecast name -> model_version, for the backtests
    backtested: tuple[str, ...]  # forecasts that had to be run rather than read back
    comparison: report.Comparison
    bins: Mapping[str, Sequence[ReliabilityBin]]  # win-probability reliability, all scored seasons
    calibration: Mapping[int, tuple[float, float]]  # season -> the model's Platt (intercept, slope)
    actual_starter_games: int  # scored games in which the model used a starter known only at puck drop
    ece_target: float
    markets: Mapping[str, report.EventScores]  # the model's puck line, totals and overtime, all scored seasons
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
    outcomes = db.frame(conn, _OUTCOMES_SQL)
    events = market_events(config)
    ratings_cache = RatingsCache()
    forecasts: dict[str, pd.DataFrame] = {}
    versions: dict[str, str] = {}
    by_version: dict[str, pd.DataFrame] = {}
    backtested = []
    for name, variant in ((MODEL, config), *((name, config.override(changes)) for name, changes in VARIANTS.items())):
        versions[name] = version = version_of(variant)
        wanted = events if name == MODEL else ()
        if version not in by_version:
            stored = None if rerun or not pins_code(version) else _stored_forecast(conn, version, outcomes, wanted)
            if stored is None or not _covers(stored, outcomes, scored):
                backtest = backtest_run.walk(conn, variant, finished, ratings_cache)
                backtested.append(name)
                if pins_code(version):
                    backtest_run.store(conn, backtest, version, ratings_history=name == MODEL)
                    stored = _stored_forecast(conn, version, outcomes, wanted)
                else:
                    triples = [(p.game_id, derived.p_home_win(p.dist), p.dist) for p in backtest.predictions]
                    stored = _forecast(outcomes, triples, wanted)
            by_version[version] = stored
        forecasts[name] = by_version[version]
    forecasts[ALWAYS_HOME] = report.always_home(outcomes)
    n_bins = config["backtest.calibration_bins"]
    model = forecasts[MODEL][forecasts[MODEL]["season"].isin(scored)]
    uses_actual = (config["goalie.enabled"] or config["situational.enabled"]) and config["goalie.use_actual_starters"]
    return BacktestReport(
        versions=versions,
        backtested=tuple(backtested),
        comparison=report.compare(forecasts, scored, n_bins),
        bins={name: reliability_bins(*_win_columns(forecasts[name], scored), n_bins) for name in (MODEL, RATINGS_ONLY)},
        calibration={
            int(season): (float(rows["win_intercept"].iloc[0]), float(rows["win_slope"].iloc[0]))
            for season, rows in model.groupby("season")
        },
        actual_starter_games=_actual_starter_games(conn, scored, config["backtest.as_of_lead_minutes"]) if uses_actual else 0,
        ece_target=config["backtest.ece_target"],
        markets={
            event.name: report.score_event(model[f"p:{event.name}"], model[f"y:{event.name}"], n_bins) for event in events
        },
        skipped=skipped,
    )


def _forecast(
    outcomes: pd.DataFrame, predictions: Sequence[tuple[int, float, ScoreDist]], events: Sequence[MarketEvent] = ()
) -> pd.DataFrame:
    """A report forecast from (game, win probability, distribution) triples, joined to what happened.

    Each event adds its probability (`p:<name>`) and whether it happened (`y:<name>`).
    """
    frame = pd.DataFrame(
        [
            (game_id, p_home_win, derived.expected_total(dist), dist.win_intercept, dist.win_slope,
             *(event.probability(dist) for event in events))
            for game_id, p_home_win, dist in predictions
        ],
        columns=["game_id", "p_home_win", "expected_total", *_CALIBRATION_COLUMNS, *(f"p:{e.name}" for e in events)],
    )
    joined = outcomes.merge(frame, on="game_id")
    for event in events:
        joined[f"y:{event.name}"] = [
            event.happened(home, away, end)
            for home, away, end in zip(joined["home_score"], joined["away_score"], joined["end_type"])
        ]
    extra = [column for event in events for column in (f"p:{event.name}", f"y:{event.name}")]
    return joined[[*report.FORECAST_COLUMNS, *_CALIBRATION_COLUMNS, *extra]]


def _stored_forecast(
    conn: sqlite3.Connection, version: str, outcomes: pd.DataFrame, events: Sequence[MarketEvent] = ()
) -> pd.DataFrame:
    """The newest stored prediction of every finished game under `version`."""
    rows = conn.execute(_STORED_SQL, {"version": version}).fetchall()
    return _forecast(outcomes, [(row[0], row[1], ScoreDist.from_bytes(row[2])) for row in rows], events)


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


def _covers(forecast: pd.DataFrame, outcomes: pd.DataFrame, seasons: Sequence[int]) -> bool:
    """Whether `forecast` has every finished game of `seasons`."""
    wanted = set(outcomes.loc[outcomes["season"].isin(seasons), "game_id"])
    return wanted <= set(forecast["game_id"])


def _win_columns(forecast: pd.DataFrame, seasons: Sequence[int]) -> tuple[pd.Series, pd.Series]:
    kept = forecast[forecast["season"].isin(seasons)]
    return kept["p_home_win"], kept["home_won"]


def _actual_starter_games(conn: sqlite3.Connection, seasons: Sequence[int], lead_minutes: int) -> int:
    sql = _ACTUAL_STARTER_GAMES_SQL.format(seasons=", ".join("?" * len(seasons)))
    return conn.execute(sql, (*seasons, f"-{lead_minutes} minutes")).fetchone()[0]


# --- Output -------------------------------------------------------------------------------------


def beats_baselines(result: BacktestReport) -> bool:
    """Whether the model's pooled win log loss is below every baseline's that does not leak."""
    pooled = result.comparison.pooled
    return all(pooled[MODEL].log_loss < pooled[name].log_loss for name in (RATINGS_ONLY, GOALS_ONLY, ALWAYS_HOME))


def calibrated(result: BacktestReport) -> bool:
    """Whether the model's pooled ECE is under the target."""
    return result.comparison.pooled[MODEL].ece < result.ece_target


def calibration_svg(result: BacktestReport) -> str:
    seasons = result.comparison.seasons
    n_bins = len(result.bins[MODEL])
    return reliability_svg(
        result.bins,
        title="Win probability calibration, walk-forward backtest",
        subtitle=f"{season_label(seasons[0])} to {season_label(seasons[-1])}; the model against its ratings alone",
        x_label=f"Predicted home win probability (mean of each of {n_bins} equal-count bins)",
        y_label="Observed home win rate",
        unit="games",
    )


def report_markdown(result: BacktestReport) -> str:
    comparison = result.comparison
    pooled = comparison.pooled
    model = pooled[MODEL]
    n_bins = len(result.bins[MODEL])
    season_noise = max(scores.ece_noise for scores in comparison.by_season[MODEL].values())
    gain = pooled[RATINGS_ONLY].log_loss - model.log_loss
    lines = [
        "# Walk-forward backtest: model against baselines",
        "",
        f"Seasons {season_label(comparison.seasons[0])} to {season_label(comparison.seasons[-1])}, regular season and"
        f" playoffs, {model.games:,} games.",
        "Every game is predicted from what was known before its own day, with one exception noted below.",
        "",
        f"- **{MODEL}**: `{result.versions[MODEL]}`. Ratings from goals blended with 5v5 xG, a fitted adjustment for",
        "  the opposing goalie and each team's rest and travel, and Platt-scaled win probabilities.",
        f"- **{NO_STARTERS}**: `{result.versions[NO_STARTERS]}`. The model without knowing who starts in goal:",
        "  each team's likeliest starters stand in, weighed by their usual share of starts and back-to-backs.",
        f"- **{RATINGS_ONLY}**: `{result.versions[RATINGS_ONLY]}`. No goalie or situational adjustment and no",
        "  calibration: the Phase 3 model.",
        f"- **{GOALS_ONLY}**: `{result.versions[GOALS_ONLY]}`. The model with `ratings.xg_weight: 0`.",
        f"- **{ALWAYS_HOME}**: every game gets the home win rate and the mean total of all earlier seasons.",
        "",
        f"- Log loss against the ratings alone: {model.log_loss:.4f} against {pooled[RATINGS_ONLY].log_loss:.4f},"
        f" {'better' if gain > 0 else '**not better**'} by {abs(gain):.4f}.",
        f"- Pooled ECE: {model.ece:.2%} against a target of {result.ece_target:.0%}:"
        f" {'met' if calibrated(result) else '**not met**'}.",
        f"- The model's log loss is {'below' if beats_baselines(result) else '**not** below'} that of the ratings-only,"
        " goals-only and always-home baselines.",
        "",
        "## Leakage",
        "",
        *_leakage_lines(result),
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
        f"| Bin | Games | {MODEL}: predicted | observed | {RATINGS_ONLY}: predicted | observed |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for index, (ours, base) in enumerate(zip(result.bins[MODEL], result.bins[RATINGS_ONLY]), start=1):
        lines.append(
            f"| {index} | {ours.count:,} | {ours.mean_predicted:.1%} | {ours.observed_rate:.1%}"
            f" | {base.mean_predicted:.1%} | {base.observed_rate:.1%} |"
        )
    lines += [
        "",
        "The model's Platt scaling, fit on earlier seasons only: logit(p) becomes intercept + slope x logit(p).",
        "",
        "| Season | Intercept | Slope |",
        "|---|---:|---:|",
        *(
            f"| {season_label(season)} | {intercept:+.3f} | {slope:.3f} |"
            for season, (intercept, slope) in result.calibration.items()
        ),
        "",
        "## Puck line, totals and overtime",
        "",
        "The model's probability of each event, from the same score distributions, against how often it",
        "happened. No lines are stored for past games, so this checks the probabilities, not betting results.",
        "",
        "| Event | Games | Predicted | Observed | Log loss | ECE | ECE from noise alone |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {name} | {scores.games:,} | {scores.mean_predicted:.1%} | {scores.observed_rate:.1%}"
            f" | {scores.log_loss:.4f} | {scores.ece:.2%} | {scores.ece_noise:.2%} |"
            for name, scores in result.markets.items()
        ),
        "",
        "## Seasons not scored",
        "",
    ]
    lines += [f"- {season_label(season)}: {reason}" for season, reason in result.skipped.items()] or ["None."]
    lines.append("")
    return "\n".join(lines)


def _leakage_lines(result: BacktestReport) -> list[str]:
    games = result.comparison.pooled[MODEL].games
    if not result.actual_starter_games:
        return ["None: no prediction used anything from its own day or later."]
    pooled = result.comparison.pooled
    difference = pooled[NO_STARTERS].log_loss - pooled[MODEL].log_loss
    return [
        f"Mild, in {result.actual_starter_games:,} of {games:,} games: no starting goalie was on record before those",
        f"games, so the {MODEL.lower()} used the goalie who did start, which is certain only at puck drop. Nothing else",
        "comes from a game's own day or later.",
        f"\"{NO_STARTERS}\" is the same model without that knowledge; its log loss is {pooled[NO_STARTERS].log_loss:.4f},",
        f"{abs(difference):.4f} {'worse' if difference > 0 else 'better'} than the model's.",
    ]
