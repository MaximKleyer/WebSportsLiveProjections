"""`nhl backtest`: walk-forward predictions for every finished game.

`walk` predicts and keeps nothing. `store` appends the predictions to `predictions` (the database
rejects any whose as_of is not before puck drop) and writes each game day's ratings to
`ratings_history`. A backtest is stored only under a model_version that pins the code, a clean
commit: predictions made from an uncommitted tree could never be told apart from later ones
under the same label, and nothing reads them back.
"""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from core.config import Config, pins_code
from core.data import db
from core.eval.backtest import GamePrediction, walk_forward
from core.eval.metrics import log_loss
from core.game_model import derived
from sports.nhl.adapter import ACTUAL, NhlAdapter, RatingsCache

_INSERT_PREDICTION = """
INSERT INTO predictions (game_id, model_version, created_ts, as_of, home_xg, away_xg, p_home_win, p_home_pl, dist_blob)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_INSERT_RATINGS = """
INSERT OR REPLACE INTO ratings_history (team_id, as_of, off, def, home_adv, model_version) VALUES (?, ?, ?, ?, ?, ?)
"""


@dataclass(frozen=True)
class Backtest:
    adapter: NhlAdapter
    predictions: list[GamePrediction]

    @property
    def actual_starters(self) -> int:
        """Games predicted with a starter known only at puck drop (the flagged leak)."""
        return sum(
            ACTUAL in (p.features["home_starter_source"], p.features["away_starter_source"]) for p in self.predictions
        )


@dataclass(frozen=True)
class SeasonSummary:
    season: int
    games: int
    log_loss: float
    accuracy: float
    mean_predicted_total: float
    mean_actual_total: float


@dataclass(frozen=True)
class BacktestRun:
    summaries: list[SeasonSummary]
    stored: bool
    actual_starters: int


def walk(
    conn: sqlite3.Connection, config: Config, seasons: Sequence[int], ratings_cache: RatingsCache | None = None
) -> Backtest:
    """Predict every finished game of `seasons`, each as of its own day. Nothing is stored."""
    adapter = NhlAdapter(conn, config, ratings_cache)
    as_of_for_date = lambda day: db.parse_ts(adapter.day_snapshot(day).as_of)  # noqa: E731
    return Backtest(adapter, list(walk_forward(adapter, seasons, as_of_for_date)))


def store(conn: sqlite3.Connection, backtest: Backtest, model_version: str, *, ratings_history: bool = True) -> None:
    """Append the predictions, and optionally each game day's ratings, under `model_version`."""
    created = db.now_ts()
    handicap = backtest.adapter.config["betting.puck_line"]
    by_season: dict[int, list[GamePrediction]] = {}
    for prediction in backtest.predictions:
        by_season.setdefault(prediction.season, []).append(prediction)
    for predictions in by_season.values():
        with db.transaction(conn):
            conn.executemany(
                _INSERT_PREDICTION, [_prediction_row(p, model_version, created, handicap) for p in predictions]
            )
            if ratings_history:
                conn.executemany(_INSERT_RATINGS, _ratings_rows(backtest.adapter, predictions, model_version))


def run(conn: sqlite3.Connection, config: Config, seasons: Sequence[int], model_version: str) -> BacktestRun:
    backtest = walk(conn, config, seasons)
    stored = pins_code(model_version)
    if stored:
        store(conn, backtest, model_version)
    return BacktestRun(summarize(conn, backtest), stored, backtest.actual_starters)


def summarize(conn: sqlite3.Connection, backtest: Backtest) -> list[SeasonSummary]:
    by_season: dict[int, list[GamePrediction]] = {}
    for prediction in backtest.predictions:
        by_season.setdefault(prediction.season, []).append(prediction)
    return [_summary(conn, season, predictions) for season, predictions in by_season.items()]


def _prediction_row(prediction: GamePrediction, model_version: str, created: str, handicap: float) -> tuple[object, ...]:
    """A backtest knows no market total, so p_over and total_line stay empty."""
    return (
        prediction.game_id,
        model_version,
        created,
        db.format_ts(prediction.as_of),
        prediction.features["lambda_home"],
        prediction.features["lambda_away"],
        derived.p_home_win(prediction.dist),
        derived.p_home_puck_line(prediction.dist, handicap),
        prediction.dist.to_bytes(),
    )


def _ratings_rows(adapter: NhlAdapter, predictions: Sequence[GamePrediction], model_version: str) -> list[tuple[object, ...]]:
    rows = []
    for as_of in sorted({p.as_of for p in predictions}):
        stamp = db.format_ts(as_of)
        ratings = adapter.team_ratings(as_of)
        rows += [
            (int(team["team_id"]), stamp, float(team["off"]), float(team["def"]), float(team["home_adv"]), model_version)
            for _, team in ratings.iterrows()
        ]
    return rows


def _summary(conn: sqlite3.Connection, season: int, predictions: Sequence[GamePrediction]) -> SeasonSummary:
    results = {
        row["game_id"]: row
        for row in conn.execute("SELECT game_id, home_score, away_score FROM games WHERE season = ?", (season,))
    }
    home_won = np.array([results[p.game_id]["home_score"] > results[p.game_id]["away_score"] for p in predictions])
    p_home = np.array([derived.p_home_win(p.dist) for p in predictions])
    actual_total = [results[p.game_id]["home_score"] + results[p.game_id]["away_score"] for p in predictions]
    return SeasonSummary(
        season=season,
        games=len(predictions),
        log_loss=log_loss(p_home, home_won.astype(int)),
        accuracy=float(np.mean((p_home > 0.5) == home_won)),
        mean_predicted_total=float(np.mean([derived.expected_total(p.dist) for p in predictions])),
        mean_actual_total=float(np.mean(actual_total)),
    )
