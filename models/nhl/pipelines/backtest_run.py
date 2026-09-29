"""`nhl backtest`: walk-forward predictions for every finished game, stored with the model version.

Predictions are appended to `predictions` (the database rejects any whose as_of is not before
puck drop) and each game day's ratings go to `ratings_history`.
"""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from core.config import Config
from core.data import db
from core.eval.backtest import GamePrediction, walk_forward
from core.eval.metrics import log_loss
from core.game_model import derived
from sports.nhl.adapter import NhlAdapter

_INSERT_PREDICTION = """
INSERT INTO predictions (game_id, model_version, created_ts, as_of, home_xg, away_xg, p_home_win, dist_blob)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""
_INSERT_RATINGS = """
INSERT OR REPLACE INTO ratings_history (team_id, as_of, off, def, home_adv, model_version) VALUES (?, ?, ?, ?, ?, ?)
"""


@dataclass(frozen=True)
class SeasonSummary:
    season: int
    games: int
    log_loss: float
    accuracy: float
    mean_predicted_total: float
    mean_actual_total: float


def run(conn: sqlite3.Connection, config: Config, seasons: Sequence[int], model_version: str) -> list[SeasonSummary]:
    adapter = NhlAdapter(conn, config)
    created = db.now_ts()
    by_season: dict[int, list[GamePrediction]] = {}
    for prediction in walk_forward(adapter, seasons, lambda date: db.parse_ts(adapter.day_snapshot(date).as_of)):
        by_season.setdefault(prediction.season, []).append(prediction)
    for season, predictions in by_season.items():
        with db.transaction(conn):
            conn.executemany(_INSERT_PREDICTION, [_prediction_row(p, model_version, created) for p in predictions])
            conn.executemany(_INSERT_RATINGS, _ratings_rows(adapter, predictions, model_version))
    return [_summary(conn, season, predictions) for season, predictions in by_season.items()]


def _prediction_row(prediction: GamePrediction, model_version: str, created: str) -> tuple[object, ...]:
    return (
        prediction.game_id,
        model_version,
        created,
        db.format_ts(prediction.as_of),
        prediction.features["lambda_home"],
        prediction.features["lambda_away"],
        derived.p_home_win(prediction.dist),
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
