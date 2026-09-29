from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from core.eval.backtest import walk_forward
from core.game_model.score_dist import ScoreDist

GAMES = pd.DataFrame({
    "game_id": [3, 1, 2, 4],
    "date": ["2024-10-09", "2024-10-08", "2024-10-08", "2024-10-10"],
    "home_score": [2, 3, 1, None],  # game 4 is unplayed
})


class FakePredictor:
    def __init__(self) -> None:
        self.calls: list[tuple[int, datetime]] = []

    def load_games(self, season: int) -> pd.DataFrame:
        return GAMES

    def build_features(self, game_id: int, as_of: datetime) -> dict[str, Any]:
        return {"game": game_id}

    def score_distribution(self, game_id: int, as_of: datetime) -> ScoreDist:
        self.calls.append((game_id, as_of))
        return ScoreDist(np.full((2, 2), 0.25), 0.5)


def as_of(date: str) -> datetime:
    return datetime.fromisoformat(f"{date}T12:00:00+00:00").astimezone(timezone.utc)


def test_finished_games_are_predicted_day_by_day() -> None:
    predictor = FakePredictor()
    predictions = list(walk_forward(predictor, [20242025], as_of))
    assert [p.game_id for p in predictions] == [1, 2, 3]
    assert [call[1] for call in predictor.calls] == [as_of("2024-10-08"), as_of("2024-10-08"), as_of("2024-10-09")]
    assert predictions[0].features == {"game": 1}
