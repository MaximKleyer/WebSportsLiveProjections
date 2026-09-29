"""Walk-forward backtest: predict every finished game from what was known before its day.

Typed against a Protocol rather than sports.base.SportAdapter, which core must not import; every
SportAdapter satisfies it.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import pandas as pd

from core.game_model.score_dist import ScoreDist


class Predictor(Protocol):
    def load_games(self, season: int) -> pd.DataFrame: ...

    def build_features(self, game_id: int, as_of: datetime) -> dict[str, Any]: ...

    def score_distribution(self, game_id: int, as_of: datetime) -> ScoreDist: ...


@dataclass(frozen=True)
class GamePrediction:
    game_id: int
    season: int
    as_of: datetime
    features: dict[str, Any]
    dist: ScoreDist


def walk_forward(
    predictor: Predictor, seasons: Sequence[int], as_of_for_date: Callable[[str], datetime]
) -> Iterator[GamePrediction]:
    """Every finished game of `seasons`, in date order, each predicted as of its own day."""
    for season in seasons:
        games = predictor.load_games(season)
        finished = games[games["home_score"].notna()]
        for date, day in finished.groupby("date", sort=True):
            as_of = as_of_for_date(str(date))
            for game_id in day["game_id"].tolist():
                yield GamePrediction(
                    game_id,
                    season,
                    as_of,
                    predictor.build_features(game_id, as_of),
                    predictor.score_distribution(game_id, as_of),
                )
