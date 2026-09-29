"""The sport adapter contract. Adapters depend on core; core never imports from sports."""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import pandas as pd

from core.game_model.score_dist import ScoreDist
from core.season.standings import PlayoffSpec, StandingsRules


class SportAdapter(ABC):
    """Everything sport-specific that the shared core needs.

    Methods that take `as_of` may only use information known strictly before it.
    """

    @abstractmethod
    def load_games(self, season: int) -> pd.DataFrame:
        """Every regular-season and playoff game of `season`, one row per game."""

    @abstractmethod
    def build_features(self, game_id: int, as_of: datetime) -> dict[str, Any]:
        """Game-level model inputs for `game_id`, known before `as_of`."""

    @abstractmethod
    def team_ratings(self, as_of: datetime) -> pd.DataFrame:
        """One row per team, fit only on games played on dates before `as_of`."""

    @abstractmethod
    def score_distribution(self, game_id: int, as_of: datetime) -> ScoreDist:
        """Regulation score distribution and overtime split for `game_id`."""

    @abstractmethod
    def standings_rules(self) -> StandingsRules:
        """Points per result and tiebreakers."""

    @abstractmethod
    def playoff_format(self) -> PlayoffSpec:
        """Playoff qualification and bracket."""
