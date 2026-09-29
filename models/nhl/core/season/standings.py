"""Standings contracts shared by the season simulator and the sport adapters.

Standings tables and tiebreak application arrive in Phase 7.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StandingsRules:
    """How results turn into standings points."""

    points_win: int
    points_otl: int  # overtime or shootout loss


@dataclass(frozen=True)
class PlayoffSpec:
    """Which teams qualify for the playoffs."""

    division_qualifiers: int  # top N in each division
    wildcards_per_conference: int
