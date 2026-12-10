"""Preseason priors: last season's final ratings, regressed toward league average.

A team missing from last season takes its predecessor's rating (a relocation or rename that got
a new team id); a team with neither starts at league average. League scoring and home ice carry
over unregressed. The prior's weight fades as games accumulate (see poisson_ratings).
"""

import math
from collections.abc import Mapping, Sequence

from core.ratings.poisson_ratings import Prior, Ratings


def season_prior(
    previous: Ratings,
    teams: Sequence[int],
    regression: float,
    predecessors: Mapping[int, int],
) -> Prior:
    """Each team at (1 - regression) x its (or its predecessor's) final rating last season."""
    index = {team: position for position, team in enumerate(previous.teams)}

    def carried(values: tuple[float, ...], team: int) -> float:
        source = team if team in index else predecessors.get(team)
        return (1 - regression) * values[index[source]] if source in index else 0.0

    return Prior(
        intercept=previous.intercept,
        home=previous.home,
        offense={team: carried(previous.offense, team) for team in teams},
        defense={team: carried(previous.defense, team) for team in teams},
    )


def opening_prior(goals_per_game: float, home_advantage: float) -> Prior:
    """For the first season, with nothing earlier: every team average."""
    return Prior(intercept=math.log(goals_per_game), home=home_advantage, offense={}, defense={})
