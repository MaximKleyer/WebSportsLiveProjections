"""Goalie ratings, and how much of its goaltending a team's rating has already absorbed.

A goalie's rating is goals saved above expected (GSAx) per shot on goal: the xG of the unblocked
attempts he faced minus the goals he allowed, divided by the shots on goal he faced plus
`prior_shots`. The extra shots are league-average play, so the rating is shrunk heavily toward
zero. Each season's xG is first rescaled so that the league's goalies together save exactly what
is expected: the xG model runs a few percent hot, by a different amount each season, and without
the rescaling every goalie would look better than average.

A team's rating is fit to the goals it allowed as well as to xG, so it already contains some of
its goaltending: the share of the rating that comes from goals (`goals_share`), times the
goalies who were in net for the games behind the rating, weighted as the rating weights those
games. The preseason prior carries the same from last season, regressed like the rating. The
game model therefore adjusts a game for the difference between tonight's starter and what the
rating has absorbed (`goalie_edge`). With ratings fit to goals alone that is exactly "the
starter relative to the team's average goalie"; with xG in the blend, less of the average goalie
is subtracted, because the rating never saw that part.

Every input here is a table of goalie appearances, one row per goalie per game, read as of a
snapshot by the adapter.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

# One row per goalie per game: `shots` are shots on goal faced, `rated_shots` those with an xG;
# `xg` and `goals` cover the unblocked attempts with an xG (a goalie in net, in the xG model's scope).
APPEARANCE_COLUMNS = ("game_id", "season", "date", "team_id", "goalie_id", "shots", "rated_shots", "xg", "goals")
SHARE_COLUMNS = ("team_id", "goalie_id", "weight")


@dataclass(frozen=True)
class GoalieRatings:
    per_shot: Mapping[int, float]  # goalie_id -> shrunk GSAx per shot on goal
    goals_per_shot: float  # league goals per shot on goal, on the rated shots; nan before any exist

    def of(self, goalie_id: int) -> float:
        """A goalie with no rated shots is league average."""
        return self.per_shot.get(goalie_id, 0.0)


@dataclass(frozen=True)
class TeamGoaltending:
    absorbed: float  # GSAx per shot that the team's rating already reflects
    expected: float  # GSAx per shot of the team's recent mix of goalies: the guess when the starter is unknown


def rate_goalies(appearances: pd.DataFrame, prior_shots: float) -> GoalieRatings:
    """Shrunk GSAx per shot for every goalie in `appearances`."""
    by_season = appearances.groupby("season")[["xg", "goals"]].sum()
    goals_per_xg = (by_season["goals"] / by_season["xg"]).where(by_season["xg"] > 0, 0.0)
    saved = appearances["xg"] * appearances["season"].map(goals_per_xg) - appearances["goals"]
    totals = pd.DataFrame({"saved": saved, "shots": appearances["rated_shots"]}).groupby(appearances["goalie_id"]).sum()
    per_shot = totals["saved"] / (totals["shots"] + prior_shots)
    shots = float(appearances["rated_shots"].sum())
    goals_per_shot = float(appearances["goals"].sum()) / shots if shots else math.nan
    return GoalieRatings({int(goalie): float(value) for goalie, value in per_shot.items()}, goals_per_shot)


def net_shares(appearances: pd.DataFrame, weight_by_date: pd.Series) -> pd.DataFrame:
    """Weighted games in net, per team and goalie (SHARE_COLUMNS).

    A game counts `weight_by_date[its date]`, split between the team's goalies by shots faced.
    """
    game_shots = appearances.groupby(["game_id", "team_id"])["shots"].transform("sum")
    share = (appearances["shots"] / game_shots).where(game_shots > 0, 0.0)
    weight = appearances["date"].map(weight_by_date) * share
    shares = weight.groupby([appearances["team_id"], appearances["goalie_id"]]).sum()
    return shares.rename("weight").reset_index()[list(SHARE_COLUMNS)]


def team_goaltending(
    current: pd.DataFrame,
    previous: pd.DataFrame,
    ratings: GoalieRatings,
    *,
    goals_share: float,
    previous_goals_share: float,
    prior_weight: float,
    prior_keep: float,
) -> dict[int, TeamGoaltending]:
    """Per team: the goaltending its rating has absorbed, and its expected goalie.

    `current` and `previous` are net shares (this season as the rating weights its games, and
    last season as its final rating did). The rating is an average over this season's weighted
    games and a prior worth `prior_weight` games, which holds `prior_keep` of last season's
    rating.
    """
    now, before = _weighted(current, ratings), _weighted(previous, ratings)
    teams = {}
    for team in sorted(set(now) | set(before)):
        rated, weight = now.get(team, (0.0, 0.0))
        rated_before, weight_before = before.get(team, (0.0, 0.0))
        last_season = rated_before / weight_before if weight_before > 0 else 0.0
        total = weight + prior_weight
        absorbed = (
            (goals_share * rated + prior_weight * prior_keep * previous_goals_share * last_season) / total
            if total > 0
            else 0.0
        )
        teams[team] = TeamGoaltending(absorbed, rated / weight if weight > 0 else last_season)
    return teams


def _weighted(shares: pd.DataFrame, ratings: GoalieRatings) -> dict[int, tuple[float, float]]:
    """team -> (sum of weight x goalie rating, sum of weight)."""
    totals: dict[int, tuple[float, float]] = {}
    for team, goalie, weight in shares[list(SHARE_COLUMNS)].itertuples(index=False):
        rated, total = totals.get(int(team), (0.0, 0.0))
        totals[int(team)] = (rated + weight * ratings.of(int(goalie)), total + weight)
    return totals


def goalie_edge(goalie_rating: float, team: TeamGoaltending, goals_per_shot: float) -> float:
    """The share of the opponent's expected goals that the goalie in net removes.

    A goalie who saves `x` goals per shot more than the team's rating assumes removes
    x / goals_per_shot of the goals that rating expects. Zero until there are rated shots.
    """
    if not goals_per_shot > 0:
        return 0.0
    return (goalie_rating - team.absorbed) / goals_per_shot


def pregame_starter(announcements: pd.DataFrame) -> tuple[int, str] | None:
    """(goalie, status) from one team's starter announcements, oldest first: the latest
    confirmed starter if there is one, otherwise the latest projected one."""
    for status in ("confirmed", "projected"):
        rows = announcements[announcements["status"] == status]
        if len(rows):
            return int(rows["goalie_id"].iloc[-1]), status
    return None
