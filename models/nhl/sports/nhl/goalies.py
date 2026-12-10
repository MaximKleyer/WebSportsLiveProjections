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

When nobody has announced a team's starter, the game weighs its likeliest starters instead
(CLAUDE.md's starter-uncertainty mode: "mixes the two most likely starters"): `start_odds` gives
each goalie's usual share of the team's starts and `likely_starters` the few likeliest tonight,
since the goalie who started last night rarely starts the second game of a back-to-back.

Every input here is a table of goalie appearances, one row per goalie per game, read as of a
snapshot by the adapter.
"""

import math
from collections.abc import Mapping, Sequence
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


def start_odds(current: pd.DataFrame, previous: pd.DataFrame, prior_weight: float) -> dict[int, dict[int, float]]:
    """team -> goalie -> share of the team's games he is expected to start.

    From who was in net: this season's net shares (weighted as the ratings weight their games)
    plus last season's, which count as `prior_weight` games in all and fade as the ratings' prior
    does.
    """
    weights: dict[int, dict[int, float]] = {}
    for team, goalie, weight in current[list(SHARE_COLUMNS)].itertuples(index=False):
        team_weights = weights.setdefault(int(team), {})
        team_weights[int(goalie)] = team_weights.get(int(goalie), 0.0) + float(weight)
    before = previous.groupby("team_id")["weight"].sum() if len(previous) else pd.Series(dtype=float)
    for team, goalie, weight in previous[list(SHARE_COLUMNS)].itertuples(index=False):
        if before[team] > 0:
            team_weights = weights.setdefault(int(team), {})
            team_weights[int(goalie)] = team_weights.get(int(goalie), 0.0) + prior_weight * float(weight) / before[team]
    return {
        team: {goalie: weight / sum(team_weights.values()) for goalie, weight in team_weights.items()}
        for team, team_weights in weights.items()
        if sum(team_weights.values()) > 0
    }


def on_roster(team_odds: Mapping[int, float], roster: Sequence[int], workloads: Mapping[int, float]) -> dict[int, float]:
    """A team's usual shares of starts, limited to the goalies on its roster.

    A goalie new to the team (signed or traded for) has no share of its starts yet: he counts his
    share of his previous team's (`workloads`). A goalie with neither counts as none.
    """
    weights = {goalie: team_odds.get(goalie, workloads.get(goalie, 0.0)) for goalie in roster}
    total = sum(weights.values())
    return {goalie: weight / total for goalie, weight in weights.items()} if total > 0 else {}


def workloads(odds: Mapping[int, Mapping[int, float]]) -> dict[int, float]:
    """goalie -> his usual share of starts, on whichever team gives him the most."""
    shares: dict[int, float] = {}
    for team_odds in odds.values():
        for goalie, share in team_odds.items():
            shares[goalie] = max(shares.get(goalie, 0.0), share)
    return shares


def likely_starters(
    odds: Mapping[int, float], yesterday: int | None, repeat_rate: float | None, count: int
) -> tuple[tuple[int, float], ...]:
    """The `count` goalies likeliest to start, with the chances they do, summing to one.

    `odds` are the team's usual shares of starts. On the second night of a back-to-back
    (`yesterday` started the night before) he starts again with probability `repeat_rate`, and
    the others share the rest in proportion to their usual shares. Without a repeat rate (nothing
    to fit it on yet) the usual shares stand.
    """
    chances = {goalie: share for goalie, share in odds.items() if share > 0}
    if yesterday is not None and repeat_rate is not None:
        others = {goalie: share for goalie, share in chances.items() if goalie != yesterday}
        rest = sum(others.values())
        chances = {yesterday: repeat_rate if rest > 0 else 1.0,
                   **{goalie: (1 - repeat_rate) * share / rest for goalie, share in others.items()}}
    top = sorted(chances.items(), key=lambda item: (-item[1], item[0]))[:count]
    total = sum(chance for _, chance in top)
    return tuple((goalie, chance / total) for goalie, chance in top) if total > 0 else ()


def pregame_starter(announcements: pd.DataFrame) -> tuple[int, str] | None:
    """(goalie, status) from one team's starter announcements, oldest first: the latest
    confirmed starter if there is one, otherwise the latest projected one."""
    for status in ("confirmed", "projected"):
        rows = announcements[announcements["status"] == status]
        if len(rows):
            return int(rows["goalie_id"].iloc[-1]), status
    return None
