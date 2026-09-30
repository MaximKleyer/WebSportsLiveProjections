"""The terms that move a team's scoring rate in one game: situation, and the goalie it faces.

Situation is back-to-backs (skaters and starting goalie), rest and travel, known before the
game from the schedule and from who played the day before. The goalie term is the opposing
starter's edge over what the defending team's rating already assumes (sports.nhl.goalies).

The terms feed `core.game_model.adjustments`, whose coefficients are fit on earlier seasons. A
team's rate is moved by its own situation (the `att_` terms) and by its opponent's situation and
goalie (the `def_` terms).
"""

import math
from dataclasses import dataclass
from datetime import date

SITUATION_TERMS = (
    "att_back_to_back",
    "att_rest",
    "att_travel",
    "def_back_to_back",
    "def_rest",
    "def_travel",
    "def_goalie_back_to_back",
)
GOALIE_TERM = "def_goalie"
TERMS = (*SITUATION_TERMS, GOALIE_TERM)
NO_TERMS = (math.nan,) * len(TERMS)  # nothing known: every term counts as typical
# The goalie term is the share of the expected goals the goalie removes, so taken at face value
# its coefficient is -1. The situational terms have no such natural size: their priors centre on 0.
GOALIE_FACE_VALUE = -1.0
HOME_ATTACKING, AWAY_ATTACKING = "home", "away"  # the groups a rate adjustment keeps typical values for


@dataclass(frozen=True)
class TeamSituation:
    rest_days: int | None  # full days off since the team's previous game this season; None before its first
    travel_hours: float  # clock shift between that game's venue and this one, in hours
    # The starting goalie played the day before: 1 or 0 for a known starter, the chance he did when
    # only his likelihood is known, None when nothing is.
    goalie_played_yesterday: float | None


def coefficient_priors(situational_sd: float, goalie_sd: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(means, sds) of the normal priors on the coefficients of TERMS."""
    situational = len(SITUATION_TERMS)
    return (0.0,) * situational + (GOALIE_FACE_VALUE,), (situational_sd,) * situational + (goalie_sd,)


def team_situation(
    game_date: str,
    venue_zone_min: float | None,
    last_game: tuple[str, float | None] | None,
    goalie_played_yesterday: float | None,
) -> TeamSituation:
    """`last_game` is (date, venue zone) of the team's previous game this season.

    A venue zone is its local time minus Eastern time, in minutes. Travel is unknown, and
    counted as none, when either venue's zone is missing.
    """
    if last_game is None:
        return TeamSituation(None, 0.0, goalie_played_yesterday)
    last_date, last_zone = last_game
    rest_days = (date.fromisoformat(game_date) - date.fromisoformat(last_date)).days - 1
    known = not (_missing(venue_zone_min) or _missing(last_zone))
    return TeamSituation(rest_days, abs(venue_zone_min - last_zone) / 60 if known else 0.0, goalie_played_yesterday)


def _missing(value: float | None) -> bool:
    return value is None or math.isnan(value)


def situation_terms(
    attacker: TeamSituation, defender: TeamSituation, rest_cap_days: int, travel_cap_hours: float
) -> tuple[float, ...]:
    """The SITUATION_TERMS for one team's scoring rate against `defender`.

    Back-to-back is 0 or 1. Rest is the days off beyond one, up to `rest_cap_days` (a first game
    counts as fully rested), so a back-to-back and a normal one-day gap both score 0. Travel is
    hours of clock shift, capped. The goalie term is NaN when the starter is unknown.
    """
    goalie = defender.goalie_played_yesterday
    return (
        *_skater_terms(attacker, rest_cap_days, travel_cap_hours),
        *_skater_terms(defender, rest_cap_days, travel_cap_hours),
        math.nan if goalie is None else float(goalie),
    )


def _skater_terms(team: TeamSituation, rest_cap_days: int, travel_cap_hours: float) -> tuple[float, float, float]:
    rest_days = rest_cap_days if team.rest_days is None else team.rest_days
    return (
        float(rest_days == 0),
        float(max(min(rest_days, rest_cap_days), 1) - 1),
        min(team.travel_hours, travel_cap_hours),
    )
