"""Unblocked shot attempts from NHL play-by-play, with the raw ingredients of the xG features.

Rink coordinates are feet with center ice at (0, 0) and the goal lines at x = +/-89. Each
attempt is normalized so its team attacks the net at +x, using the play's
`homeTeamDefendingSide` (it agrees with the zone codes on 99.9% of shots).

situationCode is four digits: away goalie in net, away skaters, home skaters, home goalie in net.
"""

from typing import Any

from core.data.store import ShotRow

UNBLOCKED = frozenset({"goal", "shot-on-goal", "missed-shot"})
ATTEMPTS = UNBLOCKED | {"blocked-shot"}  # every attempt, owned by the shooting team, opens a rebound window
SHOOTOUT = "SO"


def parse_shots(payload: dict[str, Any]) -> list[ShotRow]:
    """Every unblocked attempt outside the shootout, in play order."""
    game_id, home_id = payload["id"], payload["homeTeam"]["id"]
    shots = []
    last_attempt: dict[tuple[int, int], int] = {}  # (period, team) -> seconds
    last_located: tuple[int, int, float, str] | None = None  # (period, seconds, raw x, event type)
    for play in sorted(payload["plays"], key=lambda play: play["sortOrder"]):
        if play["periodDescriptor"]["periodType"] == SHOOTOUT:
            break
        period = play["periodDescriptor"]["number"]
        seconds = clock_seconds(play["timeInPeriod"])
        details = play.get("details", {})
        kind = play["typeDescKey"]
        if kind in UNBLOCKED:
            shots.append(_shot(game_id, home_id, play, period, seconds, last_attempt, last_located))
        if kind in ATTEMPTS:
            last_attempt[period, details["eventOwnerTeamId"]] = seconds
        if "xCoord" in details:
            last_located = (period, seconds, details["xCoord"], kind)
    return shots


def _shot(
    game_id: int,
    home_id: int,
    play: dict[str, Any],
    period: int,
    seconds: int,
    last_attempt: dict[tuple[int, int], int],
    last_located: tuple[int, int, float, str] | None,
) -> ShotRow:
    details = play["details"]
    team = details["eventOwnerTeamId"]
    direction = _direction(team == home_id, play.get("homeTeamDefendingSide"), details)
    x, y = details.get("xCoord"), details.get("yCoord")
    shooter_skaters, defender_skaters, defender_goalie = _strength(play.get("situationCode"), team == home_id)
    previous_attempt = last_attempt.get((period, team))
    located_now = last_located is not None and last_located[0] == period
    return ShotRow(
        game_id=game_id,
        event_id=play["eventId"],
        team_id=team,
        shooter_id=details.get("shootingPlayerId", details.get("scoringPlayerId")),
        goalie_id=details.get("goalieInNetId"),
        period=period,
        period_time_s=seconds,
        event_type=play["typeDescKey"],
        x=None if x is None or direction is None else direction * x,
        y=None if y is None or direction is None else direction * y,
        shot_type=details.get("shotType"),
        shooter_skaters=shooter_skaters,
        defender_skaters=defender_skaters,
        empty_net=int(defender_goalie == 0 if defender_goalie is not None else details.get("goalieInNetId") is None),
        prev_shot_gap_s=_gap(seconds, previous_attempt),
        prev_event_gap_s=_gap(seconds, last_located[1]) if located_now else None,
        prev_event_x=last_located[2] * direction if located_now and direction is not None else None,
        prev_event_type=last_located[3] if located_now else None,
    )


def _gap(now: int, before: int | None) -> int | None:
    """Seconds since `before`; unknown if there is none or the clock runs backwards (bad data)."""
    return None if before is None or now < before else now - before


def _direction(shooter_is_home: bool, home_defending_side: str | None, details: dict[str, Any]) -> int | None:
    """+1 if the shooting team attacks the net at +x, -1 if at -x, None if unknown."""
    if home_defending_side in ("left", "right"):
        home_attacks_positive = home_defending_side == "left"
        return 1 if home_attacks_positive == shooter_is_home else -1
    zone, x = details.get("zoneCode"), details.get("xCoord")
    if x is None or x == 0 or zone not in ("O", "D"):
        return None
    toward_positive = (x > 0) == (zone == "O")
    return 1 if toward_positive else -1


def _strength(situation: str | None, shooter_is_home: bool) -> tuple[int | None, int | None, int | None]:
    """(shooter skaters, defender skaters, defending goalie in net) from a situationCode."""
    if situation is None or len(situation) != 4 or not situation.isdigit():
        return None, None, None
    away_goalie, away_skaters, home_skaters, home_goalie = (int(digit) for digit in situation)
    if shooter_is_home:
        return home_skaters, away_skaters, away_goalie
    return away_skaters, home_skaters, home_goalie


def clock_seconds(clock: str) -> int:
    """'MM:SS' as seconds; minutes may exceed 59 (a goalie's time on ice)."""
    minutes, seconds = clock.split(":")
    return int(minutes) * 60 + int(seconds)
