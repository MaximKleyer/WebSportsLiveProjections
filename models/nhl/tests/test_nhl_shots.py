"""Shot extraction from play-by-play: real games and hand-built play sequences."""

import json
from pathlib import Path
from typing import Any

from sports.nhl.shots import parse_shots

FIXTURES = Path(__file__).parent / "fixtures" / "nhl"
PIT, TBL = 5, 14
HOME, AWAY = 1, 2


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def test_every_unblocked_attempt_outside_the_shootout_is_a_shot() -> None:
    payload = fixture("pbp_2021020001")
    shots = parse_shots(payload)
    unblocked = [p for p in payload["plays"] if p["typeDescKey"] in ("goal", "shot-on-goal", "missed-shot")]
    assert [shot.event_id for shot in shots] == [p["eventId"] for p in sorted(unblocked, key=lambda p: p["sortOrder"])]
    assert sum(shot.event_type == "goal" for shot in shots) == 8


def test_empty_net_goals_and_strength_come_from_the_situation_code() -> None:
    empty_net = [shot for shot in parse_shots(fixture("pbp_2021020001")) if shot.empty_net]
    # Pittsburgh's three empty-netters, scored 5 skaters against 6 with Tampa's net empty.
    assert [(shot.team_id, shot.event_type, shot.shooter_skaters, shot.defender_skaters) for shot in empty_net
            if shot.event_type == "goal"] == [(PIT, "goal", 5, 6)] * 3
    assert all(shot.goalie_id is None for shot in empty_net if shot.event_type == "goal")


def test_coordinates_are_normalized_toward_the_attacked_net() -> None:
    payload = fixture("pbp_2021020001")
    zones = {p["eventId"]: p["details"].get("zoneCode") for p in payload["plays"] if "details" in p}
    shots = parse_shots(payload)
    assert all(shot.x > 0 for shot in shots if zones[shot.event_id] == "O")
    assert all(shot.x < 0 for shot in shots if zones[shot.event_id] == "D")


def test_shootout_attempts_are_not_shots() -> None:
    shots = parse_shots(fixture("pbp_2021020006"))
    assert {shot.period for shot in shots} <= {1, 2, 3, 4}
    assert sum(shot.event_type == "goal" for shot in shots) == 4  # 2-2 before the shootout


def play(
    event_id: int,
    clock: str,
    kind: str,
    team: int,
    x: float | None = None,
    period: int = 1,
    side: str | None = "left",
    situation: str = "1551",
) -> dict[str, Any]:
    details: dict[str, Any] = {"eventOwnerTeamId": team}
    if x is not None:
        details |= {"xCoord": x, "yCoord": 10, "zoneCode": "O"}
    if kind in ("goal", "shot-on-goal", "missed-shot"):
        details["goalieInNetId"] = 900 + team
    entry = {
        "eventId": event_id,
        "sortOrder": event_id,
        "periodDescriptor": {"number": period, "periodType": "REG"},
        "timeInPeriod": clock,
        "situationCode": situation,
        "typeDescKey": kind,
        "details": details,
    }
    if side is not None:
        entry["homeTeamDefendingSide"] = side
    return entry


def game(*plays: dict[str, Any]) -> dict[str, Any]:
    return {"id": 1, "homeTeam": {"id": HOME}, "awayTeam": {"id": AWAY}, "plays": list(plays)}


def test_previous_attempt_and_event_ingredients() -> None:
    shots = parse_shots(game(
        play(1, "00:10", "faceoff", HOME, x=0),
        play(2, "00:12", "shot-on-goal", HOME, x=60),  # 2 s after a neutral-zone faceoff
        play(3, "00:14", "missed-shot", HOME, x=70),  # 2 s after the team's shot: a rebound
        play(4, "00:30", "takeaway", HOME, x=-30),  # in the home team's defensive zone
        play(5, "00:33", "goal", HOME, x=80),  # 3 s later: a rush
        play(6, "00:35", "blocked-shot", AWAY, x=-40),
        play(7, "00:37", "shot-on-goal", AWAY, x=-70),  # after the team's blocked attempt
        play(8, "00:05", "shot-on-goal", HOME, x=-75, period=2, side="right"),  # new period, ends switched
    ))
    ingredients = [
        (s.event_id, s.x, s.prev_shot_gap_s, s.prev_event_gap_s, s.prev_event_x, s.prev_event_type) for s in shots
    ]
    assert ingredients == [
        (2, 60, None, 2, 0, "faceoff"),
        (3, 70, 2, 2, 60, "shot-on-goal"),
        (5, 80, 19, 3, -30, "takeaway"),
        (7, 70, 2, 2, 40, "blocked-shot"),  # the away team attacks -x: both coordinates flip
        (8, 75, None, None, None, None),
    ]


def test_direction_falls_back_to_the_zone_code() -> None:
    shots = parse_shots(game(play(1, "00:10", "shot-on-goal", HOME, x=-60, side=None)))
    assert (shots[0].x, shots[0].y) == (60, -10)  # zone O at negative x: attacking -x


def test_backwards_clock_gives_an_unknown_gap() -> None:
    shots = parse_shots(game(
        play(1, "00:25", "shot-on-goal", HOME, x=60),
        play(2, "00:20", "shot-on-goal", HOME, x=60),
    ))
    assert shots[1].prev_shot_gap_s is None
    assert shots[1].prev_event_gap_s is None
