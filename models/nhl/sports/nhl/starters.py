"""Announced starting goalies, from a CSV: `nhl starters import FILE` and `nhl daily --starters FILE`.

The NHL publishes no starter before puck drop: its game centre lists each team's goalies, not
who starts. Projected and confirmed starters therefore come from outside, one announcement a row:

    game_id,side,goalie_id,status,snapshot_ts
    2026020007,home,8475809,confirmed,2026-10-01T18:05:00Z

`side` is home or away, `goalie_id` the goalie's NHL player id (the number in his NHL.com player
page's address), `status` projected or confirmed, and `snapshot_ts` when the news became known,
in UTC. Predictions made after that moment use it: the latest confirmed starter, else the latest
projected one (sports.nhl.goalies.pregame_starter). With neither, the team's likeliest goalies
stand in.
"""

import csv
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.data import db
from core.data.store import GoalieStartRow, upsert

CSV_COLUMNS = ("game_id", "side", "goalie_id", "status", "snapshot_ts")
ANNOUNCED = ("projected", "confirmed")
SIDES = ("home", "away")


class StartersError(ValueError):
    """An announcement is malformed or names a game that is not in the database."""


@dataclass(frozen=True)
class Announcement:
    game_id: int
    side: str
    goalie_id: int
    status: str
    snapshot_ts: str


def read_csv(path: Path) -> list[Announcement]:
    """Announcements from a CSV with CSV_COLUMNS as its header."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise StartersError(f"{path.name}: the header must be {','.join(CSV_COLUMNS)}")
        return [_parse(row, number) for number, row in enumerate(reader, start=2)]


def _parse(row: dict[str, str], number: int) -> Announcement:
    try:
        announcement = Announcement(
            game_id=int(row["game_id"]),
            side=row["side"].strip(),
            goalie_id=int(row["goalie_id"]),
            status=row["status"].strip(),
            snapshot_ts=db.format_ts(db.parse_ts(row["snapshot_ts"].strip())),
        )
    except (TypeError, ValueError) as error:
        raise StartersError(f"line {number}: {error}") from None
    if announcement.side not in SIDES:
        raise StartersError(f"line {number}: side must be one of {SIDES}, got {announcement.side!r}")
    if announcement.status not in ANNOUNCED:
        raise StartersError(f"line {number}: status must be one of {ANNOUNCED}, got {announcement.status!r}")
    return announcement


def store(conn: sqlite3.Connection, announcements: Sequence[Announcement]) -> int:
    """Write the announcements to `goalie_starts`; every game must be known. Returns how many rows."""
    rows = []
    for announcement in announcements:
        game = conn.execute("SELECT home_id, away_id FROM games WHERE game_id = ?", (announcement.game_id,)).fetchone()
        if game is None:
            raise StartersError(f"unknown game {announcement.game_id}")
        team = game["home_id"] if announcement.side == "home" else game["away_id"]
        rows.append(GoalieStartRow(announcement.game_id, team, announcement.goalie_id, announcement.status,
                                   announcement.snapshot_ts))
    upsert(conn, rows)
    return len(rows)
