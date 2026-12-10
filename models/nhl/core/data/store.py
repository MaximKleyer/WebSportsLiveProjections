"""Typed rows for the core tables, idempotent upserts, and derived schedule columns."""

import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from datetime import date


@dataclass(frozen=True)
class TeamRow:
    team_id: int
    abbrev: str
    name: str
    division: str | None
    conference: str | None


@dataclass(frozen=True)
class GameRow:
    game_id: int
    season: int
    game_type: int
    date: str
    start_ts: str
    home_id: int
    away_id: int
    home_score: int | None
    away_score: int | None
    end_type: str | None


@dataclass(frozen=True)
class GameVenueRow:
    """Where a game is played. Offsets are minutes east of UTC at puck drop."""

    game_id: int
    utc_offset_min: int | None
    eastern_utc_offset_min: int | None
    neutral_site: int | None


@dataclass(frozen=True)
class TeamGameStatsRow:
    """Boxscore and special-teams columns. The xG columns are written by the xG model."""

    game_id: int
    team_id: int
    goals: int  # excluding the shootout
    shots: int
    pp_opps: int | None
    pp_goals: int | None
    pk_opps: int | None
    pk_ga: int | None


@dataclass(frozen=True)
class GoalieGameRow:
    game_id: int
    team_id: int
    goalie_id: int
    started: int
    toi: int  # seconds
    shots_against: int
    goals_against: int


@dataclass(frozen=True)
class GoalieStartRow:
    game_id: int
    team_id: int
    goalie_id: int
    status: str
    snapshot_ts: str


@dataclass(frozen=True)
class ShotRow:
    """An unblocked attempt. The xg column is written by the xG model."""

    game_id: int
    event_id: int
    team_id: int
    shooter_id: int | None
    goalie_id: int | None
    period: int
    period_time_s: int
    event_type: str
    x: float | None
    y: float | None
    shot_type: str | None
    shooter_skaters: int | None
    defender_skaters: int | None
    empty_net: int
    prev_shot_gap_s: int | None
    prev_event_gap_s: int | None
    prev_event_x: float | None
    prev_event_type: str | None


@dataclass(frozen=True)
class GoalieRosterRow:
    """A goalie on a team's roster, as listed at `snapshot_ts`."""

    team_id: int
    goalie_id: int
    snapshot_ts: str


Row = TeamRow | GameRow | GameVenueRow | TeamGameStatsRow | GoalieGameRow | GoalieStartRow | GoalieRosterRow | ShotRow

# Row type -> (table, conflict key).
_TABLES: dict[type, tuple[str, tuple[str, ...]]] = {
    TeamRow: ("teams", ("team_id",)),
    GameRow: ("games", ("game_id",)),
    GameVenueRow: ("game_venues", ("game_id",)),
    TeamGameStatsRow: ("team_game_stats", ("game_id", "team_id")),
    GoalieGameRow: ("goalie_games", ("game_id", "goalie_id")),
    GoalieStartRow: ("goalie_starts", ("game_id", "team_id", "status", "snapshot_ts")),
    GoalieRosterRow: ("goalie_rosters", ("team_id", "snapshot_ts", "goalie_id")),
    ShotRow: ("shots", ("game_id", "event_id")),
}

# Tables that reference games; a game referenced by any of them is never deleted. (game_venues is
# not among them: a venue row describes the scheduled game and is deleted with it.)
_GAME_REFERENCES = ("team_game_stats", "goalie_games", "goalie_starts", "shots", "market_lines", "predictions")


def upsert(conn: sqlite3.Connection, rows: Sequence[Row]) -> None:
    """Insert rows or update existing ones by key.

    Only the row type's own columns are written, and a NULL never overwrites a known value.
    """
    if not rows:
        return
    row_type = type(rows[0])
    if any(type(row) is not row_type for row in rows):
        raise TypeError("upsert takes rows of a single type")
    table, key = _TABLES[row_type]
    columns = [field.name for field in fields(row_type)]
    updates = ", ".join(
        f"{column} = coalesce(excluded.{column}, {table}.{column})" for column in columns if column not in key
    )
    conflict = f"DO UPDATE SET {updates}" if updates else "DO NOTHING"  # a row that is all key has nothing to update
    conn.executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
        f" ON CONFLICT ({', '.join(key)}) {conflict}",
        [astuple(row) for row in rows],
    )


def sync_shots(conn: sqlite3.Connection, shots_by_game: Mapping[int, Sequence[ShotRow]]) -> None:
    """Make each game's stored shots match `shots_by_game`, keeping xG on unchanged events."""
    for game_id, shots in shots_by_game.items():
        keep = [shot.event_id for shot in shots]
        conn.execute(
            f"DELETE FROM shots WHERE game_id = ? AND event_id NOT IN ({', '.join('?' * len(keep))})",
            (game_id, *keep),
        )
        upsert(conn, shots)


def update_rest_days(conn: sqlite3.Connection, season: int) -> None:
    """Days off before each game for both teams (0 = back-to-back); NULL for a team's first game."""
    games = conn.execute(
        "SELECT game_id, date, home_id, away_id FROM games WHERE season = ? ORDER BY date, start_ts, game_id",
        (season,),
    ).fetchall()
    last_played: dict[int, date] = {}
    updates = []
    for game_id, day_text, home_id, away_id in games:
        day = date.fromisoformat(day_text)
        rest = [(day - last_played[team]).days - 1 if team in last_played else None for team in (home_id, away_id)]
        updates.append((rest[0], rest[1], game_id))
        last_played[home_id] = last_played[away_id] = day
    conn.executemany("UPDATE games SET home_rest_days = ?, away_rest_days = ? WHERE game_id = ?", updates)


def prune_unscheduled_games(
    conn: sqlite3.Connection, season: int, game_types: Collection[int], scheduled: Collection[int]
) -> tuple[list[int], list[int]]:
    """Delete unplayed games of `season` that the schedule no longer lists (e.g. postponed).

    Returns (deleted, kept): games that other tables reference are kept.
    """
    placeholders = ", ".join("?" * len(game_types))
    stale = [
        game_id
        for (game_id,) in conn.execute(
            f"SELECT game_id FROM games WHERE season = ? AND home_score IS NULL AND game_type IN ({placeholders})",
            (season, *game_types),
        )
        if game_id not in scheduled
    ]
    deleted, kept = [], []
    for game_id in stale:
        referenced = any(
            conn.execute(f"SELECT 1 FROM {table} WHERE game_id = ? LIMIT 1", (game_id,)).fetchone()
            for table in _GAME_REFERENCES
        )
        if referenced:
            kept.append(game_id)
        else:
            conn.execute("DELETE FROM games WHERE game_id = ?", (game_id,))
            deleted.append(game_id)
    return deleted, kept
