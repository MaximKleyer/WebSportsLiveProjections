import sqlite3

import pytest

from core.data.store import (
    GameRow,
    GameVenueRow,
    TeamGameStatsRow,
    TeamRow,
    prune_unscheduled_games,
    update_rest_days,
    upsert,
)

SEASON = 20242025
TEAMS = [
    TeamRow(1, "NJD", "New Jersey Devils", "Metropolitan", "Eastern"),
    TeamRow(4, "PHI", "Philadelphia Flyers", "Metropolitan", "Eastern"),
    TeamRow(5, "PIT", "Pittsburgh Penguins", "Metropolitan", "Eastern"),
]


def game(
    game_id: int,
    day: str,
    home: int = 1,
    away: int = 4,
    score: tuple[int, int] | None = None,
    end_type: str | None = None,
) -> GameRow:
    home_score, away_score = score or (None, None)
    return GameRow(game_id, SEASON, 2, day, f"{day}T23:00:00Z", home, away, home_score, away_score, end_type)


def result(conn: sqlite3.Connection, game_id: int) -> tuple[object, ...]:
    row = conn.execute("SELECT home_score, away_score, end_type FROM games WHERE game_id = ?", (game_id,)).fetchone()
    return tuple(row)


def test_upsert_is_idempotent_and_fills_in_results(conn: sqlite3.Connection) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08")])
    upsert(conn, [game(1, "2024-10-08")])
    assert conn.execute("SELECT count(*) FROM games").fetchone()[0] == 1
    upsert(conn, [game(1, "2024-10-08", score=(3, 2), end_type="OT")])
    assert result(conn, 1) == (3, 2, "OT")


def test_upsert_never_overwrites_known_values_with_null(conn: sqlite3.Connection) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08", score=(3, 2), end_type="OT")])
    upsert(conn, [game(1, "2024-10-08")])
    assert result(conn, 1) == (3, 2, "OT")
    upsert(conn, [TeamRow(1, "NJD", "New Jersey Devils", None, None)])
    assert conn.execute("SELECT division FROM teams WHERE team_id = 1").fetchone()[0] == "Metropolitan"


def test_upsert_leaves_columns_outside_the_row_alone(conn: sqlite3.Connection) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08", score=(3, 2), end_type="OT")])
    upsert(conn, [TeamGameStatsRow(1, 1, 3, 30, 4, 1, 3, 0)])
    conn.execute("UPDATE team_game_stats SET xg = 2.5")
    upsert(conn, [TeamGameStatsRow(1, 1, 3, 31, 4, 1, 3, 0)])  # a re-ingest must not erase xG
    assert tuple(conn.execute("SELECT shots, xg FROM team_game_stats").fetchone()) == (31, 2.5)


def test_upsert_takes_one_row_type(conn: sqlite3.Connection) -> None:
    with pytest.raises(TypeError, match="single type"):
        upsert(conn, [TEAMS[0], game(1, "2024-10-08")])


def test_rest_days(conn: sqlite3.Connection) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08", 1, 4), game(2, "2024-10-09", 5, 1), game(3, "2024-10-12", 4, 5)])
    update_rest_days(conn, SEASON)
    rest = {row[0]: (row[1], row[2]) for row in conn.execute("SELECT game_id, home_rest_days, away_rest_days FROM games")}
    # First games have no rest value; NJD plays on consecutive days (0); PHI 3 and PIT 2 days off.
    assert rest == {1: (None, None), 2: (None, 0), 3: (3, 2)}


def test_venues_are_upserted_and_deleted_with_their_game(conn: sqlite3.Connection) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08", score=(3, 2), end_type="REG"), game(2, "2024-10-10")])
    upsert(conn, [GameVenueRow(1, -240, -240, 0), GameVenueRow(2, 120, -240, 1)])
    upsert(conn, [GameVenueRow(2, 60, None, None)])  # a changed offset is taken, a NULL changes nothing
    venues = {row[0]: tuple(row)[1:] for row in conn.execute("SELECT * FROM game_venues")}
    assert venues == {1: (-240, -240, 0), 2: (60, -240, 1)}
    assert prune_unscheduled_games(conn, SEASON, [2, 3], scheduled=set()) == ([2], [])  # a venue keeps no game alive
    assert [row[0] for row in conn.execute("SELECT game_id FROM game_venues")] == [1]


@pytest.mark.parametrize(
    "venue",
    [GameVenueRow(1, -240, -180, 0), GameVenueRow(1, 900, -240, 0), GameVenueRow(1, -240, -240, 2)],
)
def test_impossible_venues_are_rejected(conn: sqlite3.Connection, venue: GameVenueRow) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08")])
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        upsert(conn, [venue])


def test_prune_deletes_only_unplayed_unreferenced_games(conn: sqlite3.Connection) -> None:
    upsert(conn, TEAMS)
    upsert(conn, [game(1, "2024-10-08", score=(3, 2), end_type="REG"), game(2, "2024-10-10"), game(3, "2024-10-12")])
    conn.execute(
        "INSERT INTO predictions (game_id, model_version, created_ts, as_of, p_home_win)"
        " VALUES (3, 'test', '2026-01-01T00:00:00Z', '2024-10-01T00:00:00Z', 0.5)"
    )
    assert prune_unscheduled_games(conn, SEASON, [2, 3], scheduled=set()) == ([2], [3])
    assert sorted(row[0] for row in conn.execute("SELECT game_id FROM games")) == [1, 3]
