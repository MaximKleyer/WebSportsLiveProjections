"""The point-in-time layer: bounds are injected, and any late row is an error, not a leak."""

import sqlite3

import pytest

from core.data.snapshots import LeakageError, Snapshot
from core.data.store import GameRow, TeamRow, upsert

SNAPSHOT = Snapshot(as_of="2024-10-10T22:00:00Z", before_date="2024-10-10")


def seed(conn: sqlite3.Connection) -> None:
    upsert(conn, [TeamRow(1, "AAA", "A", None, None), TeamRow(2, "BBB", "B", None, None)])
    upsert(conn, [
        GameRow(1, 20242025, 2, "2024-10-08", "2024-10-08T23:00:00Z", 1, 2, 3, 2, "REG"),
        GameRow(2, 20242025, 2, "2024-10-10", "2024-10-10T17:00:00Z", 2, 1, 1, 4, "REG"),  # same day, earlier
        GameRow(3, 20242025, 2, "2024-10-10", "2024-10-10T23:00:00Z", 1, 2, None, None, None),
    ])


def test_bounds_are_applied(conn: sqlite3.Connection) -> None:
    seed(conn)
    rows = SNAPSHOT.read(
        conn, "SELECT game_id, date, start_ts FROM games WHERE date < :before_date AND start_ts < :as_of"
    )
    assert rows["game_id"].tolist() == [1]  # game 2 started before as_of, but on the predicted day


def test_a_query_that_forgets_to_filter_raises(conn: sqlite3.Connection) -> None:
    seed(conn)
    with pytest.raises(LeakageError, match="2 rows"):
        SNAPSHOT.read(conn, "SELECT game_id, date, start_ts FROM games WHERE :as_of <> '' AND :before_date <> ''")


def test_a_date_filter_alone_is_caught_too() -> None:
    import pandas as pd

    late_start = pd.DataFrame({"date": ["2024-10-09"], "start_ts": ["2024-10-10T22:00:00Z"]})
    with pytest.raises(LeakageError):
        SNAPSHOT.audit(late_start)


def test_queries_must_use_both_bounds(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match=":as_of and :before_date"):
        SNAPSHOT.read(conn, "SELECT game_id, date, start_ts FROM games WHERE start_ts < :as_of")


def test_rows_must_carry_their_timestamps(conn: sqlite3.Connection) -> None:
    seed(conn)
    with pytest.raises(ValueError, match="need `date`"):
        SNAPSHOT.read(conn, "SELECT game_id FROM games WHERE date < :before_date AND start_ts < :as_of")


def test_day_snapshot_is_lead_minutes_before_first_puck_drop(conn: sqlite3.Connection) -> None:
    seed(conn)
    assert Snapshot.before_first_game(conn, "2024-10-10", lead_minutes=60) == Snapshot(
        "2024-10-10T16:00:00Z", "2024-10-10"
    )
