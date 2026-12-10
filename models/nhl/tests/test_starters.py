"""Announced starters from a CSV (sports/nhl/starters.py), and how predictions use them."""

import sqlite3
from pathlib import Path

import pytest

from core.data import db
from sports.nhl import starters
from sports.nhl.adapter import NhlAdapter
from test_nhl_adapter import CONFIG, SEASONS, late_game, seed_league

HEADER = ",".join(starters.CSV_COLUMNS)


def csv_file(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "starters.csv"
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def test_announcements_become_goalie_starts_rows(conn: sqlite3.Connection, tmp_path: Path) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 30)
    path = csv_file(tmp_path, f"{game['game_id']},home,77,confirmed,{game['date']}T18:00:00Z",
                    f"{game['game_id']},away,88,projected,{game['date']}T15:00:00Z")
    assert starters.store(conn, starters.read_csv(path)) == 2
    rows = conn.execute("SELECT team_id, goalie_id, status FROM goalie_starts WHERE game_id = ? AND status <> 'actual'"
                        " ORDER BY status", (game["game_id"],)).fetchall()
    assert [tuple(row) for row in rows] == [(game["home_id"], 77, "confirmed"), (game["away_id"], 88, "projected")]


def test_a_prediction_uses_what_was_announced_before_it(conn: sqlite3.Connection, tmp_path: Path) -> None:
    seed_league(conn)
    game = late_game(conn, SEASONS[1], 30)
    path = csv_file(tmp_path, f"{game['game_id']},home,77,confirmed,{game['date']}T18:00:00Z")
    starters.store(conn, starters.read_csv(path))
    adapter = NhlAdapter(conn, CONFIG)
    before = adapter.build_features(game["game_id"], db.parse_ts(f"{game['date']}T17:59:59Z"))
    after = adapter.build_features(game["game_id"], db.parse_ts(f"{game['date']}T18:00:01Z"))
    assert before["home_starter_source"] == "actual"  # the backtest's fallback: nothing announced yet
    assert (after["home_starter"], after["home_starter_source"]) == (77, "confirmed")


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("1,middle,77,confirmed,2024-10-08T18:00:00Z", "side"),
        ("1,home,77,rumoured,2024-10-08T18:00:00Z", "status"),
        ("1,home,seventy,confirmed,2024-10-08T18:00:00Z", "line 2"),
        ("1,home,77,confirmed,2024-10-08 18:00", "line 2"),
    ],
)
def test_malformed_rows_are_refused_with_their_line(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(starters.StartersError, match=message):
        starters.read_csv(csv_file(tmp_path, row))


def test_a_wrong_header_or_an_unknown_game_is_refused(conn: sqlite3.Connection, tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("game,side\n1,home\n", encoding="utf-8")
    with pytest.raises(starters.StartersError, match="header"):
        starters.read_csv(bad)
    with pytest.raises(starters.StartersError, match="unknown game 99"):
        starters.store(conn, starters.read_csv(csv_file(tmp_path, "99,home,77,confirmed,2024-10-08T18:00:00Z")))
