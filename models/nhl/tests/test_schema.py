"""The migrated schema matches CLAUDE.md and enforces its integrity guards."""

import sqlite3

import pytest

# CLAUDE.md "Database schema", column for column.
SPEC_COLUMNS = {
    "teams": ["team_id", "abbrev", "name", "division", "conference"],
    "games": [
        "game_id", "season", "game_type", "date", "start_ts", "home_id", "away_id",
        "home_score", "away_score", "end_type", "home_rest_days", "away_rest_days",
    ],
    "team_game_stats": [
        "game_id", "team_id", "goals", "shots", "xg", "xg_5v5", "xga_5v5",
        "pp_opps", "pp_goals", "pk_opps", "pk_ga",
    ],
    "goalie_games": [
        "game_id", "team_id", "goalie_id", "started", "toi",
        "shots_against", "goals_against", "xg_against",
    ],
    "goalie_starts": ["game_id", "team_id", "goalie_id", "status", "snapshot_ts"],
    "ratings_history": ["team_id", "as_of", "off", "def", "home_adv", "model_version"],
    "market_lines": [
        "game_id", "book", "market", "side", "line", "price_american", "snapshot_ts", "is_closing",
    ],
    "predictions": [
        "pred_id", "game_id", "model_version", "created_ts", "as_of", "home_xg", "away_xg",
        "p_home_win", "p_home_pl", "p_over", "total_line", "dist_blob",
    ],
    "bets": [
        "bet_id", "pred_id", "market", "side", "line", "price", "stake",
        "closing_price", "result", "clv",
    ],
}
# Tables beyond the spec, each added deliberately: migration bookkeeping, the xG model's inputs,
# and where each game is played (for travel).
EXTENSION_TABLES = {"schema_migrations", "shots", "xg_models", "game_venues", "goalie_rosters"}

GAME_ID = 2024020001
START_TS = "2024-10-08T23:00:00Z"


def seed_game(conn: sqlite3.Connection, start_ts: str = START_TS) -> None:
    conn.executemany(
        "INSERT INTO teams (team_id, abbrev, name, division, conference) VALUES (?, ?, ?, ?, ?)",
        [
            (1, "NJD", "New Jersey Devils", "Metropolitan", "Eastern"),
            (4, "PHI", "Philadelphia Flyers", "Metropolitan", "Eastern"),
        ],
    )
    conn.execute(
        "INSERT INTO games (game_id, season, game_type, date, start_ts, home_id, away_id)"
        " VALUES (?, 20242025, 2, '2024-10-08', ?, 1, 4)",
        (GAME_ID, start_ts),
    )


def insert_prediction(conn: sqlite3.Connection, as_of: str) -> int:
    cursor = conn.execute(
        "INSERT INTO predictions (game_id, model_version, created_ts, as_of, p_home_win)"
        " VALUES (?, 'test', '2026-01-01T00:00:00Z', ?, 0.55)",
        (GAME_ID, as_of),
    )
    return cursor.lastrowid


def insert_line(
    conn: sqlite3.Connection,
    market: str = "ml",
    side: str = "home",
    line: float | None = None,
    price: int = -120,
    snapshot_ts: str = "2024-10-08T18:00:00Z",
    is_closing: int = 0,
) -> None:
    conn.execute(
        "INSERT INTO market_lines (game_id, book, market, side, line, price_american, snapshot_ts,"
        " is_closing) VALUES (?, 'book', ?, ?, ?, ?, ?, ?)",
        (GAME_ID, market, side, line, price, snapshot_ts, is_closing),
    )


def test_schema_matches_spec(conn: sqlite3.Connection) -> None:
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert tables == set(SPEC_COLUMNS) | EXTENSION_TABLES
    for table, columns in SPEC_COLUMNS.items():
        assert [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")] == columns


def test_foreign_keys_are_enforced(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        conn.execute(
            "INSERT INTO games (game_id, season, game_type, date, start_ts, home_id, away_id)"
            " VALUES (1, 20242025, 2, '2024-10-08', '2024-10-08T23:00:00Z', 98, 99)"
        )


@pytest.mark.parametrize(
    "start_ts",
    [
        "2024-10-08 23:00:00",  # space separator
        "2024-10-08T23:00:00",  # no zone
        "2024-10-08T23:00:00+00:00",  # offset instead of Z
        "2024-10-08T23:00:00.000Z",  # fractional seconds
        "2024-02-30T23:00:00Z",  # impossible date
        "not a timestamp",
    ],
)
def test_non_canonical_timestamps_are_rejected(conn: sqlite3.Connection, start_ts: str) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        seed_game(conn, start_ts)


@pytest.mark.parametrize(
    ("home", "away", "end_type"),
    [
        (3, None, "REG"),  # half a result
        (None, None, "REG"),  # end type without scores
        (2, 2, "REG"),  # ties do not exist
        (4, 2, "OT"),  # OT is decided by one goal
        (3, 1, "SO"),  # and so is a shootout
        (3, 1, "XX"),
    ],
)
def test_impossible_results_are_rejected(
    conn: sqlite3.Connection, home: int | None, away: int | None, end_type: str
) -> None:
    seed_game(conn)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute(
            "UPDATE games SET home_score = ?, away_score = ?, end_type = ? WHERE game_id = ?",
            (home, away, end_type, GAME_ID),
        )


@pytest.mark.parametrize(("home", "away", "end_type"), [(4, 1, "REG"), (3, 2, "OT"), (2, 3, "SO")])
def test_real_results_are_accepted(conn: sqlite3.Connection, home: int, away: int, end_type: str) -> None:
    seed_game(conn)
    conn.execute(
        "UPDATE games SET home_score = ?, away_score = ?, end_type = ? WHERE game_id = ?",
        (home, away, end_type, GAME_ID),
    )


def test_prediction_before_start_is_accepted(conn: sqlite3.Connection) -> None:
    seed_game(conn)
    insert_prediction(conn, "2024-10-08T22:59:59Z")


@pytest.mark.parametrize("as_of", [START_TS, "2024-10-09T02:00:00Z"])
def test_prediction_at_or_after_start_is_rejected(conn: sqlite3.Connection, as_of: str) -> None:
    seed_game(conn)
    with pytest.raises(sqlite3.IntegrityError, match="leakage"):
        insert_prediction(conn, as_of)


def test_predictions_are_append_only(conn: sqlite3.Connection) -> None:
    seed_game(conn)
    insert_prediction(conn, "2024-10-08T12:00:00Z")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE predictions SET p_home_win = 0.6")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM predictions")


def test_bet_terms_are_fixed_but_settlement_can_be_recorded(conn: sqlite3.Connection) -> None:
    seed_game(conn)
    pred_id = insert_prediction(conn, "2024-10-08T12:00:00Z")
    conn.execute(
        "INSERT INTO bets (pred_id, market, side, line, price, stake) VALUES (?, 'ml', 'home', NULL, 120, 1.5)",
        (pred_id,),
    )
    conn.execute("UPDATE bets SET closing_price = 105, result = 'win', clv = 0.03")
    with pytest.raises(sqlite3.IntegrityError, match="only closing_price"):
        conn.execute("UPDATE bets SET price = 150")


def test_valid_market_lines_are_accepted(conn: sqlite3.Connection) -> None:
    seed_game(conn)
    insert_line(conn, "ml", "away", None, 110)
    insert_line(conn, "puckline", "home", -1.5, 180)
    insert_line(conn, "total", "over", 6.0, -105)


@pytest.mark.parametrize(
    ("market", "side", "line", "price"),
    [
        ("ml", "home", -1.5, -120),  # moneyline has no line
        ("puckline", "home", None, 180),  # puck line needs one
        ("total", "home", 5.5, -110),  # totals are over/under
        ("puckline", "over", -1.5, 180),  # puck lines are home/away
        ("ml", "home", None, -99),  # not an American price
    ],
)
def test_malformed_market_lines_are_rejected(
    conn: sqlite3.Connection, market: str, side: str, line: float | None, price: int
) -> None:
    seed_game(conn)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        insert_line(conn, market, side, line, price)


def test_one_closing_quote_per_book_market_and_side(conn: sqlite3.Connection) -> None:
    seed_game(conn)
    insert_line(conn, snapshot_ts="2024-10-08T22:59:00Z", is_closing=1)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        insert_line(conn, price=-125, snapshot_ts="2024-10-08T22:59:30Z", is_closing=1)
