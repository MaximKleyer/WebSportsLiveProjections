"""Market lines: CSV import, closing lines, what was known when, and closing line value."""

import sqlite3
from pathlib import Path

import pytest

from core.betting import lines
from core.betting.lines import MarketLine, MarketPair
from core.data.snapshots import LeakageError, Snapshot
from core.data.store import GameRow, TeamRow, upsert
from core.eval import clv

GAME = 2024020001
START = "2024-10-08T23:00:00Z"
HEADER = ",".join(lines.CSV_COLUMNS)


def seed(conn: sqlite3.Connection) -> None:
    upsert(conn, [TeamRow(1, "AAA", "A", None, None), TeamRow(2, "BBB", "B", None, None)])
    upsert(conn, [
        GameRow(GAME, 20242025, 2, "2024-10-08", START, 1, 2, None, None, None),
        GameRow(GAME + 1, 20242025, 2, "2024-10-10", "2024-10-10T23:00:00Z", 2, 1, None, None, None),
    ])


def quote(side: str, price: int, at: str, *, market: str = "ml", line: float | None = None, book: str = "a",
          game: int = GAME, closing: int = 0) -> MarketLine:
    return MarketLine(game, book, market, side, line, price, at, closing)


def write_csv(tmp_path: Path, *rows: str, header: str = HEADER) -> Path:
    path = tmp_path / "lines.csv"
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


# --- CSV ----------------------------------------------------------------------------------------


def test_read_csv(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        f"{GAME},dk,ml,home,,-130,2024-10-08T17:00:00Z,0",
        f"{GAME},dk,puckline,away,1.5,-160,2024-10-08T17:00:00Z,",
        f"{GAME},dk,total,over,6.5,105,2024-10-08T22:55:00Z,1",
    )
    assert lines.read_csv(path) == [
        quote("home", -130, "2024-10-08T17:00:00Z", book="dk"),
        quote("away", -160, "2024-10-08T17:00:00Z", book="dk", market="puckline", line=1.5),
        quote("over", 105, "2024-10-08T22:55:00Z", book="dk", market="total", line=6.5, closing=1),
    ]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (f"{GAME},dk,ml,home,,-99,2024-10-08T17:00:00Z,0", "line 2: not an American price"),
        (f"{GAME},dk,total,home,6.5,-110,2024-10-08T17:00:00Z,0", "line 2: no side 'home'"),
        (f"{GAME},dk,ml,home,1.5,-110,2024-10-08T17:00:00Z,0", "line 2: ml takes no line"),
        (f"{GAME},dk,ml,home,,-110,2024-10-08 17:00,0", "line 2"),
        (f"{GAME},,ml,home,,-110,2024-10-08T17:00:00Z,0", "line 2: a line needs a book"),
        (f"{GAME},dk,ml,home,,-110,2024-10-08T17:00:00Z,2", "line 2: is_closing"),
    ],
)
def test_bad_rows_are_reported_by_line_number(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(lines.LinesError, match=message):
        lines.read_csv(write_csv(tmp_path, row))


def test_the_header_must_be_the_market_lines_columns(tmp_path: Path) -> None:
    with pytest.raises(lines.LinesError, match="header"):
        lines.read_csv(write_csv(tmp_path, header="game,book,market"))


# --- Storing, closing and reading as of a moment -------------------------------------------------


def test_storing_is_idempotent_and_keeps_a_closing_flag(conn: sqlite3.Connection) -> None:
    seed(conn)
    lines.store(conn, [quote("home", -130, "2024-10-08T17:00:00Z", closing=1)])
    lines.store(conn, [quote("home", -135, "2024-10-08T17:00:00Z")])
    rows = conn.execute("SELECT price_american, is_closing FROM market_lines").fetchall()
    assert [tuple(row) for row in rows] == [(-135, 1)]


def test_the_closing_quote_is_the_last_before_puck_drop(conn: sqlite3.Connection) -> None:
    seed(conn)
    lines.store(conn, [
        quote("home", -120, "2024-10-08T15:00:00Z"),
        quote("home", -130, "2024-10-08T22:50:00Z"),
        quote("home", -200, "2024-10-08T23:30:00Z"),  # in play: not a pre-game price
        quote("away", 110, "2024-10-08T15:00:00Z"),
        quote("home", -105, "2024-10-10T15:00:00Z", game=GAME + 1),  # its game has not started
    ])
    assert lines.mark_closing(conn, now="2024-10-09T12:00:00Z") == 2
    closing = {(row[0], row[1], row[2]) for row in conn.execute(
        "SELECT game_id, side, price_american FROM market_lines WHERE is_closing = 1")}
    assert closing == {(GAME, "home", -130), (GAME, "away", 110)}
    assert lines.mark_closing(conn, now="2024-10-09T12:00:00Z") == 0  # nothing left to mark


def test_a_closing_flag_from_an_import_is_left_alone(conn: sqlite3.Connection) -> None:
    seed(conn)
    lines.store(conn, [quote("home", -120, "2024-10-08T15:00:00Z", closing=1), quote("home", -130, "2024-10-08T22:50:00Z")])
    assert lines.mark_closing(conn, now="2024-10-09T12:00:00Z") == 0
    assert [q.price_american for q in lines.closing_quotes(conn, GAME)] == [-120]


def test_known_quotes_are_each_sides_latest_before_the_snapshot(conn: sqlite3.Connection) -> None:
    seed(conn)
    lines.store(conn, [
        quote("home", -120, "2024-10-08T15:00:00Z"),
        quote("home", -130, "2024-10-08T21:00:00Z"),
        quote("home", -150, "2024-10-08T22:30:00Z"),  # after the snapshot
        quote("away", 110, "2024-10-08T15:00:00Z"),
        quote("over", -110, "2024-10-08T15:00:00Z", market="total", line=6.5),
        quote("over", -105, "2024-10-08T20:00:00Z", market="total", line=6.0),  # the line moved
    ])
    known = lines.known_quotes(conn, Snapshot("2024-10-08T22:00:00Z", "2024-10-08"), GAME)
    assert {(q.market, q.side, q.line, q.price_american) for q in known} == {
        ("ml", "home", None, -130), ("ml", "away", None, 110), ("total", "over", 6.0, -105),
    }


def test_pairs_need_both_sides_at_the_same_book_and_line() -> None:
    at = "2024-10-08T18:00:00Z"
    found = lines.pairs([
        quote("home", -130, at), quote("away", 110, at),
        quote("home", -125, at, book="b"),  # book b quotes one side only
        quote("home", 150, at, market="puckline", line=-1.5), quote("away", -170, at, market="puckline", line=1.5),
        quote("over", -110, at, market="total", line=6.0), quote("under", -110, at, market="total", line=6.5),
    ])
    assert [(p.first.market, p.first.side, p.second.side) for p in found] == [("ml", "home", "away"), ("puckline", "home", "away")]


def test_known_quotes_are_audited(conn: sqlite3.Connection) -> None:
    seed(conn)
    lines.store(conn, [quote("home", -150, "2024-10-08T22:30:00Z")])
    late = Snapshot("2024-10-08T22:00:00Z", "2024-10-08")
    with pytest.raises(LeakageError):
        late.read_known(conn, "SELECT * FROM market_lines WHERE :as_of <> ''")


# --- Closing line value ---------------------------------------------------------------------------


def test_closing_consensus_and_clv_by_hand() -> None:
    at = "2024-10-08T22:55:00Z"
    closing_pairs = [
        MarketPair(quote("home", -110, at, closing=1), quote("away", -110, at, closing=1)),  # 50%
        MarketPair(quote("home", -150, at, book="b", closing=1), quote("away", 130, at, book="b", closing=1)),
        MarketPair(quote("over", -110, at, market="total", line=6.5, closing=1),
                   quote("under", -110, at, market="total", line=6.5, closing=1)),
    ]
    close = clv.closing("ml", "home", None, closing_pairs, "multiplicative")
    b_home = 0.6 / (0.6 + 100 / 230)
    assert close.probability == pytest.approx((0.5 + b_home) / 2)
    assert close.price == -127  # the median of decimal 1.909 and 1.667 is 1.788: -127 in American odds
    assert clv.closing_line_value(120, close.probability) == pytest.approx(close.probability * 2.2 - 1)
    assert clv.closing("total", "over", 6.0, closing_pairs, "multiplicative") is None  # no book closed 6.0


def total(book: str, line: float, over: int, under: int) -> list[MarketLine]:
    return [MarketLine(1, book, "total", "over", line, over, "2024-10-08T12:00:00Z"),
            MarketLine(1, book, "total", "under", line, under, "2024-10-08T12:00:00Z")]


def test_the_main_total_is_the_line_most_books_price() -> None:
    quotes = [*total("a", 6.5, -110, -110), *total("b", 6.5, -105, -115), *total("c", 5.5, -150, 130)]
    assert lines.main_total(quotes, "multiplicative") == 6.5


def test_between_lines_as_common_the_main_total_is_the_one_nearest_even() -> None:
    quotes = [*total("a", 5.5, -160, 135), *total("b", 6.0, -102, -118)]  # 6.0 is priced nearly even
    assert lines.main_total(quotes, "multiplicative") == 6.0


def test_no_two_sided_total_no_main_total() -> None:
    one_sided = [MarketLine(1, "a", "total", "over", 6.5, -110, "2024-10-08T12:00:00Z")]
    moneyline = [MarketLine(1, "a", "ml", "home", None, -120, "2024-10-08T12:00:00Z"),
                 MarketLine(1, "a", "ml", "away", None, 100, "2024-10-08T12:00:00Z")]
    assert lines.main_total(one_sided + moneyline, "multiplicative") is None
