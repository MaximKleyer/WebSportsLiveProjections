"""Market lines: importing them, marking the closing line, and reading what was quoted before a moment.

A line is one side of one market at one book, priced at `snapshot_ts`, the time the quote
became known (the `market_lines` table). The closing line of a side is its last quote before
puck drop.
"""

import csv
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from core.betting import markets
from core.betting.odds import check_price, no_vig_probabilities
from core.data import db
from core.data.snapshots import Snapshot

CSV_COLUMNS = ("game_id", "book", "market", "side", "line", "price_american", "snapshot_ts", "is_closing")

_UPSERT_SQL = """
INSERT INTO market_lines (game_id, book, market, side, line, price_american, snapshot_ts, is_closing)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (game_id, book, market, side, ifnull(line, 0), snapshot_ts)
DO UPDATE SET price_american = excluded.price_american, is_closing = max(is_closing, excluded.is_closing)
"""
# For every side of every market at every book of a game that has started and has no closing
# quote yet: its last quote before puck drop.
_MARK_CLOSING_SQL = """
UPDATE market_lines SET is_closing = 1
WHERE rowid IN (
    SELECT (SELECT m.rowid FROM market_lines m
            WHERE m.game_id = k.game_id AND m.book = k.book AND m.market = k.market AND m.side = k.side
              AND m.snapshot_ts < g.start_ts
            ORDER BY m.snapshot_ts DESC LIMIT 1)
    FROM (SELECT DISTINCT game_id, book, market, side FROM market_lines) k
    JOIN games g ON g.game_id = k.game_id
    WHERE g.start_ts <= :now
      AND NOT EXISTS (SELECT 1 FROM market_lines c
                      WHERE c.game_id = k.game_id AND c.book = k.book AND c.market = k.market
                        AND c.side = k.side AND c.is_closing = 1)
)
"""
# The latest quote of every side of every market at every book, before the snapshot.
_KNOWN_SQL = """
SELECT m.* FROM market_lines m
JOIN (SELECT book, market, side, max(snapshot_ts) AS latest FROM market_lines
      WHERE game_id = :game_id AND snapshot_ts < :as_of GROUP BY book, market, side) l
  ON l.book = m.book AND l.market = m.market AND l.side = m.side AND l.latest = m.snapshot_ts
WHERE m.game_id = :game_id
ORDER BY m.book, m.market, m.side
"""
_CLOSING_SQL = "SELECT * FROM market_lines WHERE game_id = ? AND is_closing = 1 ORDER BY book, market, side"


class LinesError(ValueError):
    """A market line is malformed."""


@dataclass(frozen=True)
class MarketLine:
    game_id: int
    book: str
    market: str
    side: str
    line: float | None
    price_american: int
    snapshot_ts: str
    is_closing: int = 0

    @property
    def key(self) -> tuple[str, str, float | None]:
        """What this quote shares with the other side of its market: (book, market, pair key)."""
        return self.book, self.market, markets.pair_key(self.market, self.side, self.line)


@dataclass(frozen=True)
class MarketPair:
    """Both sides of one market at one book, in the order of markets.SIDES."""

    first: MarketLine
    second: MarketLine

    @property
    def prices(self) -> tuple[int, int]:
        return self.first.price_american, self.second.price_american


def read_csv(path: Path) -> list[MarketLine]:
    """Market lines from a CSV with CSV_COLUMNS as its header. An empty `line` is no line."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise LinesError(f"{path.name}: the header must be {','.join(CSV_COLUMNS)}")
        return [_parse(row, number) for number, row in enumerate(reader, start=2)]


def _parse(row: dict[str, str], number: int) -> MarketLine:
    try:
        line = MarketLine(
            game_id=int(row["game_id"]),
            book=row["book"].strip(),
            market=row["market"].strip(),
            side=row["side"].strip(),
            line=float(row["line"]) if row["line"].strip() else None,
            price_american=int(row["price_american"]),
            snapshot_ts=db.format_ts(db.parse_ts(row["snapshot_ts"].strip())),
            is_closing=int(row["is_closing"] or 0),
        )
        validate(line)
    except (ValueError, TypeError) as error:
        raise LinesError(f"line {number}: {error}") from error
    return line


def validate(line: MarketLine) -> None:
    if not line.book:
        raise ValueError("a line needs a book")
    markets.check(line.market, line.side, line.line)
    check_price(line.price_american)
    if line.is_closing not in (0, 1):
        raise ValueError(f"is_closing must be 0 or 1, got {line.is_closing}")


def store(conn: sqlite3.Connection, lines: Sequence[MarketLine]) -> None:
    """Insert quotes; a quote already stored for the same moment is updated, and a closing flag stays set."""
    for line in lines:
        validate(line)
    conn.executemany(_UPSERT_SQL, [astuple(line) for line in lines])


def mark_closing(conn: sqlite3.Connection, now: str) -> int:
    """Mark the closing quote of every side of every market for games that started by `now`.

    Sides already marked (by an import, say) are left alone. Returns how many were marked.
    """
    return conn.execute(_MARK_CLOSING_SQL, {"now": now}).rowcount


def known_quotes(conn: sqlite3.Connection, snapshot: Snapshot, game_id: int) -> list[MarketLine]:
    """Each side's latest quote at each book, known before the snapshot."""
    rows = snapshot.read_known(conn, _KNOWN_SQL, game_id=game_id)
    return [_from_row(row) for row in rows.itertuples(index=False)]


def closing_quotes(conn: sqlite3.Connection, game_id: int) -> list[MarketLine]:
    return [_from_row(tuple(row)) for row in conn.execute(_CLOSING_SQL, (game_id,))]


def _from_row(row: Iterable[object]) -> MarketLine:
    values = dict(zip((field.name for field in fields(MarketLine)), row))
    line = values["line"]
    return MarketLine(
        game_id=int(values["game_id"]),
        book=str(values["book"]),
        market=str(values["market"]),
        side=str(values["side"]),
        line=None if line is None or line != line else float(line),  # NULL arrives as None or NaN
        price_american=int(values["price_american"]),
        snapshot_ts=str(values["snapshot_ts"]),
        is_closing=int(values["is_closing"]),
    )


def main_total(quotes: Sequence[MarketLine], vig_removal: str) -> float | None:
    """The market's total: the line the most books price both sides of, and between lines as
    common the one priced nearest to even (no-vig over probability nearest 50%). None without a
    two-sided total."""
    by_line: dict[float, list[MarketPair]] = {}
    for pair in pairs(quotes):
        if pair.first.market == markets.TOTAL and pair.first.line is not None:
            by_line.setdefault(pair.first.line, []).append(pair)
    if not by_line:
        return None

    def distance_from_even(line: float) -> float:
        over = [no_vig_probabilities(pair.prices, vig_removal)[0] for pair in by_line[line]]
        return abs(sum(over) / len(over) - 0.5)

    return min(by_line, key=lambda line: (-len(by_line[line]), distance_from_even(line), line))


def pairs(quotes: Sequence[MarketLine]) -> list[MarketPair]:
    """Two-sided markets: a book's quotes on both sides of one market at the same line."""
    by_key: dict[tuple[str, str, float | None], dict[str, MarketLine]] = {}
    for quote in quotes:
        sides = by_key.setdefault(quote.key, {})
        if quote.side in sides:
            raise LinesError(f"two quotes for {quote.side} in {quote.key} of game {quote.game_id}")
        sides[quote.side] = quote
    found = []
    for (_, market, _), sides in by_key.items():
        first, second = markets.SIDES[market]
        if first in sides and second in sides:
            found.append(MarketPair(sides[first], sides[second]))
    return found
