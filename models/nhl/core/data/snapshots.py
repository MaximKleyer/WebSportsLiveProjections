"""Point-in-time queries. Every query that feeds a prediction goes through a Snapshot (rule 1).

A snapshot is what was knowable at `as_of`: rows from games that started before `as_of` and
were played on a date before `before_date`, so nothing from the predicted game's own day is used
(rule 2). `Snapshot.read` injects both bounds into the query and audits every returned row's
timestamps, so a query that forgets to filter fails loudly instead of leaking.

Announcements about the predicted game itself (a starter, a line) are not results of a game:
they count from the moment they became known, even on the game's own day. `Snapshot.read_known`
reads those, bounded and audited on `snapshot_ts` alone.
"""

import sqlite3
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pandas as pd

from core.data import db

AUDITED_TIMESTAMPS = ("start_ts", "snapshot_ts")  # row-level "known at" times; any present must precede as_of


class LeakageError(RuntimeError):
    """A point-in-time query returned a row from at or after its cutoff."""


@dataclass(frozen=True)
class Snapshot:
    as_of: str  # canonical UTC timestamp
    before_date: str  # YYYY-MM-DD

    @classmethod
    def before_first_game(cls, conn: sqlite3.Connection, date: str, lead_minutes: int) -> "Snapshot":
        """The snapshot for predicting `date`'s games: `lead_minutes` before its first puck drop."""
        first = conn.execute("SELECT min(start_ts) FROM games WHERE date = ?", (date,)).fetchone()[0]
        if first is None:
            raise ValueError(f"no games on {date}")
        return cls(db.format_ts(db.parse_ts(first) - timedelta(minutes=lead_minutes)), date)

    def read(self, conn: sqlite3.Connection, sql: str, **params: Any) -> pd.DataFrame:
        """Run a point-in-time query and audit its rows.

        The SQL must use the :as_of and :before_date parameters and return `date` and at least one
        audited timestamp column for every row.
        """
        if ":as_of" not in sql or ":before_date" not in sql:
            raise ValueError("a snapshot query must filter on :as_of and :before_date")
        rows = db.frame(conn, sql, {**params, "as_of": self.as_of, "before_date": self.before_date})
        self.audit(rows)
        return rows

    def read_known(self, conn: sqlite3.Connection, sql: str, **params: Any) -> pd.DataFrame:
        """Run a query over facts stamped with when they became known, and audit the stamps.

        For announcements about the predicted game itself, such as a projected starter or a
        quoted line, which may arrive on its own day. The SQL must filter on :as_of and return
        `snapshot_ts` for every row; nothing known at or after `as_of` may come back.
        """
        if ":as_of" not in sql:
            raise ValueError("a query over known facts must filter on :as_of")
        rows = db.frame(conn, sql, {**params, "as_of": self.as_of})
        if "snapshot_ts" not in rows:
            raise ValueError("rows of known facts need `snapshot_ts`")
        late = rows["snapshot_ts"] >= self.as_of
        if late.any():
            raise LeakageError(f"{int(late.sum())} facts became known at or after {self.as_of}")
        return rows

    def audit(self, rows: pd.DataFrame) -> None:
        stamps = [column for column in AUDITED_TIMESTAMPS if column in rows]
        if "date" not in rows or not stamps:
            raise ValueError(f"snapshot rows need `date` and one of {AUDITED_TIMESTAMPS}")
        late = rows["date"] >= self.before_date
        for column in stamps:
            late |= rows[column] >= self.as_of
        if late.any():
            raise LeakageError(f"{int(late.sum())} rows at or after the snapshot ({self.as_of}, {self.before_date})")
