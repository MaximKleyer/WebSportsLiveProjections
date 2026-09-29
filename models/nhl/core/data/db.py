"""SQLite access: connections, explicit transactions, canonical timestamps and migrations."""

import hashlib
import re
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import PROJECT_ROOT

MIGRATIONS_DIR = PROJECT_ROOT / "db" / "migrations"
TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # the only timestamp spelling the schema accepts
_MIGRATION_NAME = re.compile(r"(\d{4})_[a-z0-9_]+\.sql")
_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INTEGER PRIMARY KEY,
    filename    TEXT NOT NULL,
    checksum    TEXT NOT NULL,
    applied_ts  TEXT NOT NULL
) STRICT
"""


class MigrationError(RuntimeError):
    """The migration files and the database disagree."""


@dataclass(frozen=True)
class Migration:
    version: int
    filename: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


def format_ts(moment: datetime) -> str:
    """Canonical UTC timestamp, floored to the second: '2024-10-08T23:00:00Z'."""
    if moment.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware: {moment!r}")
    return moment.astimezone(timezone.utc).strftime(TS_FORMAT)


def parse_ts(text: str) -> datetime:
    return datetime.strptime(text, TS_FORMAT).replace(tzinfo=timezone.utc)


def now_ts() -> str:
    return format_ts(datetime.now(timezone.utc))


def connect(path: str | Path) -> sqlite3.Connection:
    """Open a connection in autocommit mode with foreign keys enforced.

    Group writes that must be atomic with `transaction()`.
    """
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def frame(conn: sqlite3.Connection, sql: str, params: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Run a query and return its rows as a DataFrame with the query's column names."""
    cursor = conn.execute(sql, params or {})
    columns = [column[0] for column in cursor.description]
    return pd.DataFrame([tuple(row) for row in cursor], columns=columns)


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run the block in one transaction, rolling back if it raises."""
    conn.execute("BEGIN")
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def discover_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Every NNNN_name.sql file in `directory`, in version order."""
    migrations = []
    for path in directory.glob("*.sql"):
        match = _MIGRATION_NAME.fullmatch(path.name)
        if match is None:
            raise MigrationError(f"{path.name}: migration files must be named NNNN_snake_case.sql")
        migrations.append(Migration(int(match[1]), path.name, path.read_text(encoding="utf-8")))
    versions = [migration.version for migration in migrations]
    if len(versions) != len(set(versions)):
        raise MigrationError(f"duplicate migration versions in {directory}")
    return sorted(migrations, key=lambda migration: migration.version)


def migrate(conn: sqlite3.Connection, directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Apply pending migrations, one transaction each, and return the ones applied.

    Applied migrations are immutable: an edited or deleted file is an error, never skipped.
    """
    if conn.in_transaction:
        raise MigrationError("migrate() must run outside a transaction")
    conn.execute(_MIGRATIONS_TABLE)
    applied = {row[0]: row[1] for row in conn.execute("SELECT version, checksum FROM schema_migrations")}
    migrations = discover_migrations(directory)
    _check_applied(applied, migrations)
    pending = [migration for migration in migrations if migration.version not in applied]
    for migration in pending:
        _apply(conn, migration)
    return pending


def _check_applied(applied: dict[int, str], migrations: list[Migration]) -> None:
    on_disk = {migration.version: migration for migration in migrations}
    missing = sorted(set(applied) - set(on_disk))
    if missing:
        raise MigrationError(f"applied migrations are missing from disk: versions {missing}")
    edited = [on_disk[version].filename for version, checksum in applied.items()
              if on_disk[version].checksum != checksum]
    if edited:
        raise MigrationError(f"applied migrations changed on disk: {edited}; add a new migration instead")


def _apply(conn: sqlite3.Connection, migration: Migration) -> None:
    # executescript() bypasses Python's transaction handling, so BEGIN goes inside the script.
    try:
        conn.executescript(f"BEGIN;\n{migration.sql}")
        if not conn.in_transaction:
            raise MigrationError(f"{migration.filename} must not contain COMMIT or ROLLBACK")
        conn.execute(
            "INSERT INTO schema_migrations (version, filename, checksum, applied_ts) VALUES (?, ?, ?, ?)",
            (migration.version, migration.filename, migration.checksum, now_ts()),
        )
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
