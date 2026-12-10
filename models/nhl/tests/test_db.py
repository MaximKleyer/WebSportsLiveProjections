"""SQLite helpers and the migration runner."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from core.data import db


def write(directory: Path, name: str, sql: str) -> None:
    (directory / name).write_text(sql, encoding="utf-8")


def table_names(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def applied_versions(conn: sqlite3.Connection) -> list[int]:
    return [row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]


def test_format_ts_converts_to_utc_and_floors_to_the_second() -> None:
    eastern = timezone(timedelta(hours=-4))
    moment = datetime(2024, 10, 8, 19, 0, 0, 999_999, tzinfo=eastern)
    assert db.format_ts(moment) == "2024-10-08T23:00:00Z"


def test_format_ts_rejects_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        db.format_ts(datetime(2024, 10, 8, 19, 0))


def test_parse_ts_round_trips() -> None:
    assert db.format_ts(db.parse_ts("2024-10-08T23:00:00Z")) == "2024-10-08T23:00:00Z"


def test_transaction_commits_or_rolls_back() -> None:
    with closing(db.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        with pytest.raises(RuntimeError), db.transaction(conn):
            conn.execute("INSERT INTO t VALUES (1)")
            raise RuntimeError("boom")
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0
        with db.transaction(conn):
            conn.execute("INSERT INTO t VALUES (1)")
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_project_migrations_apply_once(conn: sqlite3.Connection) -> None:
    assert applied_versions(conn) == [m.version for m in db.discover_migrations()]
    assert db.migrate(conn) == []


def test_migrations_apply_in_version_order(tmp_path: Path) -> None:
    write(tmp_path, "0002_add_y.sql", "ALTER TABLE a ADD COLUMN y INTEGER;")
    write(tmp_path, "0001_create_a.sql", "CREATE TABLE a (x INTEGER);")
    with closing(db.connect(":memory:")) as conn:
        assert [m.version for m in db.migrate(conn, tmp_path)] == [1, 2]


def test_failed_migration_rolls_back_completely(tmp_path: Path) -> None:
    write(tmp_path, "0001_create_a.sql", "CREATE TABLE a (x INTEGER);")
    write(tmp_path, "0002_broken.sql", "CREATE TABLE b (x INTEGER);\nINSERT INTO missing VALUES (1);")
    with closing(db.connect(":memory:")) as conn:
        with pytest.raises(sqlite3.OperationalError, match="missing"):
            db.migrate(conn, tmp_path)
        assert "a" in table_names(conn)
        assert "b" not in table_names(conn)
        assert applied_versions(conn) == [1]


def test_edited_migration_is_rejected(tmp_path: Path) -> None:
    write(tmp_path, "0001_create_a.sql", "CREATE TABLE a (x INTEGER);")
    with closing(db.connect(":memory:")) as conn:
        db.migrate(conn, tmp_path)
        write(tmp_path, "0001_create_a.sql", "CREATE TABLE a (x INTEGER, y INTEGER);")
        with pytest.raises(db.MigrationError, match="changed on disk"):
            db.migrate(conn, tmp_path)


def test_deleted_migration_is_rejected(tmp_path: Path) -> None:
    write(tmp_path, "0001_create_a.sql", "CREATE TABLE a (x INTEGER);")
    write(tmp_path, "0002_create_b.sql", "CREATE TABLE b (x INTEGER);")
    with closing(db.connect(":memory:")) as conn:
        db.migrate(conn, tmp_path)
        (tmp_path / "0002_create_b.sql").unlink()
        with pytest.raises(db.MigrationError, match="missing from disk"):
            db.migrate(conn, tmp_path)


@pytest.mark.parametrize("name", ["1_short.sql", "0001-dash.sql", "0001_CamelCase.sql"])
def test_misnamed_migration_is_rejected(tmp_path: Path, name: str) -> None:
    write(tmp_path, name, "SELECT 1;")
    with pytest.raises(db.MigrationError, match="NNNN_snake_case"):
        db.discover_migrations(tmp_path)


def test_duplicate_versions_are_rejected(tmp_path: Path) -> None:
    write(tmp_path, "0001_a.sql", "SELECT 1;")
    write(tmp_path, "0001_b.sql", "SELECT 1;")
    with pytest.raises(db.MigrationError, match="duplicate"):
        db.discover_migrations(tmp_path)
