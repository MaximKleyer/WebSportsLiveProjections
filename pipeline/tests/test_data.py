"""Data snapshots: a consistent copy of a live database, and the version git points at."""

import sqlite3

from sports_pipeline import data


def test_a_snapshot_copies_a_database_that_is_open_for_writing(tmp_path):
    source, target = tmp_path / "live.sqlite", tmp_path / "snap" / "live.sqlite"
    live = sqlite3.connect(source)
    live.execute("CREATE TABLE games (id INTEGER)")
    live.executemany("INSERT INTO games VALUES (?)", [(i,) for i in range(100)])
    live.commit()
    live.execute("INSERT INTO games VALUES (100)")  # a write in progress, not yet committed
    data._copy_database(source, target)
    live.rollback()
    live.close()
    with sqlite3.connect(target) as copy:
        assert copy.execute("SELECT COUNT(*) FROM games").fetchone() == (100,)


def test_the_data_version_is_the_hash_in_the_pointer_file(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    assert data.data_version("nhl") is None  # before the first snapshot
    (tmp_path / "nhl.dvc").write_text("outs:\n- md5: abc123.dir\n  size: 10\n  nfiles: 2\n  hash: md5\n  path: nhl\n",
                                      encoding="utf-8")
    assert data.data_version("nhl") == "abc123.dir"
