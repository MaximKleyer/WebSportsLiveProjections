import sqlite3
from collections.abc import Iterator

import pytest

from core.data import db


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    """A fresh in-memory database with every migration applied."""
    connection = db.connect(":memory:")
    db.migrate(connection)
    yield connection
    connection.close()
