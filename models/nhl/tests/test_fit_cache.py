"""Season-level fits kept between runs (core.data.fit_cache): read back while current, fit again when not."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from core.config import load_config
from core.data import db
from core.data.fit_cache import FOLDER, FitCache
from core.data.store import GameRow, TeamRow, upsert
from pipelines.cli import DEFAULT_CONFIG
from sports.nhl.adapter import NhlAdapter
from test_season_run import SEASON, seed_nhl_league

EARLIER, LATER = 20232024, 20242025


def file_db(tmp_path: Path) -> sqlite3.Connection:
    conn = db.connect(tmp_path / "nhl.sqlite")
    db.migrate(conn)
    upsert(conn, [TeamRow(1, "AAA", "A", "X", "East"), TeamRow(2, "BBB", "B", "X", "East")])
    upsert(conn, [GameRow(1, EARLIER, 2, "2023-10-10", "2023-10-10T23:00:00Z", 1, 2, 3, 2, "REG"),
                  GameRow(2, LATER, 2, "2024-10-10", "2024-10-10T23:00:00Z", 2, 1, 1, 4, "REG")])
    conn.commit()
    return conn


class Fits:
    """A fit that counts how often it ran."""

    def __init__(self, value: float) -> None:
        self.value, self.runs = value, 0

    def __call__(self) -> float:
        self.runs += 1
        return self.value


def kept(cache: FitCache, fit: Fits) -> float:
    return cache.get("thing", LATER, fit, lambda value: value, float)


def test_nothing_is_kept_for_a_database_in_memory(conn: sqlite3.Connection) -> None:
    cache, fit = FitCache(conn, {}), Fits(1.5)
    assert cache.folder is None and kept(cache, fit) == kept(cache, fit) == 1.5 and fit.runs == 2


def test_a_fit_is_kept_and_read_back(tmp_path: Path) -> None:
    with closing(file_db(tmp_path)) as conn:
        fit = Fits(0.123456789012345678)
        assert kept(FitCache(conn, {"a": 1}), fit) == fit.value
        assert kept(FitCache(conn, {"a": 1}), fit) == fit.value and fit.runs == 1  # a new process reads it back exactly
    assert [path.name.split("-")[:2] for path in (tmp_path / FOLDER).iterdir()] == [["thing", str(LATER)]]


def test_a_change_to_earlier_seasons_or_settings_fits_again(tmp_path: Path) -> None:
    with closing(file_db(tmp_path)) as conn:
        fit = Fits(2.0)
        kept(FitCache(conn, {"a": 1}), fit)
        conn.execute("UPDATE games SET home_score = 9 WHERE game_id = 2")  # the season fit itself: its fits stand
        kept(FitCache(conn, {"a": 1}), fit)
        assert fit.runs == 1
        conn.execute("UPDATE games SET home_score = 4 WHERE game_id = 1")  # an earlier season: fit again
        kept(FitCache(conn, {"a": 1}), fit)
        assert fit.runs == 2
        kept(FitCache(conn, {"a": 2}), fit)  # other settings
        assert fit.runs == 3
    assert len(list((tmp_path / FOLDER).iterdir())) == 1  # the stale fits of the same kind and season are gone


def test_a_kept_fit_that_cannot_be_read_is_fit_again(tmp_path: Path) -> None:
    with closing(file_db(tmp_path)) as conn:
        fit = Fits(3.0)
        kept(FitCache(conn, {}), fit)
        for path in (tmp_path / FOLDER).iterdir():
            path.write_text("not json", encoding="utf-8")
        assert kept(FitCache(conn, {}), fit) == 3.0 and fit.runs == 2


def test_a_new_process_gets_the_same_fits_without_replaying_a_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["paths"]["db"] = str(tmp_path / "nhl.sqlite")
    path = tmp_path / "nhl.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    config = load_config(path)
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn:
        db.migrate(conn)
        with db.transaction(conn):
            seed_nhl_league(conn, played_days=30, season=EARLIER)
            seed_nhl_league(conn)
        first = NhlAdapter(conn, config)
        fitted = (first._adjustment(SEASON), first._game_params(SEASON), first._calibration(SEASON))
        second = NhlAdapter(conn, config)
        monkeypatch.setattr(second, "day_inputs", lambda *args: pytest.fail("replayed a game"))
        assert (second._adjustment(SEASON), second._game_params(SEASON), second._calibration(SEASON)) == fitted
