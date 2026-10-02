"""Season-level fits kept between runs.

Some parameters of a season are fit on every season before it: the situational and goalie
coefficients, the score model's parameters, the calibration, the season simulation's spread.
Fitting them replays every earlier game day, close to a minute, and each new process used to
do it again. They change only when the earlier seasons' data, the code or the settings do, so
each is kept in a small JSON file beside the database (in `fits/`), under a digest of all
three, and fit again when any of them changes. A kept value is the one the fit gives: the
predictions do not change, only how soon they come.

The digest of the data is a checksum per season of what the fits read (games and results,
shots and xG, team stats, starters, venues, goalie lists, teams), taken over the seasons
before the one fit: new games of the current season leave its fits in place. It decides only
whether a kept fit is still current; it never feeds a prediction.
"""

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Callable, Mapping
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any, TypeVar

from core.config import PROJECT_ROOT

T = TypeVar("T")
FOLDER = "fits"
# The code the fits run: the core, the sport, and the season simulation's spread fit. A change
# anywhere else (the CLI, what it prints) leaves them in place.
_SOURCES = ("core", "sports", "pipelines/season_run.py")
_LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn")
_KEY_CHARS = 20
# Per season: checksums of the rows a later season's fits read from it.
_SEASON_SUMS_SQL = (
    "SELECT season, count(*), total(home_score), total(away_score), total(CASE end_type WHEN 'OT' THEN 1"
    " WHEN 'SO' THEN 2 ELSE 0 END), total(game_type), total(home_id), total(away_id), total(julianday(start_ts))"
    " FROM games GROUP BY season",
    "SELECT g.season, count(*), total(s.xg), total(s.empty_net), total(s.goalie_id), total(s.period),"
    " total(s.event_type = 'goal'), total(s.team_id) FROM shots s JOIN games g ON g.game_id = s.game_id"
    " GROUP BY g.season",
    "SELECT g.season, count(*), total(t.goals), total(t.shots), total(t.xg), total(t.xg_5v5), total(t.xga_5v5)"
    " FROM team_game_stats t JOIN games g ON g.game_id = t.game_id GROUP BY g.season",
    "SELECT g.season, count(*), total(a.goalie_id), total(a.team_id), total(julianday(a.snapshot_ts)),"
    " total(a.status = 'actual') FROM goalie_starts a JOIN games g ON g.game_id = a.game_id GROUP BY g.season",
    "SELECT g.season, count(*), total(v.utc_offset_min), total(v.eastern_utc_offset_min), total(v.neutral_site)"
    " FROM game_venues v JOIN games g ON g.game_id = v.game_id GROUP BY g.season",
)
_SEASON_STARTS_SQL = "SELECT season, min(start_ts) FROM games GROUP BY season"
_ROSTERS_BEFORE_SQL = "SELECT count(*), total(team_id), total(goalie_id), total(julianday(snapshot_ts)) FROM goalie_rosters WHERE snapshot_ts < ?"
_TEAMS_SQL = "SELECT team_id, abbrev, division, conference FROM teams ORDER BY team_id"


class FitCache:
    """Fits kept on disk beside a database file; with an in-memory database, nothing is kept."""

    def __init__(self, conn: sqlite3.Connection, settings: Mapping[str, Any]) -> None:
        self.conn = conn
        self.folder = database_folder(conn)
        self._settings = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
        self._data: dict[int, str] | None = None
        self._lock = threading.Lock()

    def get(self, kind: str, season: int, fit: Callable[[], T], encode: Callable[[T], Any],
            decode: Callable[[Any], T]) -> T:
        """The fit of `kind` for `season`: kept on disk if it is current, else fit and kept."""
        if self.folder is None:
            return fit()
        path = self.folder / FOLDER / f"{kind}-{season}-{self.key(kind, season)}.json"
        try:
            return decode(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):  # missing, unreadable or of another shape: fit it
            pass
        value = fit()
        _write(path, encode(value))
        return value

    def key(self, kind: str, season: int) -> str:
        parts = (kind, str(season), code_digest(), library_versions(), self._settings, self._data_digest(season))
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:_KEY_CHARS]

    def _data_digest(self, season: int) -> str:
        with self._lock:
            if self._data is None:
                self._data = _data_digests(self.conn)
        return self._data.get(season) or _data_digests(self.conn).get(season, "")


def database_folder(conn: sqlite3.Connection) -> Path | None:
    """The folder of the connection's database file; None for a database in memory."""
    for _, name, file in conn.execute("PRAGMA database_list").fetchall():
        if name == "main":
            return Path(file).parent if file else None
    return None


@cache
def code_digest() -> str:
    """The source the fits run: any change to it may change a fit (line endings aside)."""
    digest = hashlib.sha256()
    for source in _SOURCES:
        root = PROJECT_ROOT / source
        for path in [root] if root.is_file() else sorted(root.rglob("*.py")):
            digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


@cache
def library_versions() -> str:
    return ",".join(f"{name}={_version(name)}" for name in _LIBRARIES)


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "none"


def _data_digests(conn: sqlite3.Connection) -> dict[int, str]:
    """season -> a digest of the data of every season before it, and of the goalie lists known
    before it opened."""
    sums: dict[int, list[str]] = {}
    for sql in _SEASON_SUMS_SQL:
        for season, *values in conn.execute(sql).fetchall():
            sums.setdefault(int(season), []).append(repr(values))
    teams = repr([tuple(row) for row in conn.execute(_TEAMS_SQL)])  # plain tuples: a Row's repr has its address
    starts = {int(season): start for season, start in conn.execute(_SEASON_STARTS_SQL)}
    digests = {}
    for season in sorted(starts):
        digest = hashlib.sha256(teams.encode("utf-8"))
        for earlier in sorted(s for s in sums if s < season):
            digest.update(f"{earlier}:{'|'.join(sums[earlier])}".encode("utf-8"))
        digest.update(repr(tuple(conn.execute(_ROSTERS_BEFORE_SQL, (starts[season],)).fetchone())).encode("utf-8"))
        digests[season] = digest.hexdigest()
    return digests


def _write(path: Path, payload: Any) -> None:
    """Write the fit, then drop the stale fits of the same kind and season (other keys)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    partial.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(partial, path)
    kind_season = path.name.rsplit("-", 1)[0]
    for old in path.parent.glob(f"{kind_season}-*.json"):
        if old != path:
            old.unlink(missing_ok=True)
