"""Live odds from The Odds API (the-odds-api.com, v4), as market lines. Optional.

The key comes from the ODDS_API_KEY environment variable and never reaches a log or an error
message. Each event's teams and start time are matched to a game in `games`; an event with no
match is reported and skipped. Moneyline (`h2h`), puck line (`spreads`) and totals map to the
`ml`, `puckline` and `total` markets, stamped with the time the book last updated the market.
"""

import os
import sqlite3
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import httpx

from core.betting.lines import MarketLine, validate
from core.betting.markets import MONEYLINE, PUCK_LINE, TOTAL
from core.data import db
from core.data.http import CachedJsonClient, never

API_KEY_VARIABLE = "ODDS_API_KEY"
_MARKETS = {"h2h": MONEYLINE, "spreads": PUCK_LINE, "totals": TOTAL}


class OddsApiError(RuntimeError):
    """The odds could not be fetched."""


@dataclass(frozen=True)
class OddsApiSettings:
    base_url: str
    sport: str
    regions: str
    markets: tuple[str, ...]
    match_window_minutes: int


@dataclass(frozen=True)
class Fetched:
    lines: list[MarketLine]
    unmatched: list[str]  # events with no game: "Away at Home, start time"


def api_key() -> str:
    key = os.environ.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise OddsApiError(f"set {API_KEY_VARIABLE} to fetch live odds")
    return key


def fetch(client: CachedJsonClient, settings: OddsApiSettings, key: str) -> list[dict[str, Any]]:
    """Every upcoming event with its books' current odds."""
    url = f"{settings.base_url.rstrip('/')}/sports/{settings.sport}/odds"
    params = {
        "apiKey": key,
        "regions": settings.regions,
        "markets": ",".join(settings.markets),
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    try:
        return client.get_json(url, params, reuse=never)
    except httpx.HTTPStatusError as error:  # its message would carry the URL, key and all
        raise OddsApiError(f"The Odds API answered {error.response.status_code}") from None
    except httpx.HTTPError as error:
        raise OddsApiError(f"The Odds API could not be reached: {type(error).__name__}") from None


def market_lines(conn: sqlite3.Connection, events: Sequence[Mapping[str, Any]], window_minutes: int) -> Fetched:
    """The events' quotes as market lines of the games they match."""
    teams = {_normal(name): team_id for team_id, name in conn.execute("SELECT team_id, name FROM teams")}
    lines, unmatched = [], []
    for event in events:
        game_id = _match(conn, teams, event, window_minutes)
        if game_id is None:
            unmatched.append(f"{event['away_team']} at {event['home_team']}, {event['commence_time']}")
            continue
        lines += _quotes(game_id, event)
    return Fetched(lines, unmatched)


def _match(conn: sqlite3.Connection, teams: Mapping[str, int], event: Mapping[str, Any], window_minutes: int) -> int | None:
    home, away = teams.get(_normal(event["home_team"])), teams.get(_normal(event["away_team"]))
    if home is None or away is None:
        return None
    start = db.parse_ts(_timestamp(event["commence_time"]))
    window = timedelta(minutes=window_minutes)
    row = conn.execute(
        "SELECT game_id FROM games WHERE home_id = ? AND away_id = ? AND start_ts BETWEEN ? AND ?"
        " ORDER BY abs(julianday(start_ts) - julianday(?)) LIMIT 1",
        (home, away, db.format_ts(start - window), db.format_ts(start + window), db.format_ts(start)),
    ).fetchone()
    return None if row is None else row[0]


def _quotes(game_id: int, event: Mapping[str, Any]) -> list[MarketLine]:
    quotes = []
    for book in event.get("bookmakers", []):
        for offer in book.get("markets", []):
            market = _MARKETS.get(offer["key"])
            if market is None:
                continue
            stamp = _timestamp(offer.get("last_update") or book["last_update"])
            for outcome in offer["outcomes"]:
                quote = MarketLine(
                    game_id=game_id,
                    book=book["key"],
                    market=market,
                    side=_side(market, outcome["name"], event),
                    line=None if market == MONEYLINE else float(outcome["point"]),
                    price_american=int(outcome["price"]),
                    snapshot_ts=stamp,
                )
                validate(quote)
                quotes.append(quote)
    return quotes


def _side(market: str, name: str, event: Mapping[str, Any]) -> str:
    if market == TOTAL:
        return name.lower()
    if name == event["home_team"]:
        return "home"
    if name == event["away_team"]:
        return "away"
    raise OddsApiError(f"outcome {name!r} is neither team of {event['away_team']} at {event['home_team']}")


def _timestamp(text: str) -> str:
    """ISO 8601 as the schema's canonical UTC text; fractional seconds are dropped."""
    return db.format_ts(datetime.fromisoformat(text.replace("Z", "+00:00")))


def _normal(name: str) -> str:
    """A team name without accents, case or punctuation: 'St. Louis Blues' is 'stlouisblues'."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "".join(character for character in plain.casefold() if character.isalnum())
