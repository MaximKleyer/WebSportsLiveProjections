"""Live odds from The Odds API (the-odds-api.com, v4), as market lines. Optional.

The key comes from the ODDS_API_KEY environment variable and never reaches a log or an error
message. Each event's teams and start time are matched to a game in `games`; an event with no
match is reported and skipped. Moneyline (`h2h`), puck line (`spreads`) and totals map to the
`ml`, `puckline` and `total` markets, stamped with the time the book last updated the market.

The account's usage comes back on every response (the x-requests-* headers): credits used
since the quota last reset, credits left, and what the request cost. An odds request costs one
credit per market per region; the sports list costs nothing, so `check_usage` reads the quota
for free. The API does not say when its quota resets: `odds_api.quota_reset_day` says.
"""

import calendar
import os
import sqlite3
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import httpx

from core.betting.lines import MarketLine, validate
from core.betting.markets import MONEYLINE, PUCK_LINE, TOTAL
from core.data import db
from core.data.http import CachedJsonClient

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


@dataclass(frozen=True)
class Usage:
    """The account's quota as a response reported it."""

    used: int  # credits used since the quota last reset
    remaining: int  # credits left until it resets
    last: int  # what the request cost

    @property
    def quota(self) -> int:
        return self.used + self.remaining


@dataclass(frozen=True)
class Odds:
    events: list[dict[str, Any]]
    usage: Usage | None  # None if the response did not report it


@dataclass(frozen=True)
class QuotaStatus:
    """Where the account stands in its quota month after a run's requests."""

    usage: Usage
    calls: int  # odds requests the run made
    credits: int  # what they cost
    call_cost: int  # credits an odds request costs
    today: date
    start: date  # the quota month's first day
    reset: date  # the day it resets

    @property
    def calls_left(self) -> int:
        return self.usage.remaining // self.call_cost if self.call_cost else 0

    @property
    def days_left(self) -> int:
        return (self.reset - self.today).days  # today included


def api_key() -> str:
    key = os.environ.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise OddsApiError(f"set {API_KEY_VARIABLE} to fetch live odds")
    return key


def fetch(client: CachedJsonClient, settings: OddsApiSettings, key: str) -> Odds:
    """Every upcoming event with its books' current odds, and the account's usage."""
    url = f"{settings.base_url.rstrip('/')}/sports/{settings.sport}/odds"
    params = {
        "apiKey": key,
        "regions": settings.regions,
        "markets": ",".join(settings.markets),
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    events, headers = _get(client, url, params)
    return Odds(events, usage(headers))


def check_usage(client: CachedJsonClient, settings: OddsApiSettings, key: str) -> Usage:
    """The account's usage as it stands, read from the sports list, which costs no credit."""
    _, headers = _get(client, f"{settings.base_url.rstrip('/')}/sports", {"apiKey": key})
    found = usage(headers)
    if found is None:
        raise OddsApiError("The Odds API did not report the account's usage")
    return found


def _get(client: CachedJsonClient, url: str, params: Mapping[str, str]) -> tuple[Any, Mapping[str, str]]:
    try:
        return client.fetch_json(url, params)
    except httpx.HTTPStatusError as error:  # its message would carry the URL, key and all
        raise OddsApiError(f"The Odds API answered {error.response.status_code}") from None
    except httpx.HTTPError as error:
        raise OddsApiError(f"The Odds API could not be reached: {type(error).__name__}") from None


def usage(headers: Mapping[str, str]) -> Usage | None:
    """The x-requests-* headers of a response, or None if it lacks them."""
    try:
        return Usage(*(int(float(headers.get(name, "0" if name == "x-requests-last" else "")))
                       for name in ("x-requests-used", "x-requests-remaining", "x-requests-last")))
    except ValueError:
        return None


def call_cost(settings: OddsApiSettings) -> int:
    """Credits an odds request costs: one per market per region (the API's rule)."""
    return len(settings.markets) * len([region for region in settings.regions.split(",") if region.strip()])


def quota_status(usage_now: Usage, settings: OddsApiSettings, reset_day: int, today: date, calls: int) -> QuotaStatus:
    """The account's standing after `calls` odds requests, the last of which reported `usage_now`."""
    start, reset = quota_month(today, reset_day)
    return QuotaStatus(usage_now, calls, calls * usage_now.last, call_cost(settings), today, start, reset)


def quota_month(today: date, reset_day: int) -> tuple[date, date]:
    """The quota month `today` falls in: from its reset on `reset_day` (the month's last day in a
    shorter month) up to the next reset."""
    if not 1 <= reset_day <= 31:
        raise ValueError(f"odds_api.quota_reset_day must be a day of the month, got {reset_day}")

    def reset_in(year: int, month: int) -> date:
        return date(year, month, min(reset_day, calendar.monthrange(year, month)[1]))

    previous = (today.year - (today.month == 1), (today.month - 2) % 12 + 1)
    following = (today.year + (today.month == 12), today.month % 12 + 1)
    this = reset_in(today.year, today.month)
    return (this, reset_in(*following)) if today >= this else (reset_in(*previous), this)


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
