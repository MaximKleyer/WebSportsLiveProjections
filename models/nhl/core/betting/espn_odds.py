"""Live odds from ESPN's public scoreboard (site.api.espn.com): free, and no key. Optional.

ESPN shows one sportsbook's lines on each game of its scoreboard (DraftKings, in 2026-27): the
moneyline, the puck line and the total, each at the book's opening and current price. `fetch`
reads the scoreboard of the days asked for and returns every game that has odds as an event in
The Odds API's v4 format with that one bookmaker, so `odds_api.market_lines` matches it to a game
and turns it into market lines the same way as an Odds API event.

ESPN doesn't say when a price last moved, so each quote is stamped with the time it was fetched.
A game's odds leave the scoreboard once it starts: the last pull before puck drop is its close.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

from core.data.http import CachedJsonClient


class EspnOddsError(RuntimeError):
    """The scoreboard could not be fetched."""


@dataclass(frozen=True)
class EspnSettings:
    base_url: str  # the league's API root, e.g. https://site.api.espn.com/apis/site/v2/sports/hockey/nhl


def fetch(client: CachedJsonClient, settings: EspnSettings, days: Sequence[date], fetched_at: str) -> list[dict[str, Any]]:
    """The days' games that have odds on ESPN's scoreboard, as v4 events quoted at `fetched_at`."""
    url = f"{settings.base_url.rstrip('/')}/scoreboard"
    events: list[dict[str, Any]] = []
    for day in days:
        try:
            board, _ = client.fetch_json(url, {"dates": f"{day:%Y%m%d}"})  # always afresh: odds move
        except httpx.HTTPStatusError as error:
            raise EspnOddsError(f"ESPN answered {error.response.status_code}") from None
        except httpx.HTTPError as error:
            raise EspnOddsError(f"ESPN could not be reached: {type(error).__name__}") from None
        events += scoreboard_events(board, fetched_at)
    return events


def scoreboard_events(board: Mapping[str, Any], fetched_at: str) -> list[dict[str, Any]]:
    """A scoreboard's games that have odds, as v4 events; the others (started, not yet priced) are left out."""
    return [event for game in board.get("events", []) if (event := _event(game, fetched_at)) is not None]


def _event(game: Mapping[str, Any], stamp: str) -> dict[str, Any] | None:
    competition = (game.get("competitions") or [{}])[0]
    teams = {side.get("homeAway"): side.get("team", {}).get("displayName") for side in competition.get("competitors", [])}
    home, away = teams.get("home"), teams.get("away")
    odds = next(iter(competition.get("odds") or []), None)
    if not home or not away or not game.get("date") or not odds:
        return None
    markets = [offer for offer in (_moneyline(odds, home, away), _spread(odds, home, away), _total(odds)) if offer]
    if not markets:
        return None
    title = odds.get("provider", {}).get("name") or "ESPN"
    return {
        "id": str(game.get("id", "")),
        "commence_time": game["date"],
        "home_team": home,
        "away_team": away,
        "bookmakers": [{
            "key": re.sub(r"[^a-z0-9]", "", title.lower()),  # "DraftKings" -> "draftkings", as The Odds API keys it
            "title": title,
            "last_update": stamp,
            "markets": [{**offer, "last_update": stamp} for offer in markets],
        }],
    }


def _current(odds: Mapping[str, Any], market: str, side: str) -> Mapping[str, Any]:
    """A side's current quote: ESPN calls it the close, and keeps the opening one beside it."""
    return (odds.get(market) or {}).get(side, {}).get("close") or {}


def _moneyline(odds: Mapping[str, Any], home: str, away: str) -> dict[str, Any] | None:
    prices = [price(_current(odds, "moneyline", side).get("odds")) for side in ("home", "away")]
    if None in prices:
        return None
    return {"key": "h2h", "outcomes": [{"name": home, "price": prices[0]}, {"name": away, "price": prices[1]}]}


def _spread(odds: Mapping[str, Any], home: str, away: str) -> dict[str, Any] | None:
    quotes = [_current(odds, "pointSpread", side) for side in ("home", "away")]
    prices = [price(quote.get("odds")) for quote in quotes]
    points = [line(quote.get("line")) for quote in quotes]
    if None in prices or None in points or points[0] != -points[1]:
        return None
    return {"key": "spreads", "outcomes": [{"name": home, "price": prices[0], "point": points[0]},
                                           {"name": away, "price": prices[1], "point": points[1]}]}


def _total(odds: Mapping[str, Any]) -> dict[str, Any] | None:
    quotes = [_current(odds, "total", side) for side in ("over", "under")]
    prices = [price(quote.get("odds")) for quote in quotes]
    points = [line(quote.get("line")) for quote in quotes]
    if None in prices or None in points or points[0] != points[1] or points[0] <= 0:
        return None
    return {"key": "totals", "outcomes": [{"name": "Over", "price": prices[0], "point": points[0]},
                                          {"name": "Under", "price": prices[1], "point": points[1]}]}


def price(text: Any) -> int | None:
    """ESPN's price text as American odds: '-155' -> -155, '+130' -> 130, 'EVEN' -> 100; else None."""
    if text is None:
        return None
    value = str(text).strip().upper()
    if value in ("EVEN", "EV"):
        return 100
    try:
        american = int(float(value))
    except ValueError:
        return None
    return american if american <= -100 or american >= 100 else None


def line(text: Any) -> float | None:
    """ESPN's line text as a number: '-1.5' -> -1.5, 'o5.5' / 'u5.5' -> 5.5, 'PK' -> 0.0; else None."""
    if text is None:
        return None
    value = str(text).strip().lower().removeprefix("o").removeprefix("u")
    if value in ("pk", "pick"):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return None
