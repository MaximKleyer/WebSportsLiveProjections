"""ESPN's scoreboard odds: games turned into The Odds API's v4 events, and from there into market lines.

GAME below copies the shape of a real scoreboard event (site.api.espn.com, 2026-10-08), cut down to
the fields the client reads; the prices are the ones ESPN showed for that game.
"""

import sqlite3
from datetime import date
from pathlib import Path

import httpx
import pytest

from core.betting import espn_odds, odds_api
from core.betting.lines import MarketLine
from core.data.http import CachedJsonClient, HttpSettings, RawCache
from test_odds_api import GAME as GAME_ID
from test_odds_api import seed

SETTINGS = espn_odds.EspnSettings("https://site.api.espn.test/apis/site/v2/sports/hockey/nhl")
STAMP = "2026-10-10T18:00:05Z"


def quote(line: str | None, odds: str) -> dict:
    return {"close": {"odds": odds, **({} if line is None else {"line": line})}, "open": {"odds": "-110"}}


GAME = {
    "id": "401891900",
    "date": "2026-10-10T23:08Z",
    "competitions": [{
        "competitors": [
            {"homeAway": "home", "team": {"abbreviation": "MTL", "displayName": "Montréal Canadiens"}},
            {"homeAway": "away", "team": {"abbreviation": "STL", "displayName": "St. Louis Blues"}},
        ],
        "odds": [{
            "provider": {"id": "100", "name": "DraftKings"},
            "details": "MTL -135",
            "overUnder": 6.0,
            "spread": -1.5,
            "moneyline": {"home": quote(None, "-135"), "away": quote(None, "+114")},
            "pointSpread": {"home": quote("-1.5", "+180"), "away": quote("+1.5", "-218")},
            "total": {"over": quote("o6", "-108"), "under": quote("u6", "-112")},
        }],
    }],
}


def board(*games: dict) -> dict:
    return {"events": list(games)}


def test_a_scoreboard_game_becomes_a_v4_event_with_one_bookmaker() -> None:
    [event] = espn_odds.scoreboard_events(board(GAME), STAMP)
    assert (event["home_team"], event["away_team"], event["commence_time"]) == (
        "Montréal Canadiens", "St. Louis Blues", "2026-10-10T23:08Z")
    [book] = event["bookmakers"]
    assert (book["key"], book["title"], book["last_update"]) == ("draftkings", "DraftKings", STAMP)
    assert [(m["key"], m["last_update"], m["outcomes"]) for m in book["markets"]] == [
        ("h2h", STAMP, [{"name": "Montréal Canadiens", "price": -135}, {"name": "St. Louis Blues", "price": 114}]),
        ("spreads", STAMP, [{"name": "Montréal Canadiens", "price": 180, "point": -1.5},
                            {"name": "St. Louis Blues", "price": -218, "point": 1.5}]),
        ("totals", STAMP, [{"name": "Over", "price": -108, "point": 6.0}, {"name": "Under", "price": -112, "point": 6.0}]),
    ]


def test_its_quotes_become_market_lines_of_the_game(conn: sqlite3.Connection) -> None:
    seed(conn)
    fetched = odds_api.market_lines(conn, espn_odds.scoreboard_events(board(GAME), STAMP), window_minutes=30)
    assert fetched.unmatched == []
    assert fetched.lines == [
        MarketLine(GAME_ID, "draftkings", "ml", "home", None, -135, STAMP),
        MarketLine(GAME_ID, "draftkings", "ml", "away", None, 114, STAMP),
        MarketLine(GAME_ID, "draftkings", "puckline", "home", -1.5, 180, STAMP),
        MarketLine(GAME_ID, "draftkings", "puckline", "away", 1.5, -218, STAMP),
        MarketLine(GAME_ID, "draftkings", "total", "over", 6.0, -108, STAMP),
        MarketLine(GAME_ID, "draftkings", "total", "under", 6.0, -112, STAMP),
    ]


def odds_of(game: dict) -> dict:
    return game["competitions"][0]["odds"][0]


def with_odds(**changes) -> dict:
    """GAME with some of its odds replaced; a value of None removes that market."""
    odds = {key: value for key, value in {**odds_of(GAME), **changes}.items() if value is not None}
    return {**GAME, "competitions": [{**GAME["competitions"][0], "odds": [odds]}]}


def markets(game: dict) -> list[str]:
    events = espn_odds.scoreboard_events(board(game), STAMP)
    return [m["key"] for m in events[0]["bookmakers"][0]["markets"]] if events else []


def test_a_market_missing_a_side_or_out_of_line_is_left_out() -> None:
    assert markets(with_odds(total=None)) == ["h2h", "spreads"]
    assert markets(with_odds(moneyline={"home": quote(None, "-135"), "away": {}})) == ["spreads", "totals"]
    assert markets(with_odds(pointSpread={"home": quote("-1.5", "+180"), "away": quote("-1.5", "-218")})) == ["h2h", "totals"]
    assert markets(with_odds(total={"over": quote("o6", "-108"), "under": quote("u6.5", "-112")})) == ["h2h", "spreads"]


def test_games_without_odds_are_left_out() -> None:
    started = {**GAME, "competitions": [{**GAME["competitions"][0], "odds": []}]}  # ESPN drops them at puck drop
    no_odds = {**GAME, "competitions": [{key: value for key, value in GAME["competitions"][0].items() if key != "odds"}]}
    bare = with_odds(moneyline=None, pointSpread=None, total=None)
    assert espn_odds.scoreboard_events(board(started, no_odds, bare), STAMP) == []
    assert espn_odds.scoreboard_events({}, STAMP) == []


@pytest.mark.parametrize(("text", "american"), [
    ("-155", -155), ("+130", 130), ("130", 130), ("EVEN", 100), ("even", 100), (" -110 ", -110),
    ("-99", None), ("+50", None), ("", None), ("OFF", None), (None, None),
])
def test_prices(text: str | None, american: int | None) -> None:
    assert espn_odds.price(text) == american


@pytest.mark.parametrize(("text", "value"), [
    ("-1.5", -1.5), ("+1.5", 1.5), ("o5.5", 5.5), ("u6", 6.0), ("PK", 0.0), ("", None), ("x", None), (None, None),
])
def test_lines(text: str | None, value: float | None) -> None:
    assert espn_odds.line(text) == value


def client(tmp_path: Path, handler) -> CachedJsonClient:
    settings = HttpSettings(timeout_s=5, max_retries=0, backoff_base_s=1.0, backoff_max_s=1.0, min_interval_s=0.0)
    return CachedJsonClient(RawCache(tmp_path), settings, transport=httpx.MockTransport(handler), sleep=lambda _: None)


def test_fetch_reads_each_day_s_scoreboard_afresh(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=board(GAME))

    days = [date(2026, 10, 10), date(2026, 10, 11)]
    with client(tmp_path, handler) as http:
        assert len(espn_odds.fetch(http, SETTINGS, days, STAMP)) == 2
        assert len(espn_odds.fetch(http, SETTINGS, days[:1], STAMP)) == 1
    assert [request.url.path for request in requests] == ["/apis/site/v2/sports/hockey/nhl/scoreboard"] * 3
    assert [dict(request.url.params) for request in requests] == [
        {"dates": "20261010"}, {"dates": "20261011"}, {"dates": "20261010"}]  # never served from the cache


@pytest.mark.parametrize("status", [404, 503])
def test_errors_say_what_went_wrong(tmp_path: Path, status: int) -> None:
    with client(tmp_path, lambda request: httpx.Response(status)) as http:
        with pytest.raises(espn_odds.EspnOddsError, match=str(status)):
            espn_odds.fetch(http, SETTINGS, [date(2026, 10, 10)], STAMP)

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with client(tmp_path, unreachable) as http:
        with pytest.raises(espn_odds.EspnOddsError, match="could not be reached: ConnectError"):
            espn_odds.fetch(http, SETTINGS, [date(2026, 10, 10)], STAMP)
