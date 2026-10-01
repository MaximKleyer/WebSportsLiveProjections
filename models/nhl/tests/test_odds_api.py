"""The Odds API client: events matched to games, quotes turned into market lines, the key kept secret.

The events below follow the documented v4 response format (the-odds-api.com/liveapi/guides/v4);
they are written for the test, not recorded, since no API key was available to record one.
"""

import sqlite3
from datetime import date
from pathlib import Path

import httpx
import pytest

from core.betting import odds_api
from core.betting.lines import MarketLine
from core.data.http import CachedJsonClient, HttpSettings, RawCache
from core.data.store import GameRow, TeamRow, upsert

SETTINGS = odds_api.OddsApiSettings("https://api.the-odds-api.test/v4", "icehockey_nhl", "us", ("h2h", "spreads", "totals"), 30)
GAME = 2026020010
EVENT = {
    "id": "abc123",
    "sport_key": "icehockey_nhl",
    "commence_time": "2026-10-10T23:08:00Z",
    "home_team": "Montr\u00e9al Canadiens",
    "away_team": "St. Louis Blues",
    "bookmakers": [
        {
            "key": "draftkings",
            "title": "DraftKings",
            "last_update": "2026-10-10T17:59:12Z",
            "markets": [
                {"key": "h2h", "last_update": "2026-10-10T17:59:12Z", "outcomes": [
                    {"name": "Montr\u00e9al Canadiens", "price": -135}, {"name": "St. Louis Blues", "price": 114}]},
                {"key": "spreads", "last_update": "2026-10-10T17:58:40.123Z", "outcomes": [
                    {"name": "Montr\u00e9al Canadiens", "price": 180, "point": -1.5},
                    {"name": "St. Louis Blues", "price": -218, "point": 1.5}]},
                {"key": "totals", "last_update": "2026-10-10T17:59:12Z", "outcomes": [
                    {"name": "Over", "price": -108, "point": 6.0}, {"name": "Under", "price": -112, "point": 6.0}]},
                {"key": "h2h_lay", "outcomes": []},  # a market the model does not price
            ],
        }
    ],
}


def seed(conn: sqlite3.Connection) -> None:
    upsert(conn, [TeamRow(8, "MTL", "Montr\u00e9al Canadiens", None, None), TeamRow(19, "STL", "St. Louis Blues", None, None)])
    upsert(conn, [GameRow(GAME, 20262027, 2, "2026-10-10", "2026-10-10T23:00:00Z", 8, 19, None, None, None)])


def test_events_become_market_lines_of_their_games(conn: sqlite3.Connection) -> None:
    seed(conn)
    fetched = odds_api.market_lines(conn, [EVENT], window_minutes=30)
    assert fetched.unmatched == []
    assert fetched.lines == [
        MarketLine(GAME, "draftkings", "ml", "home", None, -135, "2026-10-10T17:59:12Z"),
        MarketLine(GAME, "draftkings", "ml", "away", None, 114, "2026-10-10T17:59:12Z"),
        MarketLine(GAME, "draftkings", "puckline", "home", -1.5, 180, "2026-10-10T17:58:40Z"),
        MarketLine(GAME, "draftkings", "puckline", "away", 1.5, -218, "2026-10-10T17:58:40Z"),
        MarketLine(GAME, "draftkings", "total", "over", 6.0, -108, "2026-10-10T17:59:12Z"),
        MarketLine(GAME, "draftkings", "total", "under", 6.0, -112, "2026-10-10T17:59:12Z"),
    ]


def test_team_names_match_without_accents_case_or_punctuation(conn: sqlite3.Connection) -> None:
    seed(conn)
    renamed = {"Montréal Canadiens": "MONTREAL CANADIENS", "St. Louis Blues": "St Louis Blues"}

    def plain(name: str) -> str:
        return renamed.get(name, name)

    event = {
        **EVENT,
        "home_team": plain(EVENT["home_team"]),
        "away_team": plain(EVENT["away_team"]),
        "bookmakers": [{**book, "markets": [
            {**offer, "outcomes": [{**outcome, "name": plain(outcome["name"])} for outcome in offer["outcomes"]]}
            for offer in book["markets"]
        ]} for book in EVENT["bookmakers"]],
    }
    fetched = odds_api.market_lines(conn, [event], window_minutes=30)
    assert fetched.unmatched == [] and len(fetched.lines) == 6
    assert {line.side for line in fetched.lines if line.market == "ml"} == {"home", "away"}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"commence_time": "2026-10-11T23:08:00Z"}, "a day later: another game"),
        ({"home_team": "Seattle Kraken"}, "a team the database does not know"),
        ({"home_team": "St. Louis Blues", "away_team": "Montr\u00e9al Canadiens"}, "home and away swapped"),
    ],
)
def test_events_without_a_game_are_reported(conn: sqlite3.Connection, change: dict[str, str], reason: str) -> None:
    seed(conn)
    fetched = odds_api.market_lines(conn, [{**EVENT, **change}], window_minutes=30)
    assert fetched.lines == [], reason
    assert len(fetched.unmatched) == 1


def test_a_missing_key_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(odds_api.API_KEY_VARIABLE, raising=False)
    with pytest.raises(odds_api.OddsApiError, match="ODDS_API_KEY"):
        odds_api.api_key()
    monkeypatch.setenv(odds_api.API_KEY_VARIABLE, " secret ")
    assert odds_api.api_key() == "secret"


def client(tmp_path: Path, handler) -> CachedJsonClient:
    settings = HttpSettings(timeout_s=5, max_retries=0, backoff_base_s=1.0, backoff_max_s=1.0, min_interval_s=0.0)
    return CachedJsonClient(RawCache(tmp_path), settings, transport=httpx.MockTransport(handler), sleep=lambda _: None)


def test_fetch_asks_for_american_odds_on_the_configured_markets(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[EVENT])

    with client(tmp_path, handler) as http:
        assert odds_api.fetch(http, SETTINGS, "secret-key").events == [EVENT]
        assert odds_api.fetch(http, SETTINGS, "secret-key").events == [EVENT]
    assert len(requests) == 2  # odds are never served from the cache
    params = dict(requests[0].url.params)
    assert requests[0].url.path == "/v4/sports/icehockey_nhl/odds"
    assert params == {"apiKey": "secret-key", "regions": "us", "markets": "h2h,spreads,totals",
                      "oddsFormat": "american", "dateFormat": "iso"}
    assert not any("secret-key" in path.name for path in tmp_path.rglob("*"))


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("status", [401, 429])
def test_errors_never_show_the_key(tmp_path: Path, status: int, check: bool) -> None:
    with client(tmp_path, lambda request: httpx.Response(status)) as http:
        with pytest.raises(odds_api.OddsApiError) as caught:
            (odds_api.check_usage if check else odds_api.fetch)(http, SETTINGS, "secret-key")
    assert str(status) in str(caught.value)
    assert "secret-key" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


USAGE_HEADERS = {"x-requests-used": "48", "x-requests-remaining": "452", "x-requests-last": "3"}


def test_each_response_reports_the_account_s_usage(tmp_path: Path) -> None:
    with client(tmp_path, lambda request: httpx.Response(200, json=[EVENT], headers=USAGE_HEADERS)) as http:
        usage = odds_api.fetch(http, SETTINGS, "secret-key").usage
    assert usage == odds_api.Usage(used=48, remaining=452, last=3) and usage.quota == 500
    assert odds_api.call_cost(SETTINGS) == 3  # three markets in one region
    assert odds_api.usage({}) is None and odds_api.usage({"x-requests-used": "1", "x-requests-remaining": "x"}) is None


def test_the_usage_check_reads_the_free_sports_list(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[], headers={**USAGE_HEADERS, "x-requests-last": "0"})

    with client(tmp_path, handler) as http:
        assert odds_api.check_usage(http, SETTINGS, "secret-key") == odds_api.Usage(48, 452, 0)
    assert requests[0].url.path == "/v4/sports" and dict(requests[0].url.params) == {"apiKey": "secret-key"}
    with client(tmp_path, lambda request: httpx.Response(200, json=[])) as http:
        with pytest.raises(odds_api.OddsApiError, match="usage"):
            odds_api.check_usage(http, SETTINGS, "secret-key")


@pytest.mark.parametrize(("today", "reset_day", "month"), [
    (date(2026, 10, 1), 1, (date(2026, 10, 1), date(2026, 11, 1))),
    (date(2026, 10, 15), 20, (date(2026, 9, 20), date(2026, 10, 20))),
    (date(2026, 12, 25), 15, (date(2026, 12, 15), date(2027, 1, 15))),
    (date(2027, 1, 5), 10, (date(2026, 12, 10), date(2027, 1, 10))),
    (date(2027, 2, 10), 31, (date(2027, 1, 31), date(2027, 2, 28))),  # a short month resets on its last day
    (date(2027, 3, 1), 31, (date(2027, 2, 28), date(2027, 3, 31))),
])
def test_the_quota_month(today: date, reset_day: int, month: tuple[date, date]) -> None:
    assert odds_api.quota_month(today, reset_day) == month


def test_quota_status_counts_calls_left_and_days_left() -> None:
    status = odds_api.quota_status(odds_api.Usage(48, 452, 3), SETTINGS, 1, date(2026, 10, 1), calls=1)
    assert (status.calls, status.credits, status.call_cost) == (1, 3, 3)
    assert (status.calls_left, status.days_left, status.reset) == (150, 31, date(2026, 11, 1))
    with pytest.raises(ValueError, match="quota_reset_day"):
        odds_api.quota_month(date(2026, 10, 1), 0)
