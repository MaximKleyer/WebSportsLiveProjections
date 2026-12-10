import gzip
import json
from pathlib import Path

import httpx
import pytest

from core.data.http import CachedJsonClient, HttpSettings, RawCache, always, never

URL = "https://api.example.test/v1/thing"
CONNECT_ERROR = object()


def ok(payload: object) -> httpx.Response:
    return httpx.Response(200, json=payload)


def make_client(
    tmp_path: Path, responses: list[object], max_retries: int = 3, min_interval_s: float = 0.0
) -> tuple[CachedJsonClient, list[httpx.Request], list[float]]:
    """A client whose server replies with `responses` in order, recording requests and sleeps."""
    requests: list[httpx.Request] = []
    sleeps: list[float] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = queue.pop(0)
        if reply is CONNECT_ERROR:
            raise httpx.ConnectError("connection refused", request=request)
        assert isinstance(reply, httpx.Response)
        return reply

    settings = HttpSettings(
        timeout_s=5, max_retries=max_retries, backoff_base_s=1.0, backoff_max_s=8.0, min_interval_s=min_interval_s
    )
    client = CachedJsonClient(RawCache(tmp_path), settings, transport=httpx.MockTransport(handler), sleep=sleeps.append)
    return client, requests, sleeps


def test_transient_statuses_are_retried_with_capped_backoff(tmp_path: Path) -> None:
    client, requests, sleeps = make_client(tmp_path, [httpx.Response(503), httpx.Response(502), ok({"a": 1})])
    with client:
        assert client.get_json(URL) == {"a": 1}
    assert len(requests) == 3
    assert len(sleeps) == 2
    assert 0 <= sleeps[0] <= 1.0 and 0 <= sleeps[1] <= 2.0  # base * 2**attempt, full jitter


def test_retry_after_is_honoured(tmp_path: Path) -> None:
    client, _, sleeps = make_client(tmp_path, [httpx.Response(429, headers={"Retry-After": "3"}), ok({})])
    with client:
        client.get_json(URL)
    assert sleeps == [3.0]


def test_gives_up_after_max_retries(tmp_path: Path) -> None:
    client, requests, _ = make_client(tmp_path, [httpx.Response(503)] * 4, max_retries=3)
    with client, pytest.raises(httpx.HTTPStatusError):
        client.get_json(URL)
    assert len(requests) == 4


def test_client_errors_are_not_retried(tmp_path: Path) -> None:
    client, requests, sleeps = make_client(tmp_path, [httpx.Response(404)])
    with client, pytest.raises(httpx.HTTPStatusError):
        client.get_json(URL)
    assert len(requests) == 1
    assert sleeps == []


def test_transport_errors_are_retried(tmp_path: Path) -> None:
    client, requests, _ = make_client(tmp_path, [CONNECT_ERROR, ok({"a": 1})])
    with client:
        assert client.get_json(URL) == {"a": 1}
    assert len(requests) == 2


def test_reusable_payloads_come_from_the_cache(tmp_path: Path) -> None:
    client, requests, _ = make_client(tmp_path, [ok({"state": "OFF"})])
    with client:
        assert client.get_json(URL, reuse=always) == client.get_json(URL, reuse=always)
    assert len(requests) == 1


def test_changeable_payloads_are_fetched_again(tmp_path: Path) -> None:
    client, requests, _ = make_client(tmp_path, [ok({"n": 1}), ok({"n": 2})])
    with client:
        assert client.get_json(URL, reuse=never) == {"n": 1}
        assert client.get_json(URL, reuse=never) == {"n": 2}
    assert len(requests) == 2


def test_cache_keeps_raw_bodies_gzipped_and_keyed_by_query(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, [ok({"q": 1}), ok({"q": 2})])
    with client:
        client.get_json(URL, {"q": 1})
        client.get_json(URL, {"q": 2})
    cache = RawCache(tmp_path)
    assert json.loads(gzip.decompress(cache.path(URL, {"q": 1}).read_bytes())) == {"q": 1}
    assert cache.path(URL, {"q": 1}) != cache.path(URL, {"q": 2})
    assert cache.path(URL, {"b": 2, "a": 1}) == cache.path(URL, {"a": 1, "b": 2})


def test_unreadable_cache_entry_is_a_miss(tmp_path: Path) -> None:
    path = RawCache(tmp_path).path(URL)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not gzip")
    client, requests, _ = make_client(tmp_path, [ok({"fresh": True})])
    with client:
        assert client.get_json(URL) == {"fresh": True}
    assert len(requests) == 1


def test_query_strings_must_be_passed_as_params(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="params"):
        RawCache(tmp_path).path(URL + "?a=1")


def test_requests_are_spaced_by_the_minimum_interval(tmp_path: Path) -> None:
    client, _, sleeps = make_client(tmp_path, [ok({}), ok({})], min_interval_s=0.5)
    with client:
        client.get_json(URL, reuse=never)
        client.get_json(URL, reuse=never)
    assert len(sleeps) == 1
    assert 0 < sleeps[0] <= 0.5
