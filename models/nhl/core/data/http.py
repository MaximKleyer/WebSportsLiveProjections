"""HTTP GET with retries, exponential backoff and an on-disk raw JSON cache."""

import gzip
import hashlib
import itertools
import json
import os
import random
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx

Params = Mapping[str, str | int]
Reuse = Callable[[Any], bool]

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_QUERY_DIGEST_CHARS = 16


def always(_: Any) -> bool:
    return True


def never(_: Any) -> bool:
    return False


@dataclass(frozen=True)
class HttpSettings:
    timeout_s: float
    max_retries: int
    backoff_base_s: float  # retry k sleeps up to min(backoff_max_s, backoff_base_s * 2**k)
    backoff_max_s: float
    min_interval_s: float  # minimum spacing between requests, across threads


class RawCache:
    """Response bodies, gzipped, at <root>/<host>/<path>[__<query digest>].json.gz."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, url: str, params: Params | None = None) -> Path:
        parts = urlsplit(url)
        if parts.query:
            raise ValueError(f"pass query parameters via params, not in the URL: {url}")
        name = f"{parts.netloc}/{parts.path.strip('/')}"
        if params:
            query = urlencode(sorted((key, str(value)) for key, value in params.items()))
            name += "__" + hashlib.sha256(query.encode("utf-8")).hexdigest()[:_QUERY_DIGEST_CHARS]
        return self.root / f"{name}.json.gz"

    def read(self, url: str, params: Params | None = None) -> bytes | None:
        try:
            return gzip.decompress(self.path(url, params).read_bytes())
        except (OSError, EOFError):  # missing or unreadable: a cache miss
            return None

    def write(self, url: str, params: Params | None, body: bytes) -> None:
        path = self.path(url, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
        partial.write_bytes(gzip.compress(body, mtime=0))
        os.replace(partial, path)


class CachedJsonClient:
    """GETs JSON through a RawCache, retrying transient failures with exponential backoff.

    Every response is cached. A cached payload is served only when `reuse(payload)` says
    it can no longer change (for example, a finished game); otherwise it is fetched again.
    Safe to share across threads.
    """

    def __init__(
        self,
        cache: RawCache,
        settings: HttpSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache = cache
        self.settings = settings
        self._http = httpx.Client(timeout=settings.timeout_s, transport=transport, follow_redirects=True)
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_request_at = 0.0

    def __enter__(self) -> "CachedJsonClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def get_json(self, url: str, params: Params | None = None, *, reuse: Reuse = always) -> Any:
        cached = self.cache.read(url, params)
        if cached is not None:
            payload = json.loads(cached)
            if reuse(payload):
                return payload
        payload, _ = self.fetch_json(url, params)
        return payload

    def fetch_json(self, url: str, params: Params | None = None) -> tuple[Any, httpx.Headers]:
        """GET JSON afresh, never from the cache but into it, with the response's headers."""
        response = self._fetch(url, params)
        payload = json.loads(response.content)  # only valid JSON reaches the cache
        self.cache.write(url, params, response.content)
        return payload, response.headers

    def _fetch(self, url: str, params: Params | None) -> httpx.Response:
        for attempt in itertools.count():
            self._throttle()
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError:
                if attempt >= self.settings.max_retries:
                    raise
                self._sleep(self._backoff(attempt))
                continue
            if response.status_code in RETRY_STATUSES and attempt < self.settings.max_retries:
                self._sleep(self._retry_after(response) or self._backoff(attempt))
                continue
            response.raise_for_status()
            return response
        raise AssertionError("unreachable")

    def _backoff(self, attempt: int) -> float:
        cap = min(self.settings.backoff_max_s, self.settings.backoff_base_s * 2**attempt)
        return random.uniform(0.0, cap)  # "full jitter"

    def _retry_after(self, response: httpx.Response) -> float | None:
        try:
            seconds = float(response.headers.get("Retry-After", ""))
        except ValueError:
            return None
        return min(max(seconds, 0.0), self.settings.backoff_max_s)

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_request_at)
            self._next_request_at = start + self.settings.min_interval_s
        if start > now:
            self._sleep(start - now)
