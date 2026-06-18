"""Rate-limited HTTP client for SEC EDGAR JSON APIs.

SEC enforces ~10 req/s per IP and requires a descriptive User-Agent ("Name email");
a missing/blank UA returns 403, and exceeding the rate triggers 429 + a ~10-minute IP block.
We throttle to SEC_RATE_LIMIT_PER_SEC and retry transient failures with backoff.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from filinglens.config import SEC_RATE_LIMIT_PER_SEC, settings

_MIN_INTERVAL = 1.0 / SEC_RATE_LIMIT_PER_SEC
_lock = threading.Lock()
_last_call = 0.0


def _throttle() -> None:
    """Block until at least _MIN_INTERVAL has elapsed since the previous request."""
    global _last_call
    with _lock:
        now = time.monotonic()
        wait = _MIN_INTERVAL - (now - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


_client = httpx.Client(
    headers={"User-Agent": settings.sec_user_agent, "Accept-Encoding": "gzip, deflate"},
    timeout=30.0,
    follow_redirects=True,
)


class SECRetryable(Exception):
    """Transient SEC error worth retrying (429 / 5xx)."""


@retry(
    retry=retry_if_exception_type(SECRetryable),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
)
def get_json(url: str) -> Any:
    """GET a SEC JSON endpoint, throttled and retried. Returns parsed JSON."""
    _throttle()
    resp = _client.get(url)
    if resp.status_code == 429 or resp.status_code >= 500:
        raise SECRetryable(f"{resp.status_code} for {url}")
    resp.raise_for_status()
    return resp.json()
