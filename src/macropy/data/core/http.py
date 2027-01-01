"""Shared request pacing and retry handling for public data providers."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests

__all__ = ["rate_limited_get"]

logger = logging.getLogger(__name__)
_PROVIDER_LOCKS: dict[str, threading.Lock] = {}
_PROVIDER_LAST_REQUEST: dict[str, float] = {}
_PROVIDER_NOT_BEFORE: dict[str, float] = {}
_STATE_LOCK = threading.Lock()
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _provider_lock(provider: str) -> threading.Lock:
    key = provider.strip().lower()
    with _STATE_LOCK:
        return _PROVIDER_LOCKS.setdefault(key, threading.Lock())


def _retry_after_seconds(response: requests.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def rate_limited_get(
    session: Any,
    provider: str,
    url: str,
    *,
    min_interval: float = 5.0,
    retries: int = 3,
    backoff_base: float = 1.0,
    logger_override: logging.Logger | None = None,
    **kwargs: Any,
) -> requests.Response:
    """GET with process-wide provider pacing and bounded transient retries.

    Calls for one provider are serialized across fetcher instances. Every
    attempt observes the minimum interval. HTTP 429/5xx responses and request
    exceptions are retried with exponential backoff; ``Retry-After`` is
    honored when supplied by the provider.
    """
    log = logger_override or logger
    provider_key = provider.strip().lower()
    lock = _provider_lock(provider_key)
    attempts = max(0, int(retries)) + 1
    interval = max(0.0, float(min_interval))
    last_error: requests.RequestException | None = None

    for attempt in range(attempts):
        with lock:
            now = time.monotonic()
            previous = _PROVIDER_LAST_REQUEST.get(provider_key, 0.0)
            pace_pause = interval - (now - previous)
            cooldown_pause = _PROVIDER_NOT_BEFORE.get(provider_key, 0.0) - now
            pause = max(pace_pause, cooldown_pause)
            if pause > 0:
                log.debug("%s request pacing: waiting %.2f seconds", provider, pause)
                time.sleep(pause)
            _PROVIDER_LAST_REQUEST[provider_key] = time.monotonic()
            try:
                response = session.get(url, **kwargs)
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    raise
                pause = backoff_base * (2**attempt)
                log.warning(
                    "%s request failed (%s); retrying in %.1f seconds (%d/%d)",
                    provider,
                    type(exc).__name__,
                    pause,
                    attempt + 1,
                    attempts - 1,
                )
            else:
                retry_after = (
                    _retry_after_seconds(response)
                    if response.status_code == 429
                    else None
                )
                if response.status_code == 429:
                    cooldown = max(
                        retry_after or 0.0,
                        backoff_base * (2**attempt),
                    )
                    _PROVIDER_NOT_BEFORE[provider_key] = max(
                        _PROVIDER_NOT_BEFORE.get(provider_key, 0.0),
                        time.monotonic() + cooldown,
                    )
                if (
                    response.status_code not in _RETRYABLE_STATUS
                    or attempt + 1 >= attempts
                ):
                    return response
                pause = max(retry_after or 0.0, backoff_base * (2**attempt))
                log.warning(
                    "%s returned HTTP %d; retrying in %.1f seconds (%d/%d)",
                    provider,
                    response.status_code,
                    pause,
                    attempt + 1,
                    attempts - 1,
                )

        if pause > 0:
            time.sleep(pause)

    if last_error is not None:
        raise last_error
    raise RuntimeError("Request retry loop ended without a response.")
