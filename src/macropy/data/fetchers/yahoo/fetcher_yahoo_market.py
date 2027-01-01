"""Daily adjusted market prices from Yahoo Finance."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from macropy.data.mapping.yahoo.mapper_yahoo_market import map_yahoo_market_prices

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["YahooMarketFetcher"]

logger = logging.getLogger(__name__)


class YahooMarketFetcher:
    """Fetch adjusted daily prices with FinancePy benchmark cache semantics."""

    CACHE_TTL_SECONDS = 12 * 60 * 60
    CACHE_SIZE = 128
    REQUEST_DELAY_SECONDS = 5.0
    _request_lock = threading.Lock()
    _last_request_time = 0.0

    def __init__(
        self,
        *,
        history_loader: Callable[..., pd.DataFrame] | None = None,
        cache_dir: Path | None = None,
    ):
        self._history_loader = history_loader
        self._cache_dir = cache_dir
        self._cache: OrderedDict[tuple[str, str, str], tuple[float, pd.DataFrame]] = (
            OrderedDict()
        )

    def fetch(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        *,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return normalized daily prices, using a fresh exact-range cache hit."""
        normalized_symbol = symbol.strip().upper()
        start = date.fromisoformat(start_date).isoformat()
        end = date.fromisoformat(end_date).isoformat()
        if not normalized_symbol:
            raise ValueError("Market symbol must not be empty.")
        if start > end:
            raise ValueError("Market start date must not be after end date.")
        cache_key = (normalized_symbol, start, end)
        cached = self._cache.get(cache_key)
        now = time.monotonic()
        if (
            not force_refresh
            and cached is not None
            and now - cached[0] < self.CACHE_TTL_SECONDS
        ):
            self._cache.move_to_end(cache_key)
            return cached[1].copy()

        raw = self._load_history(normalized_symbol, start, end)
        frame = map_yahoo_market_prices(raw, normalized_symbol)
        if not frame.empty:
            self._cache[cache_key] = (time.monotonic(), frame.copy())
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.CACHE_SIZE:
                self._cache.popitem(last=False)
        return frame

    def _load_history(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        provider_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
        if self._history_loader is not None:
            return self._history_loader(
                symbol, start=start, end=provider_end, auto_adjust=True, prepost=True
            )
        try:
            import yfinance as yf  # type: ignore[import-untyped]
        except ImportError as error:
            raise RuntimeError(
                "Market data fetching requires yfinance. Install MacroPy's "
                "market-data dependency to enable Yahoo Finance updates."
            ) from error
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            yf.set_tz_cache_location(str(self._cache_dir))
        with self._request_lock:
            wait = self.REQUEST_DELAY_SECONDS - (
                time.monotonic() - type(self)._last_request_time
            )
            if wait > 0:
                time.sleep(wait)
            type(self)._last_request_time = time.monotonic()
        return yf.Ticker(symbol).history(
            start=start,
            end=provider_end,
            auto_adjust=True,
            prepost=True,
        )
