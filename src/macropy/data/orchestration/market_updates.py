"""User-triggered market benchmark updates and persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

from macropy.config.data.fetchers.yahoo.config_yahoo_market import (
    MARKET_SERIES,
    MarketSeriesSpec,
)
from macropy.data.fetchers.yahoo.fetcher_yahoo_market import YahooMarketFetcher
from macropy.data.storage.market_cache import MarketPriceCache
from macropy.data.storage.market_store import MarketPriceStore

__all__ = ["MarketUpdateResult", "update_market_series"]


@dataclass(frozen=True)
class MarketUpdateResult:
    """Summary of one benchmark update."""

    symbol: str
    state: str
    rows: int = 0
    cache_hit: bool = False
    start_date: str = ""
    end_date: str = ""
    message: str = ""


def update_market_series(
    symbol: str,
    start_date: str,
    store: MarketPriceStore,
    cache: MarketPriceCache,
    fetcher: YahooMarketFetcher,
    *,
    force_refresh: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> MarketUpdateResult:
    """Refresh a selected benchmark and upsert its daily observations."""
    spec = _series_spec(symbol)
    today = date.today().isoformat()
    selected_start = date.fromisoformat(start_date).isoformat()
    existing_latest = store.latest_date(spec.provider_symbol)
    request_start = selected_start
    if existing_latest and not force_refresh:
        refresh_start = (
            date.fromisoformat(existing_latest) - timedelta(days=7)
        ).isoformat()
        request_start = max(selected_start, refresh_start)
    if progress_callback:
        action = (
            "refetching full history" if force_refresh else "updating recent history"
        )
        progress_callback(f"Yahoo Finance · {spec.provider_symbol} · {action}")

    panel = (
        None
        if force_refresh
        else cache.load(spec.provider_symbol, request_start, today)
    )
    cache_hit = panel is not None
    if panel is None:
        panel = fetcher.fetch(
            spec.provider_symbol,
            request_start,
            today,
            force_refresh=force_refresh,
        )
        cache.save(spec.provider_symbol, request_start, today, panel)
    if panel.empty:
        return MarketUpdateResult(
            spec.provider_symbol,
            "no_data",
            cache_hit=cache_hit,
            start_date=request_start,
            end_date=today,
            message="Yahoo Finance returned no observations for the requested range.",
        )
    rows = store.save(panel, spec)
    if progress_callback:
        progress_callback(
            f"Yahoo Finance · {spec.provider_symbol} · stored {rows:,} daily rows"
        )
    return MarketUpdateResult(
        spec.provider_symbol,
        "updated",
        rows=rows,
        cache_hit=cache_hit,
        start_date=request_start,
        end_date=today,
        message=(
            "Loaded the matching 12-hour response cache and upserted it."
            if cache_hit
            else "Fetched and upserted daily provider closing prices."
        ),
    )


def _series_spec(symbol: str) -> MarketSeriesSpec:
    for spec in MARKET_SERIES:
        if spec.provider_symbol.upper() == symbol.strip().upper():
            return spec
    raise ValueError(f"Unknown configured market series: {symbol}")
