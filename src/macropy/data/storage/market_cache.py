"""Persistent 12-hour response cache for market-price panels."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd

from macropy.app.storage import get_storage_paths
from macropy.data.fetchers.yahoo.fetcher_yahoo_market import YahooMarketFetcher

__all__ = ["MarketPriceCache"]


class MarketPriceCache:
    """Cache exact symbol/date-range responses on disk with a 12-hour TTL."""

    TTL_SECONDS = YahooMarketFetcher.CACHE_TTL_SECONDS
    CACHE_SIZE = YahooMarketFetcher.CACHE_SIZE

    def __init__(self, home_root: Path | None = None) -> None:
        paths = get_storage_paths(home_root)
        self._path = paths["market_cache"] / "benchmark_responses.json"

    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame | None:
        key = self._key(symbol, start, end)
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return None
            entry = payload.get(key)
            if not isinstance(entry, dict):
                return None
            fetched_at = datetime.fromisoformat(str(entry["fetched_at"]))
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
            if age < 0 or age >= self.TTL_SECONDS:
                return None
            panel = pd.read_json(StringIO(str(entry["panel_json"])), orient="table")
            if "adjusted_close" in panel and "close" not in panel:
                panel = panel.rename(columns={"adjusted_close": "close"})
            return panel
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def save(self, symbol: str, start: str, end: str, panel: pd.DataFrame) -> None:
        """Atomically persist a successful, nonempty provider response."""
        if panel.empty:
            return
        payload: dict[str, object] = {}
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, json.JSONDecodeError):
            pass
        payload[self._key(symbol, start, end)] = {
            "symbol": symbol,
            "start": start,
            "end": end,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "panel_json": panel.to_json(orient="table", date_format="iso"),
        }
        if len(payload) > self.CACHE_SIZE:
            newest = sorted(
                payload.items(),
                key=lambda item: (
                    str(item[1].get("fetched_at", ""))
                    if isinstance(item[1], dict)
                    else ""
                ),
                reverse=True,
            )[: self.CACHE_SIZE]
            payload = dict(newest)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix="benchmark_", suffix=".tmp", dir=self._path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary_name).replace(self._path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    @staticmethod
    def _key(symbol: str, start: str, end: str) -> str:
        return f"{symbol.strip().upper()}|{start}|{end}"
