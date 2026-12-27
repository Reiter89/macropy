"""Separate persistent cache for fetched provider responses.

The cache is stored under ``data/cache``. Provider database files contain
normalized indicator observations only; this cache keeps fetched panel payloads
so an explicit update can avoid unnecessary provider requests.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Sequence

import pandas as pd

from macropy.app.storage import get_storage_paths
from macropy.data.storage.cache_keys import source_cache_key

__all__ = ["ProviderPanelCache"]

CACHE_TTL_SECONDS = 12 * 60 * 60


class ProviderPanelCache:
    """Persist request-keyed provider responses separately from series databases.

    This store contains provider responses only. Indicator-series persistence
    is handled separately by :class:`ProviderIndicatorStore`.
    """

    def __init__(self, home_root: Path | None = None) -> None:
        self._paths = get_storage_paths(home_root)

    def exists_source(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        frequency: str | None = None,
    ) -> bool:
        args = (source_name, ref_areas, concepts, start_period, end_period, frequency)
        path = self._cache_path(*args)
        if not path.is_file():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(payload["fetched_at"])
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return False
        age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
        return 0 <= age < CACHE_TTL_SECONDS

    def load_source(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        path = self._cache_path(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        if not path.is_file():
            raise FileNotFoundError(f"No cached response found for {source_name}.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        panel = pd.read_json(StringIO(payload["panel_json"]), orient="table")
        if frequency and frequency.upper() == "Q" and "TIME_PERIOD" in panel:
            panel["TIME_PERIOD"] = pd.PeriodIndex(
                panel["TIME_PERIOD"].astype(str), freq="Q"
            )
        return panel

    def save_source(
        self,
        panel: pd.DataFrame,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        frequency: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        if panel.empty:
            raise ValueError("Refusing to cache an empty provider panel.")
        path = self._cache_path(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        if path.exists() and not overwrite:
            raise FileExistsError(f"Cached provider response already exists: {path}")
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = {
            "cache_key": source_cache_key(
                source_name, ref_areas, concepts, start_period, end_period, frequency
            ),
            "source": source_name,
            "areas": sorted(str(area).upper() for area in ref_areas),
            "concepts": sorted(str(concept).upper() for concept in concepts),
            "start_period": start_period,
            "end_period": end_period,
            "frequency": frequency,
            "fetched_at": fetched_at,
            "panel_json": panel.to_json(
                orient="table", date_format="iso", default_handler=str
            ),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f"{path.stem}_", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary_name).replace(path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        self.rebuild_history(source_name)
        return path

    def entries(self, provider: str) -> list[dict[str, object]]:
        folder = self._provider_cache_folder(provider)
        if not folder.is_dir():
            return []
        entries = []
        for path in folder.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "cache_key": payload["cache_key"],
                        "source": payload["source"],
                        "request": {
                            "areas": payload["areas"],
                            "concepts": payload["concepts"],
                            "start_period": payload["start_period"],
                            "end_period": payload["end_period"],
                            "frequency": payload["frequency"],
                        },
                        "fetched_at": payload["fetched_at"],
                    }
                )
            except (OSError, KeyError, TypeError, json.JSONDecodeError):
                continue
        return sorted(entries, key=lambda item: str(item["fetched_at"]), reverse=True)

    def clear_provider(self, provider: str) -> int:
        """Remove cached provider responses after a database replacement."""
        folder = self._provider_cache_folder(provider)
        removed = 0
        if folder.is_dir():
            for path in folder.glob("*.json"):
                path.unlink()
                removed += 1
        return removed

    def rebuild_history(self, provider: str) -> Path:
        provider = self._normalise_provider(provider)
        database = self._paths[f"{provider}_database"]
        companion = database.with_name(f"{provider}_history.json")
        companion.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f"{provider}_history_", suffix=".tmp", dir=companion.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "provider": provider,
                        "indicator_series": self._series.entries(provider),
                        "response_cache": self.entries(provider),
                    },
                    handle,
                    indent=2,
                    ensure_ascii=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary_name).replace(companion)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return companion

    def _cache_path(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None,
        end_period: str | None,
        frequency: str | None,
    ) -> Path:
        provider = self._normalise_provider(source_name)
        key = source_cache_key(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        return self._provider_cache_folder(provider) / f"{key}.json"

    def _provider_cache_folder(self, provider: str) -> Path:
        return self._paths["provider_cache"] / self._normalise_provider(provider)

    @staticmethod
    def _normalise_provider(source_name: str) -> str:
        upper_name = source_name.upper()
        for provider in ("IMF", "BIS", "OECD"):
            if upper_name.startswith(provider):
                return provider.lower()
        if source_name.lower() in {"imf", "bis", "oecd"}:
            return source_name.lower()
        raise ValueError(f"Unsupported MacroPy data source: {source_name}")
