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
from typing import Mapping, Sequence

import pandas as pd

from macropy.app.storage import get_storage_paths
from macropy.data.storage.cache_keys import source_cache_key
from macropy.data.storage.series_store import ProviderIndicatorStore

__all__ = ["ProviderPanelCache"]

CACHE_TTL_SECONDS = 12 * 60 * 60
# Version 3 invalidates checks made before IMF annual startPeriod was forwarded
# to SDMX. The next update refetches each selected provider/frequency once.
COVERAGE_CHECKS_VERSION = 3


class ProviderPanelCache:
    """Persist request-keyed provider responses separately from series databases.

    This store contains provider responses only. Indicator-series persistence
    is handled separately by :class:`ProviderIndicatorStore`.
    """

    def __init__(self, home_root: Path | None = None) -> None:
        self._paths = get_storage_paths(home_root)
        self._series = ProviderIndicatorStore(home_root, read_only=True)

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
        provenance: Sequence[Mapping[str, object]] = (),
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
            "provenance": [dict(item) for item in provenance],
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
                json.dump(payload, handle, ensure_ascii=False, default=str)
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary_name).replace(path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        self.rebuild_history(source_name)
        return path

    def source_provenance(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        frequency: str | None = None,
    ) -> list[dict[str, object]]:
        """Return successful request provenance saved with a provider panel."""
        path = self._cache_path(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        if not path.is_file():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload.get("provenance", [])
        except (OSError, TypeError, json.JSONDecodeError):
            return []
        return [dict(item) for item in rows if isinstance(item, dict)]

    def coverage_checks(
        self,
        source_name: str,
        frequency: str,
        concepts: Sequence[str],
        ref_areas: Sequence[str],
    ) -> dict[tuple[str, str], list[tuple[str, str, str]]]:
        """Return persisted successful-check ranges by concept and area."""
        path = self._coverage_path(source_name)
        if not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = self._read_coverage_records(payload)
        except (OSError, TypeError, json.JSONDecodeError):
            return {}
        selected_concepts = {str(value) for value in concepts}
        selected_areas = {str(value) for value in ref_areas}
        result: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
        for record in records:
            if not isinstance(record, dict):
                continue
            if (
                record.get("source_name") != source_name
                or str(record.get("frequency", "")).upper() != frequency.upper()
            ):
                continue
            concept = str(record.get("concept", ""))
            area = str(record.get("ref_area", ""))
            start = str(record.get("start_period", ""))
            end = str(record.get("end_period", ""))
            checked_at = str(record.get("checked_at", ""))
            if (
                concept in selected_concepts
                and area in selected_areas
                and start
                and end
                and checked_at
            ):
                result.setdefault((concept, area), []).append((start, end, checked_at))
        return result

    def record_coverage_checks(
        self,
        source_name: str,
        frequency: str,
        concepts: Sequence[str],
        ref_areas: Sequence[str],
        start_period: str,
        end_period: str | None,
        provenance: Sequence[Mapping[str, object]],
    ) -> int:
        """Persist intervals confirmed by successful provider requests."""
        if not provenance:
            return 0
        selected_concepts = {str(value) for value in concepts}
        selected_areas = {str(value) for value in ref_areas}
        checked_at = datetime.now(timezone.utc).isoformat()
        normalized_end = end_period or self._current_period(frequency)
        path = self._coverage_path(source_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload = (
                json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            )
            records = self._read_coverage_records(payload)
        except (OSError, TypeError, json.JSONDecodeError):
            records = []
        checks = {
            (
                str(item.get("source_name", "")),
                str(item.get("frequency", "")).upper(),
                str(item.get("concept", "")),
                str(item.get("ref_area", "")),
                str(item.get("start_period", "")),
                str(item.get("end_period", "")),
            ): item
            for item in records
            if isinstance(item, dict)
        }
        new_count = 0
        for item in provenance:
            if str(item.get("status", "")).lower() == "error":
                continue
            raw_concepts = item.get("concepts")
            raw_areas = item.get("areas")
            if not isinstance(raw_concepts, (list, tuple)) or not isinstance(
                raw_areas, (list, tuple)
            ):
                continue
            checked_concepts = {str(value) for value in raw_concepts}
            checked_areas = {str(value) for value in raw_areas}
            for concept in checked_concepts.intersection(selected_concepts):
                for area in checked_areas.intersection(selected_areas):
                    key = (
                        source_name,
                        frequency.upper(),
                        concept,
                        area,
                        str(start_period),
                        normalized_end,
                    )
                    if key not in checks:
                        new_count += 1
                    checks[key] = {
                        "source_name": source_name,
                        "frequency": frequency.upper(),
                        "concept": concept,
                        "ref_area": area,
                        "start_period": str(start_period),
                        "end_period": normalized_end,
                        "checked_at": checked_at,
                    }
        output = {
            "provider": self._normalise_provider(source_name),
            "schema_version": COVERAGE_CHECKS_VERSION,
            "checks": list(checks.values()),
        }
        fd, temporary_name = tempfile.mkstemp(
            prefix="coverage_checks_", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(output, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary_name).replace(path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return new_count

    def clear_coverage_checks(
        self,
        source_name: str,
        frequency: str,
        concepts: Sequence[str] | None = None,
        ref_areas: Sequence[str] | None = None,
    ) -> int:
        """Forget matching checked ranges while keeping observations and responses."""
        path = self._coverage_path(source_name)
        if not path.is_file():
            return 0
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = self._read_coverage_records(payload)
        except (OSError, TypeError, json.JSONDecodeError):
            return 0

        selected_frequency = frequency.upper()
        selected_concepts = set(concepts) if concepts is not None else None
        selected_areas = set(ref_areas) if ref_areas is not None else None
        retained = [
            record
            for record in records
            if not (
                isinstance(record, dict)
                and record.get("source_name") == source_name
                and str(record.get("frequency", "")).upper() == selected_frequency
                and (
                    selected_concepts is None
                    or str(record.get("concept", "")) in selected_concepts
                )
                and (
                    selected_areas is None
                    or str(record.get("ref_area", "")) in selected_areas
                )
            )
        ]
        removed = len(records) - len(retained)
        if not removed:
            return 0

        output = {
            "provider": self._normalise_provider(source_name),
            "schema_version": COVERAGE_CHECKS_VERSION,
            "checks": retained,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix="coverage_checks_", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(output, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            Path(temporary_name).replace(path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return removed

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
                        "provenance": payload.get("provenance", []),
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

    def _coverage_path(self, source_name: str) -> Path:
        return self._provider_cache_folder(source_name) / "coverage_checks.json"

    @staticmethod
    def _read_coverage_records(payload: Mapping[str, object]) -> list[object]:
        """Read current records and retain safe legacy non-quarterly checks."""
        records = payload.get("checks", [])
        if not isinstance(records, list):
            return []
        if payload.get("schema_version") == COVERAGE_CHECKS_VERSION:
            return records
        if payload.get("schema_version") is not None:
            return []
        # Older IMF quarterly provenance omitted explicit concept/area lists;
        # those checks could overstate coverage. OECD provenance included both.
        return [
            record
            for record in records
            if not isinstance(record, dict)
            or record.get("source_name") != "IMF_QUARTERLY"
        ]

    @staticmethod
    def _current_period(frequency: str) -> str:
        code = "Y-DEC" if frequency.upper() == "A" else "Q-DEC"
        return str(pd.Period.now(code))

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
