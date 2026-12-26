"""SQLite-backed persistent source-panel cache for the local application."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Sequence

import pandas as pd

from macropy.data.cache_keys import source_cache_key
from macropy.storage import get_storage_paths

__all__ = ["ProviderPanelCache"]

_SOURCE_PROVIDER = {
    "IMF": "imf",
    "IMF_QUARTERLY": "imf",
    "BIS": "bis",
    "OECD": "oecd",
}
CACHE_TTL_SECONDS = 12 * 60 * 60


class ProviderPanelCache:
    """Store request-keyed tidy panels in provider-specific SQLite databases.

    Database and companion history files are created only after a non-empty
    panel is successfully saved. The app reads and writes SQLite only.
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
        database, key = self._database_and_key(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        if not database.is_file():
            return False
        with closing(sqlite3.connect(database)) as connection:
            table_exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='panel_cache'"
            ).fetchone()
            row = (
                connection.execute(
                    "SELECT fetched_at FROM panel_cache WHERE cache_key = ?", (key,)
                ).fetchone()
                if table_exists
                else None
            )
        if row is None:
            return False
        try:
            fetched_at = datetime.fromisoformat(row[0])
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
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
        database, key = self._database_and_key(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        row = None
        if database.is_file():
            with closing(sqlite3.connect(database)) as connection:
                table_exists = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='panel_cache'"
                ).fetchone()
                if table_exists:
                    row = connection.execute(
                        "SELECT panel_json FROM panel_cache WHERE cache_key = ?",
                        (key,),
                    ).fetchone()
        if row is None:
            raise FileNotFoundError(f"No SQLite cache entry found for {source_name}.")
        panel = pd.read_json(StringIO(row[0]), orient="table")
        if frequency == "Q" and "TIME_PERIOD" in panel:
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
            raise ValueError("Refusing to persist an empty provider panel.")
        database, key = self._database_and_key(
            source_name, ref_areas, concepts, start_period, end_period, frequency
        )
        database.parent.mkdir(parents=True, exist_ok=True)
        panel_json = panel.to_json(
            orient="table", date_format="iso", default_handler=str
        )
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        request = {
            "source": source_name,
            "areas": sorted(str(area).upper() for area in ref_areas),
            "concepts": sorted(str(concept).upper() for concept in concepts),
            "start_period": start_period,
            "end_period": end_period,
            "frequency": frequency,
        }
        with closing(sqlite3.connect(database)) as connection:
            existing_tables = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if existing_tables and not any(
                row[0] == "panel_cache" for row in existing_tables
            ):
                raise sqlite3.DatabaseError(
                    f"Refusing to write into unrecognized provider database: {database}"
                )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS panel_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_name TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    panel_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                )"""
            )
            existing = connection.execute(
                "SELECT 1 FROM panel_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if existing and not overwrite:
                raise FileExistsError(f"SQLite cache entry already exists: {key}")
            if existing:
                from macropy.app.backups import create_backup

                create_backup(database)
            connection.execute(
                """INSERT INTO panel_cache
                   (cache_key, source_name, request_json, panel_json, fetched_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(cache_key) DO UPDATE SET
                     source_name=excluded.source_name,
                     request_json=excluded.request_json,
                     panel_json=excluded.panel_json,
                     fetched_at=excluded.fetched_at""",
                (key, source_name, json.dumps(request), panel_json, fetched_at),
            )
            connection.commit()
        self.rebuild_history(source_name)
        return database

    def entries(self, provider: str) -> list[dict[str, object]]:
        database = self._provider_database(provider)
        if not database.is_file():
            return []
        with closing(sqlite3.connect(database)) as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='panel_cache'"
            ).fetchone():
                return []
            rows = connection.execute(
                "SELECT cache_key, source_name, request_json, fetched_at "
                "FROM panel_cache ORDER BY fetched_at DESC"
            ).fetchall()
        return [
            {
                "cache_key": key,
                "source": source,
                "request": json.loads(request_json),
                "fetched_at": fetched_at,
            }
            for key, source, request_json, fetched_at in rows
        ]

    def rebuild_history(self, provider: str) -> Path:
        """Rebuild the provider's companion history JSON from SQLite entries."""
        provider = self._normalise_provider(provider)
        database = self._provider_database(provider)
        entries = self.entries(provider)
        companion = database.with_name(f"{provider}_history.json")
        companion.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f"{provider}_history_", suffix=".tmp", dir=companion.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"provider": provider, "entries": entries}, handle, indent=2)
                handle.flush()
            Path(temporary_name).replace(companion)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return companion

    def _database_and_key(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None,
        end_period: str | None,
        frequency: str | None,
    ) -> tuple[Path, str]:
        provider = self._normalise_provider(source_name)
        key = source_cache_key(
            source_name,
            ref_areas,
            concepts,
            start_period,
            end_period,
            frequency,
        )
        return self._provider_database(provider), key

    def _provider_database(self, provider: str) -> Path:
        name = self._normalise_provider(provider)
        return self._paths[f"{name}_database"]

    @staticmethod
    def _normalise_provider(source_name: str) -> str:
        upper_name = source_name.upper()
        if upper_name.startswith("IMF"):
            return "imf"
        if upper_name.startswith("BIS"):
            return "bis"
        if upper_name.startswith("OECD"):
            return "oecd"
        if source_name.lower() in {"imf", "bis", "oecd"}:
            return source_name.lower()
        raise ValueError(f"Unsupported MacroPy data source: {source_name}")
