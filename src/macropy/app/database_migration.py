"""Explicit migration from the first MacroPy panel-cache database layout."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from macropy.app.backups import create_backup, validate_database
from macropy.data.storage.series_store import ProviderIndicatorStore
from macropy.data.storage.sqlite_cache import ProviderPanelCache

__all__ = ["is_legacy_panel_database", "migrate_legacy_panel_database"]


def is_legacy_panel_database(database: Path) -> bool:
    if not database.is_file():
        return False
    try:
        with closing(sqlite3.connect(database)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        return "panel_cache" in tables and "indicator_series" not in tables
    except sqlite3.Error:
        return False


def migrate_legacy_panel_database(
    provider: str,
    cache: ProviderPanelCache,
    database: Path,
) -> Path:
    """Back up and migrate old cached panels into the response cache and series DB."""
    if not is_legacy_panel_database(database):
        raise ValueError(f"Not a legacy provider panel database: {database}")
    with closing(sqlite3.connect(database)) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise sqlite3.DatabaseError(f"SQLite integrity check failed: {integrity}")
        rows = connection.execute(
            "SELECT source_name, request_json, panel_json FROM panel_cache "
            "ORDER BY fetched_at"
        ).fetchall()
    if not rows:
        raise ValueError("The legacy database contains no cached provider panels.")

    staging_root = Path(
        tempfile.mkdtemp(prefix="macropy-db-migration-", dir=database.parent)
    )
    try:
        staged_cache = ProviderPanelCache(staging_root)
        staged_series = ProviderIndicatorStore(staging_root)
        for source_name, request_json, panel_json in rows:
            request = json.loads(request_json)
            frequency = request.get("frequency") or (
                "Q" if source_name.upper().endswith("QUARTERLY") else "A"
            )
            panel = pd.read_json(panel_json, orient="table")
            if frequency.upper() == "Q" and "TIME_PERIOD" in panel:
                panel["TIME_PERIOD"] = pd.PeriodIndex(
                    panel["TIME_PERIOD"].astype(str), freq="Q"
                )
            request_args = dict(
                source_name=source_name,
                ref_areas=request["areas"],
                concepts=request["concepts"],
                start_period=request.get("start_period"),
                end_period=request.get("end_period"),
                frequency=frequency,
            )
            staged_cache.save_source(panel, **request_args)
            staged_series.save_source(panel, **request_args)

        staged_paths = staged_cache._paths
        staged_database = staged_paths[f"{provider}_database"]
        validate_database(staged_database, provider)
        # Preserve the old file as a FinancePy-style timestamped backup before
        # replacing it with the staged indicator-series database.
        created_backup = create_backup(database)
        source_cache = staged_paths["provider_cache"] / provider
        target_cache = cache._paths["provider_cache"] / provider
        if source_cache.is_dir():
            target_cache.mkdir(parents=True, exist_ok=True)
            for item in source_cache.iterdir():
                shutil.copy2(item, target_cache / item.name)
        staged_history = staged_database.with_name(f"{provider}_history.json")
        if staged_history.is_file():
            target_history = database.with_name(f"{provider}_history.json")
            target_history.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged_history, target_history)
        database.replace(staged_database)
        return created_backup
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
