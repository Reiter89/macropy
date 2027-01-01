"""Provider database backup integrity and retention contracts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from macropy.app.backups import create_backup, list_backups, validate_database
from macropy.data.storage.series_store import ProviderIndicatorStore


def _create_imf_database(home: Path) -> tuple[ProviderIndicatorStore, Path]:
    store = ProviderIndicatorStore(home)
    panel = pd.DataFrame(
        {
            "REF_AREA": ["US"],
            "TIME_PERIOD": [pd.Period("2024Q1", freq="Q")],
            "GDP_REAL": [100.0],
        }
    )
    database = store.save_source(
        panel,
        source_name="IMF_Q",
        ref_areas=["US"],
        concepts=["GDP_REAL"],
        frequency="Q",
    )
    return store, database


def test_create_backup_is_valid_and_retains_a_point_in_time_copy(tmp_path) -> None:
    _, database = _create_imf_database(tmp_path)

    backup = create_backup(database)
    validate_database(backup, "IMF")

    with sqlite3.connect(backup) as connection:
        values = connection.execute(
            "SELECT ref_area, time_period, value FROM indicator_series"
        ).fetchall()
    assert values == [("US", "2024Q1", 100.0)]


def test_backup_retention_keeps_at_most_requested_count(tmp_path) -> None:
    _, database = _create_imf_database(tmp_path)

    for _ in range(5):
        create_backup(database, keep=2)

    assert len(list_backups(database, keep=10)) == 2
    assert len(list((database.parent / "backups").glob("*.db"))) == 2


def test_backup_validation_rejects_a_different_provider(tmp_path) -> None:
    _, database = _create_imf_database(tmp_path)

    with pytest.raises(sqlite3.DatabaseError, match="only OECD series"):
        validate_database(database, "OECD")


def test_create_backup_rejects_non_sqlite_source(tmp_path) -> None:
    database = tmp_path / "not-a-database.db"
    database.write_text("not a sqlite database", encoding="utf-8")

    with pytest.raises(sqlite3.DatabaseError):
        create_backup(database)
