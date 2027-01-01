"""Atomic provider database installation and backup restoration tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from macropy.app.backups import (
    create_backup,
    install_indicator_database,
    list_backups,
    restore_backup,
    validate_database,
)
from macropy.data.storage.series_store import ProviderIndicatorStore


def _save_database(home: Path, value: float) -> Path:
    store = ProviderIndicatorStore(home)
    panel = pd.DataFrame(
        {
            "REF_AREA": ["US"],
            "TIME_PERIOD": [pd.Period("2024Q1", freq="Q")],
            "GDP_REAL": [value],
        }
    )
    return store.save_source(
        panel,
        source_name="IMF_Q",
        ref_areas=["US"],
        concepts=["GDP_REAL"],
        frequency="Q",
    )


def _database_value(database: Path) -> float:
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT value FROM indicator_series WHERE concept='GDP_REAL'"
        ).fetchone()
    assert row is not None
    return float(row[0])


def test_install_indicator_database_installs_a_valid_copy(tmp_path) -> None:
    source = _save_database(tmp_path / "source", 100.0)
    destination = (
        tmp_path / "installed" / "data" / "databases" / "imf" / "imf_history.db"
    )

    installed = install_indicator_database(source, destination, "IMF")

    assert installed == destination
    assert source.is_file()
    validate_database(installed, "IMF")
    assert _database_value(installed) == 100.0


def test_install_rejects_invalid_source_without_creating_destination(tmp_path) -> None:
    source = tmp_path / "invalid.db"
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE legacy_panel (value REAL)")
    destination = (
        tmp_path / "installed" / "data" / "databases" / "imf" / "imf_history.db"
    )

    with pytest.raises(sqlite3.DatabaseError):
        install_indicator_database(source, destination, "IMF")

    assert not destination.exists()


def test_installing_over_existing_database_backs_up_old_contents(tmp_path) -> None:
    source = _save_database(tmp_path / "source", 110.0)
    destination = _save_database(tmp_path / "destination", 100.0)

    installed = install_indicator_database(source, destination, "IMF")

    assert _database_value(installed) == 110.0
    backups = list_backups(destination, keep=10)
    assert len(backups) == 1
    validate_database(backups[0], "IMF")
    assert _database_value(backups[0]) == 100.0


def test_restore_backup_installs_backup_at_missing_destination(tmp_path) -> None:
    source = _save_database(tmp_path / "source", 100.0)
    backup = create_backup(source)
    destination = (
        tmp_path / "restored" / "data" / "databases" / "imf" / "imf_history.db"
    )

    restored = restore_backup(backup, destination)

    assert restored == destination
    validate_database(restored, "IMF")
    assert _database_value(restored) == 100.0


def test_restore_backup_refuses_to_overwrite_existing_database(tmp_path) -> None:
    backup = create_backup(_save_database(tmp_path / "source", 100.0))
    destination = _save_database(tmp_path / "destination", 110.0)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        restore_backup(backup, destination)

    assert _database_value(destination) == 110.0
