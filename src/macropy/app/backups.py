"""Validated SQLite backup, restore, and retention helpers."""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

__all__ = [
    "create_backup",
    "install_indicator_database",
    "list_backups",
    "restore_backup",
    "validate_database",
]


def validate_database(path: Path, provider: str | None = None) -> None:
    """Raise when a provider indicator database is missing or invalid."""
    if not path.is_file():
        raise FileNotFoundError(f"Provider database not found: {path}")
    with closing(
        sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    ) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise sqlite3.DatabaseError(f"SQLite integrity check failed: {integrity}")
        columns = {
            row[1]
            for row in connection.execute('PRAGMA table_info("indicator_series")')
        }
        required = {
            "source_name",
            "frequency",
            "concept",
            "ref_area",
            "time_period",
            "value",
            "is_forecast",
            "fetched_at",
        }
        missing = required - columns
        if missing:
            raise sqlite3.DatabaseError(
                "Expected indicator_series table with columns: "
                + ", ".join(sorted(missing))
            )
        count = connection.execute("SELECT COUNT(*) FROM indicator_series").fetchone()[
            0
        ]
        if not count:
            raise sqlite3.DatabaseError("Indicator database contains no observations.")
        if provider:
            expected = provider.strip().upper()
            wrong_sources = [
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT source_name FROM indicator_series"
                )
                if not str(row[0]).upper().startswith(expected)
            ]
            if wrong_sources:
                raise sqlite3.DatabaseError(
                    f"Database does not contain only {expected} series: "
                    + ", ".join(wrong_sources)
                )


def list_backups(database: Path, keep: int = 3) -> list[Path]:
    """Return newest backups for one provider database."""
    folder = database.parent / "backups"
    return sorted(
        folder.glob(f"{database.stem}_backup_*.db"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:keep]


def create_backup(database: Path, keep: int = 3) -> Path:
    """Create a point-in-time file backup and retain at most ``keep`` copies."""
    if not database.is_file():
        raise FileNotFoundError(f"Backup source not found: {database}")
    folder = database.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = folder / f"{database.stem}_backup_{stamp}{database.suffix}"
    if database.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        with closing(
            sqlite3.connect(f"file:{database.resolve().as_posix()}?mode=ro", uri=True)
        ) as source:
            integrity = source.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise sqlite3.DatabaseError(
                    f"SQLite integrity check failed: {integrity}"
                )
            with closing(sqlite3.connect(target)) as destination:
                source.backup(destination)
                destination.commit()
    else:
        shutil.copy2(database, target)
    backups = sorted(
        folder.glob(f"{database.stem}_backup_*{database.suffix}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for stale in backups[keep:]:
        stale.unlink()
    return target


def restore_backup(backup: Path, destination: Path) -> Path:
    """Restore a valid current or legacy provider database when destination is missing."""
    provider = destination.parent.name
    provider = provider if provider in {"imf", "bis", "oecd"} else None
    _validate_restorable_database(backup, provider)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing database: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f"{destination.stem}_restore_", suffix=".db", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(
            sqlite3.connect(f"file:{backup.resolve().as_posix()}?mode=ro", uri=True)
        ) as source:
            with closing(sqlite3.connect(temporary)) as target:
                source.backup(target)
                target.commit()
        _validate_restorable_database(temporary, provider)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def install_indicator_database(source: Path, destination: Path, provider: str) -> Path:
    """Validate and atomically install a provider indicator-series database."""
    validate_database(source, provider)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f"{destination.stem}_install_",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(
            sqlite3.connect(f"file:{source.resolve().as_posix()}?mode=ro", uri=True)
        ) as source_connection:
            with closing(sqlite3.connect(temporary)) as target_connection:
                source_connection.backup(target_connection)
                target_connection.commit()
        validate_database(temporary, provider)
        if destination.is_file():
            create_backup(destination)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _validate_restorable_database(path: Path, provider: str | None = None) -> None:
    try:
        validate_database(path, provider)
        return
    except sqlite3.DatabaseError as current_error:
        with closing(
            sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        ) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        if integrity == "ok" and "panel_cache" in tables:
            return
        raise current_error
