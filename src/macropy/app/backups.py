"""Validated SQLite backup, restore, and retention helpers."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

__all__ = ["create_backup", "list_backups", "restore_backup", "validate_database"]


def validate_database(path: Path) -> None:
    """Raise when a provider database is missing, corrupt, or has no cache table."""
    if not path.is_file():
        raise FileNotFoundError(f"Provider database not found: {path}")
    with closing(
        sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    ) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise sqlite3.DatabaseError(f"SQLite integrity check failed: {integrity}")
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='panel_cache'"
        ).fetchone()
        if table is None:
            raise sqlite3.DatabaseError("Expected table 'panel_cache' was not found.")


def list_backups(database: Path, keep: int = 3) -> list[Path]:
    """Return newest backups for one provider database."""
    folder = database.parent / "backups"
    return sorted(
        folder.glob(f"{database.stem}_backup_*.db"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:keep]


def create_backup(database: Path, keep: int = 3) -> Path:
    """Create a consistent SQLite backup and retain at most ``keep`` files."""
    validate_database(database)
    folder = database.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = folder / f"{database.stem}_backup_{stamp}.db"
    with closing(
        sqlite3.connect(f"file:{database.resolve().as_posix()}?mode=ro", uri=True)
    ) as source:
        with closing(sqlite3.connect(target)) as destination:
            source.backup(destination)
            destination.commit()
    backups = sorted(
        folder.glob(f"{database.stem}_backup_*.db"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for stale in backups[keep:]:
        stale.unlink()
    return target


def restore_backup(backup: Path, destination: Path) -> Path:
    """Restore a validated backup only when the destination is missing."""
    validate_database(backup)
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
        validate_database(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
