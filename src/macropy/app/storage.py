"""Home-folder and settings management for the local MacroPy application."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

__all__ = [
    "apply_home_root",
    "ensure_home_directories",
    "get_home_root",
    "get_storage_paths",
    "load_settings",
    "save_settings",
]


def _platform_config_dir() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    if sys_platform() == "darwin":
        return Path.home() / "Library" / "Application Support"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def sys_platform() -> str:
    """Return the platform name; isolated for straightforward test patching."""
    import sys

    return sys.platform


def _default_home_root() -> Path:
    configured = os.environ.get("MACROPY_HOME")
    if configured:
        return Path(configured).expanduser()
    return _platform_config_dir() / "MacroPy"


def _bootstrap_path() -> Path:
    return _platform_config_dir() / "MacroPy" / "home.json"


def get_home_root() -> Path:
    """Return the environment-selected, remembered, or default home folder."""
    configured = os.environ.get("MACROPY_HOME")
    if configured:
        return Path(configured).expanduser()
    try:
        saved = json.loads(_bootstrap_path().read_text(encoding="utf-8"))
        if saved.get("home_root"):
            return Path(saved["home_root"]).expanduser()
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return _default_home_root()


def get_storage_paths(home_root: Path | None = None) -> dict[str, Path]:
    """Return paths under a MacroPy home without creating filesystem entries."""
    root = (home_root or get_home_root()).expanduser()
    data = root / "data"
    databases = data / "databases"
    return {
        "home": root,
        "user": root / "user",
        "settings": root / "user" / "settings.json",
        "data": data,
        "cache": data / "cache",
        "provider_cache": data / "cache" / "provider_panels",
        "databases": databases,
        "imf_database": databases / "imf" / "imf_history.db",
        "bis_database": databases / "bis" / "bis_history.db",
        "oecd_database": databases / "oecd" / "oecd_history.db",
        "market_database": databases / "market" / "benchmark_history.db",
        "market_cache": data / "cache" / "market",
        "logs": root / "logs",
    }


def apply_home_root(home_root: Path) -> dict[str, Path]:
    """Select a home, create its standard folders, and persist the selection."""
    root = home_root.expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise ValueError("The MacroPy home path is a file, not a folder.")
    if not root.exists() and not root.parent.exists():
        raise FileNotFoundError("The MacroPy home folder's parent does not exist.")
    paths = get_storage_paths(root)
    for directory in (paths["user"], paths["databases"], paths["logs"]):
        directory.mkdir(parents=True, exist_ok=True)
    for provider in ("imf", "bis", "oecd"):
        (paths["databases"] / provider / "backups").mkdir(parents=True, exist_ok=True)
    save_settings({"macropy_home": str(root)}, paths["settings"])

    pointer = _bootstrap_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(pointer, {"home_root": str(root)})
    return paths


def ensure_home_directories(home_root: Path | None = None) -> dict[str, Path]:
    """Create the selected app folder layout without creating databases."""
    paths = get_storage_paths(home_root)
    for directory in (paths["user"], paths["databases"], paths["logs"]):
        directory.mkdir(parents=True, exist_ok=True)
    for provider in ("imf", "bis", "oecd"):
        (paths["databases"] / provider / "backups").mkdir(parents=True, exist_ok=True)
    if not paths["settings"].is_file():
        save_settings({"macropy_home": str(paths["home"])}, paths["settings"])
    return paths


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load user settings, returning defaults when the file is absent or invalid."""
    paths = get_storage_paths()
    defaults: dict[str, Any] = {"macropy_home": str(paths["home"])}
    settings_path = path or paths["settings"]
    try:
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return defaults
    return {**defaults, **saved}


def save_settings(settings: dict[str, Any], path: Path | None = None) -> None:
    """Atomically save settings to the selected user folder."""
    settings_path = path or get_storage_paths()["settings"]
    _atomic_json_write(settings_path, settings)


def _atomic_json_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary_name).replace(path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
