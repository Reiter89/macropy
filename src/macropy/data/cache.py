"""LocalCache — save and load the IMF panel as Parquet for offline use.

Caching the full panel locally means:
- Modelling and analysis runs without live HTTP calls to the IMF API.
- You control which vintage of data is used (important for reproducibility).
- Re-runs are fast (sub-second load vs. ~30s SDMX fetch).

Example
-------
>>> from macropy.data import LocalCache, PanelBuilder
>>> from macropy.data import ImfAnnualFetcher
>>>
>>> cache = LocalCache()
>>> if not cache.exists("imf_full"):
...     tidy = ImfAnnualFetcher().fetch(concepts=list(IMF_ALL_INDICATORS), ref_areas=["*"])
...     panel = PanelBuilder().build(tidy)
...     cache.save(panel, "imf_full")
...
>>> panel = cache.load("imf_full")
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from logging import getLogger as setup_logger
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from macropy.paths import DATA_DIR

__all__ = ["LocalCache"]

logger = setup_logger(__name__)

#: Default directory for cached panels.
_DEFAULT_CACHE_DIR: Path = DATA_DIR / "economic" / "cache"


class LocalCache:
    """Persist and retrieve IMF panels as Parquet files.

    Parameters
    ----------
    cache_dir:
        Directory where Parquet files are stored.  Created automatically if it
        does not exist.  Defaults to ``data/economic/cache/`` in the repo.
    """

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self._dir: Path = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, panel: pd.DataFrame, name: str, overwrite: bool = True) -> Path:
        """Save a panel DataFrame to Parquet.

        Parameters
        ----------
        panel:
            Wide MultiIndex panel as produced by :class:`PanelBuilder`.
        name:
            Logical name used as the filename stem (e.g. ``"imf_full"``).
        overwrite:
            When ``False`` raises ``FileExistsError`` if the file already
            exists.

        Returns
        -------
        pathlib.Path
            Path of the written file.
        """
        path = self._path(name)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Cache file already exists: {path}")
        panel.to_parquet(path, engine="pyarrow", compression="snappy")
        logger.info("LocalCache: saved '%s' → %s (%d rows).", name, path, len(panel))
        return path

    def save_source(
        self,
        panel: pd.DataFrame,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        """Save a normalized datasource panel under a deterministic cache key."""
        return self.save(
            panel,
            name=self.source_key(
                source_name=source_name,
                ref_areas=ref_areas,
                concepts=concepts,
                start_period=start_period,
                end_period=end_period,
            ),
            overwrite=overwrite,
        )

    def load_source(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> pd.DataFrame:
        """Load a cached datasource panel."""
        return self.load(
            self.source_key(
                source_name=source_name,
                ref_areas=ref_areas,
                concepts=concepts,
                start_period=start_period,
                end_period=end_period,
            )
        )

    def exists_source(
        self,
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> bool:
        """Return whether a datasource panel cache exists."""
        return self.exists(
            self.source_key(
                source_name=source_name,
                ref_areas=ref_areas,
                concepts=concepts,
                start_period=start_period,
                end_period=end_period,
            )
        )

    def load(self, name: str) -> pd.DataFrame:
        """Load a previously saved panel from Parquet.

        Parameters
        ----------
        name:
            Logical name used when the panel was saved.

        Returns
        -------
        pandas.DataFrame
            Wide MultiIndex panel.

        Raises
        ------
        FileNotFoundError
            If no cache file exists for *name*.
        """
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(
                f"No cache file found for '{name}' at {path}. "
                "Fetch and save the panel first."
            )
        panel = pd.read_parquet(path, engine="pyarrow")
        logger.info(
            "LocalCache: loaded '%s' from %s (%d rows).", name, path, len(panel)
        )
        return panel

    def exists(self, name: str) -> bool:
        """Return ``True`` if a cache file for *name* exists."""
        return self._path(name).exists()

    def metadata(self, name: str) -> dict:
        """Return file metadata (path, size, modification time) for a cached panel.

        Parameters
        ----------
        name:
            Logical cache name.

        Returns
        -------
        dict
            Keys: ``name``, ``path``, ``size_mb``, ``modified``.

        Raises
        ------
        FileNotFoundError
            If the cache file does not exist.
        """
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"No cache file found for '{name}'.")
        stat = path.stat()
        return {
            "name": name,
            "path": str(path),
            "size_mb": round(stat.st_size / (1024**2), 3),
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(
                timespec="seconds"
            ),
        }

    def list(self) -> list[str]:
        """Return logical names of all cached panels in the cache directory."""
        return [p.stem for p in sorted(self._dir.glob("*.parquet"))]

    def delete(self, name: str) -> None:
        """Delete a cached panel file.

        Parameters
        ----------
        name:
            Logical cache name to delete.

        Raises
        ------
        FileNotFoundError
            If the cache file does not exist.
        """
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"No cache file found for '{name}'.")
        path.unlink()
        logger.info("LocalCache: deleted '%s'.", name)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _path(self, name: str) -> Path:
        return self._dir / f"{name}.parquet"

    @staticmethod
    def source_key(
        source_name: str,
        ref_areas: Sequence[str],
        concepts: Sequence[str],
        start_period: str | None = None,
        end_period: str | None = None,
    ) -> str:
        """Build a compact deterministic cache key for a datasource panel."""
        areas = ",".join(sorted(str(a).upper() for a in ref_areas))
        cols = ",".join(sorted(str(c).upper() for c in concepts))
        raw = f"{source_name.upper()}|{areas}|{cols}|{start_period or ''}|{end_period or ''}"
        # SHA-1 preserves existing cache keys; this digest is only an identifier,
        # never a password, signature, or other security-sensitive value.
        digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[
            :12
        ]
        source = re.sub(r"[^A-Z0-9]+", "_", source_name.upper()).strip("_")
        start = start_period or "start"
        end = end_period or "latest"
        return f"source_{source}_{start}_{end}_{digest}"
