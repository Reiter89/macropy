"""Deterministic cache-key construction shared by persistent cache formats."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

__all__ = ["source_cache_key"]


def source_cache_key(
    source_name: str,
    ref_areas: Sequence[str],
    concepts: Sequence[str],
    start_period: str | None = None,
    end_period: str | None = None,
    frequency: str | None = None,
) -> str:
    """Build the stable request key used by provider source-panel caches."""
    areas = ",".join(sorted(str(area).upper() for area in ref_areas))
    columns = ",".join(sorted(str(concept).upper() for concept in concepts))
    suffix = f"|{frequency.upper()}" if frequency else ""
    raw = (
        f"{source_name.upper()}|{areas}|{columns}|{start_period or ''}|"
        f"{end_period or ''}{suffix}"
    )
    digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    source = re.sub(r"[^A-Z0-9]+", "_", source_name.upper()).strip("_")
    start = start_period or "start"
    end = end_period or "latest"
    return f"source_{source}_{start}_{end}_{digest}"
