"""Canonical observation mapping for quarterly IMF series."""

from macropy.data.mapping.base import ProviderMapper


class ImfQuarterlyMapper(ProviderMapper):
    source_name = "IMF_QUARTERLY"
    frequency = "Q"


__all__ = ["ImfQuarterlyMapper"]
