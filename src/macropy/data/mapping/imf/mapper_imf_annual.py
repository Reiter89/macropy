"""Canonical observation mapping for annual IMF series."""

from macropy.data.mapping.base import ProviderMapper


class ImfAnnualMapper(ProviderMapper):
    source_name = "IMF"
    frequency = "A"


__all__ = ["ImfAnnualMapper"]
