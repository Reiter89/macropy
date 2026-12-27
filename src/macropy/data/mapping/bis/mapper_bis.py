"""Canonical observation mapping for BIS series."""

from macropy.data.mapping.base import ProviderMapper


class BisMapper(ProviderMapper):
    source_name = "BIS"


__all__ = ["BisMapper"]
