"""Canonical observation mapping for OECD series."""

from macropy.data.mapping.base import ProviderMapper


class OecdMapper(ProviderMapper):
    source_name = "OECD"


__all__ = ["OecdMapper"]
