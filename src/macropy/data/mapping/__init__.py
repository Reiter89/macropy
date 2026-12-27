"""Translate provider outputs into canonical indicator observations."""

from macropy.data.mapping.base import OBSERVATION_COLUMNS, ProviderMapper
from macropy.data.mapping.bis.mapper_bis import BisMapper
from macropy.data.mapping.imf.mapper_imf_annual import ImfAnnualMapper
from macropy.data.mapping.imf.mapper_imf_quarterly import ImfQuarterlyMapper
from macropy.data.mapping.oecd.mapper_oecd import OecdMapper


def mapper_for(provider: str, frequency: str) -> ProviderMapper:
    """Create the mapper for one independent provider/frequency layer."""
    provider = provider.strip().lower()
    frequency = frequency.strip().upper()
    if provider == "imf" and frequency == "A":
        return ImfAnnualMapper()
    if provider == "imf" and frequency == "Q":
        return ImfQuarterlyMapper()
    if provider == "bis" and frequency in {"A", "Q"}:
        return BisMapper()
    if provider == "oecd" and frequency in {"A", "Q"}:
        return OecdMapper()
    raise KeyError(f"No mapper configured for {provider}/{frequency}.")


__all__ = [
    "OBSERVATION_COLUMNS",
    "ProviderMapper",
    "BisMapper",
    "ImfAnnualMapper",
    "ImfQuarterlyMapper",
    "OecdMapper",
    "mapper_for",
]
