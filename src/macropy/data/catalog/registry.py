"""Runtime lookup for the data definitions maintained under ``macropy.config``."""

from __future__ import annotations

from macropy.config.data.config_metadata import INDICATOR_REGISTRY, IndicatorSpec
from macropy.config.data.config_sources import PROVIDER_SOURCE_NAMES, source_configs


def source_name(provider: str, frequency: str) -> str:
    """Resolve a provider and frequency to the configured source identifier."""
    key = (provider.strip().lower(), frequency.strip().upper())
    try:
        return PROVIDER_SOURCE_NAMES[key]
    except KeyError as error:
        raise KeyError(f"No configured source for provider/frequency {key}.") from error


def series_for(provider: str, frequency: str) -> tuple[IndicatorSpec, ...]:
    """Return canonical indicator definitions available for one provider layer."""
    frequency = frequency.strip().upper()
    source = source_name(provider, frequency)
    registry_source = "IMF" if provider.strip().lower() == "imf" else source
    # Provider source configs define fetchable series, while the indicator
    # registry supplies canonical labels, units, and methodology metadata.
    if registry_source == "IMF":
        return INDICATOR_REGISTRY.select(
            frequency=frequency,
            source=registry_source,
        )
    configured = source_configs(frequency)
    source_config = configured.get(source)
    if source_config is None:
        return ()
    concepts = source_config.concepts_for(frequency)
    return INDICATOR_REGISTRY.select(
        frequency=frequency, concepts=concepts, source=registry_source
    )


__all__ = ["source_name", "series_for"]
