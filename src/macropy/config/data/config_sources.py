"""Frequency-aware registry of economic workflow data sources."""

from __future__ import annotations

from macropy.config.data.config_source_metadata import EconomicSourceConfig
from macropy.config.data.fetchers.bis.config_bis import BIS_SOURCE_CONFIG
from macropy.config.data.fetchers.imf.config_imf_annual import IMF_SOURCE_CONFIG
from macropy.config.data.fetchers.imf.config_imf_quarterly import (
    IMF_QUARTERLY_SOURCE_CONFIG,
)
from macropy.config.data.fetchers.oecd.config_oecd_annual import (
    OECD_ANNUAL_SOURCE_CONFIG,
)
from macropy.config.data.fetchers.oecd.config_oecd_common import (
    OECD_QUARTERLY_SOURCE_CONFIG,
)

PROVIDER_SOURCE_NAMES: dict[tuple[str, str], str] = {
    ("imf", "A"): "IMF",
    ("imf", "Q"): "IMF_QUARTERLY",
    ("bis", "A"): "BIS",
    ("bis", "Q"): "BIS",
    ("oecd", "A"): "OECD",
    ("oecd", "Q"): "OECD",
}

ECONOMIC_SOURCE_REGISTRY: dict[tuple[str, str], EconomicSourceConfig] = {
    ("IMF", "A"): IMF_SOURCE_CONFIG,
    ("IMF_QUARTERLY", "Q"): IMF_QUARTERLY_SOURCE_CONFIG,
    ("BIS", "A"): BIS_SOURCE_CONFIG,
    # Keep the quarterly source slot for orchestrator status reporting, but
    # publish no BIS concepts while the provider is paused.
    ("BIS", "Q"): EconomicSourceConfig(
        source_name="BIS",
        dataset_id=BIS_SOURCE_CONFIG.dataset_id,
        base_url=BIS_SOURCE_CONFIG.base_url,
        native_frequency="mixed",
        supported_frequencies=("Q",),
        frequency_concepts={"Q": ()},
    ),
    ("OECD", "A"): OECD_ANNUAL_SOURCE_CONFIG,
    ("OECD", "Q"): OECD_QUARTERLY_SOURCE_CONFIG,
}


def source_config(source: str, frequency: str) -> EconomicSourceConfig:
    """Return one source descriptor for an annual or quarterly workflow."""
    key = (source.strip().upper(), _normalise_frequency(frequency))
    try:
        return ECONOMIC_SOURCE_REGISTRY[key]
    except KeyError as exc:
        raise KeyError(f"No economic source configuration for {key}.") from exc


def source_configs(frequency: str) -> dict[str, EconomicSourceConfig]:
    """Return all source descriptors enabled for a workflow frequency."""
    normalised = _normalise_frequency(frequency)
    return {
        source: config
        for (source, configured_frequency), config in ECONOMIC_SOURCE_REGISTRY.items()
        if configured_frequency == normalised
    }


def validate_source_registry(
    registry: dict[tuple[str, str], EconomicSourceConfig] | None = None,
) -> None:
    """Validate registry keys and reject conflicting concept methodology."""
    selected = ECONOMIC_SOURCE_REGISTRY if registry is None else registry
    methodology: dict[tuple[str, str, str], tuple[object, str]] = {}
    for (source, frequency), config in selected.items():
        normalised_frequency = _normalise_frequency(frequency)
        if source != config.source_name:
            raise ValueError(
                f"Registry source key '{source}' does not match "
                f"config source_name '{config.source_name}'."
            )
        if normalised_frequency not in config.supported_frequencies:
            raise ValueError(
                f"{source} is registered for unsupported frequency "
                f"'{normalised_frequency}'."
            )
        for kind, rules in (
            ("aggregation", config.aggregation_rules),
            ("release_lag", config.release_lags),
        ):
            for concept, value in rules.items():
                key = (normalised_frequency, concept, kind)
                previous = methodology.get(key)
                if previous is not None and previous[0] != value:
                    raise ValueError(
                        f"Conflicting {kind} for {concept} at "
                        f"{normalised_frequency}: {previous[1]}={previous[0]!r}, "
                        f"{source}={value!r}."
                    )
                methodology[key] = (value, source)


def aggregation_rules(frequency: str) -> dict[str, str]:
    """Merge concept aggregation semantics for a workflow frequency."""
    return {
        concept: rule
        for config in source_configs(frequency).values()
        for concept, rule in config.aggregation_rules.items()
    }


def release_lags(frequency: str) -> dict[str, int]:
    """Merge publication lags for raw and derived workflow concepts."""
    return {
        concept: int(lag)
        for config in source_configs(frequency).values()
        for concept, lag in config.release_lags.items()
    }


def _normalise_frequency(frequency: str) -> str:
    value = str(frequency).strip().upper()
    aliases = {"ANNUAL": "A", "YEARLY": "A", "Y": "A", "QUARTERLY": "Q"}
    value = aliases.get(value, value)
    if value not in {"A", "Q"}:
        raise ValueError("frequency must be annual ('A') or quarterly ('Q')")
    return value


validate_source_registry()


__all__ = [
    "PROVIDER_SOURCE_NAMES",
    "ECONOMIC_SOURCE_REGISTRY",
    "source_config",
    "source_configs",
    "aggregation_rules",
    "release_lags",
    "validate_source_registry",
]
