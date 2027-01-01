"""Canonical indicator metadata for economic data discovery and validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from macropy.config.data.config_source_metadata import EconomicSourceConfig
from macropy.config.data.config_sources import (
    ECONOMIC_SOURCE_REGISTRY,
    source_config,
)
from macropy.config.data.fetchers.imf.config_imf_annual import (
    IMF_ALL_INDICATORS,
    IMF_DEFAULT_INDICATORS,
    IMF_INDICATOR_CATEGORIES,
)
from macropy.config.data.fetchers.imf.config_imf_quarterly import (
    IMF_QUARTERLY_AGENCY,
    IMF_QUARTERLY_CATEGORIES,
    IMF_QUARTERLY_DEFAULT_CONCEPTS,
    IMF_QUARTERLY_SERIES,
)
from macropy.config.data.fetchers.oecd.config_oecd_common import (
    DATAMAPPER_RLTIR_URL,
    OECD_DATASET_BY_CONCEPT,
    OECD_FINMARK_FLOW,
    OECD_MEASURE_OUT,
    OECD_RATE_KEY_SUFFIX,
    OECD_SERIES_METADATA,
)
from macropy.config.data.fetchers.oecd.config_oecd_quarterly import (
    OECD_AHPI_FLOW,
    OECD_AHPI_MEASURE_OUT,
    OECD_CLI_FLOW,
    OECD_CLI_KEY_SUFFIX,
    OECD_CLI_MEASURES,
    OECD_HOURLY_EARNINGS_FLOW,
    OECD_HOURLY_EARNINGS_KEY_SUFFIX,
    OECD_KEI_FLOW,
    OECD_KEI_MEASURE_OUT,
    OECD_KEI_SERIES,
    OECD_PDB_QUARTERLY_SERIES,
    OECD_QNA_FLOW,
    OECD_QNA_GDP_CONCEPT,
    OECD_QNA_GDP_KEY_SUFFIX,
    OECD_QSA_ENTRY_OUT,
    OECD_QSA_FLOW,
    OECD_QSA_KEY_SUFFIX,
    OECD_SHARE_PRICE_KEY_SUFFIX,
    OECD_SHARE_PRICE_MEASURE,
    OECD_ULC_FLOW,
)

__all__ = ["IndicatorRegistry", "IndicatorSpec", "INDICATOR_REGISTRY"]


@dataclass(frozen=True)
class IndicatorSpec:
    """Source-aware description of one selectable economic concept."""

    code: str
    label: str
    description: str
    source: str
    dataset: str
    native_frequency: str
    available_frequencies: tuple[str, ...]
    category: str = ""
    kind: str = ""
    unit: str = ""
    price_basis: str = ""
    seasonal_adjustment: str = ""
    provider_transformation: str = ""
    provider_concept: str = ""
    provider_key_template: str = ""
    quarterly_aggregation: str = ""
    series_role: str = "canonical"
    canonical_concept: str = ""
    annual_aggregation: str = ""
    release_lag_periods: int | None = None
    is_default_annual: bool = False
    is_default_quarterly: bool = False

    def __post_init__(self) -> None:
        if not self.code or not self.label:
            raise ValueError("Indicator code and label must not be empty.")
        invalid_frequencies = sorted(set(self.available_frequencies) - {"A", "Q"})
        if invalid_frequencies:
            raise ValueError(
                f"Unsupported indicator frequencies: {invalid_frequencies}"
            )
        if self.annual_aggregation not in {
            "",
            "last",
            "mean",
            "sum",
            "source-specific",
        }:
            raise ValueError(
                f"Unsupported annual aggregation '{self.annual_aggregation}' "
                f"for {self.code}."
            )
        if self.release_lag_periods is not None and (
            isinstance(self.release_lag_periods, bool)
            or not isinstance(self.release_lag_periods, int)
            or self.release_lag_periods < 0
        ):
            raise ValueError(
                f"Release lag for {self.code} must be a non-negative integer."
            )

    def supports(self, frequency: str) -> bool:
        """Return whether the concept can be selected at ``frequency``."""
        return frequency.upper() in self.available_frequencies


class IndicatorRegistry:
    """Queryable registry of canonical, source-aware indicator specifications."""

    def __init__(self, specs: Iterable[IndicatorSpec]) -> None:
        self._specs = tuple(specs)
        keys = [(spec.code, spec.source, spec.native_frequency) for spec in self._specs]
        if len(keys) != len(set(keys)):
            raise ValueError(
                "Indicator specifications must have unique source/frequency keys."
            )

    @property
    def specs(self) -> tuple[IndicatorSpec, ...]:
        return self._specs

    def select(
        self,
        *,
        frequency: str | None = None,
        concepts: Sequence[str] | None = None,
        category: str | None = None,
        source: str | None = None,
    ) -> tuple[IndicatorSpec, ...]:
        """Return specifications matching all supplied filters."""
        selected = self._specs
        if frequency is not None:
            normalised = _normalise_frequency(frequency)
            selected = tuple(spec for spec in selected if spec.supports(normalised))
        if concepts is not None:
            requested = tuple(dict.fromkeys(concepts))
            available = {spec.code for spec in selected}
            unknown = [code for code in requested if code not in available]
            if unknown:
                suffix = f" at frequency {frequency}" if frequency else ""
                raise KeyError(f"Unknown economic indicators{suffix}: {unknown}")
            order = {code: position for position, code in enumerate(requested)}
            selected = tuple(
                sorted(
                    (spec for spec in selected if spec.code in order),
                    key=lambda spec: (order[spec.code], spec.source),
                )
            )
        if category is not None:
            selected = tuple(spec for spec in selected if spec.category == category)
            if not selected:
                raise KeyError(
                    f"No economic indicators found for category '{category}'."
                )
        if source is not None:
            selected = tuple(spec for spec in selected if spec.source == source.upper())
        return selected

    def validate_source_coverage(
        self, sources: Mapping[tuple[str, str], EconomicSourceConfig]
    ) -> None:
        """Ensure every workflow concept is documented with matching methodology."""
        for (_, frequency), config in sources.items():
            for code in config.concepts_for(frequency):
                matches = tuple(
                    spec
                    for spec in self._specs
                    if spec.code == code and spec.supports(frequency)
                )
                if not matches:
                    raise ValueError(
                        f"Source concept '{code}' at frequency '{frequency}' "
                        "is missing from the indicator registry."
                    )
                aggregation = config.aggregation_rules.get(code)
                if aggregation and all(
                    spec.annual_aggregation != aggregation for spec in matches
                ):
                    raise ValueError(
                        f"Indicator aggregation mismatch for {code} at {frequency}."
                    )
                release_lag = config.release_lags.get(code)
                if release_lag is not None and all(
                    spec.release_lag_periods != release_lag for spec in matches
                ):
                    raise ValueError(
                        f"Indicator release-lag mismatch for {code} at {frequency}."
                    )

    def table(self, **filters: Any) -> pd.DataFrame:
        """Return selected specifications as a user-facing metadata table."""
        rows = []
        for spec in self.select(**filters):
            rows.append(
                {
                    "code": spec.code,
                    "label": spec.label,
                    "canonical_concept": spec.canonical_concept or spec.code,
                    "category": spec.category,
                    "source": spec.source,
                    "dataset": spec.dataset,
                    "provider_concept": spec.provider_concept,
                    "provider_key_template": spec.provider_key_template,
                    "series_role": spec.series_role,
                    "native_frequency": spec.native_frequency,
                    "available_frequencies": ",".join(spec.available_frequencies),
                    "kind": spec.kind,
                    "unit": spec.unit,
                    "price_basis": spec.price_basis,
                    "seasonal_adjustment": spec.seasonal_adjustment,
                    "provider_transformation": spec.provider_transformation,
                    "quarterly_aggregation": spec.quarterly_aggregation,
                    "annual_aggregation": spec.annual_aggregation,
                    "release_lag_periods": spec.release_lag_periods,
                    "description": spec.description,
                    "default_annual": spec.is_default_annual,
                    "default_quarterly": spec.is_default_quarterly,
                }
            )
        return pd.DataFrame(rows)

    def codes(self, frequency: str, *, source: str | None = None) -> list[str]:
        """Return deduplicated selectable concept codes."""
        return list(
            dict.fromkeys(
                spec.code for spec in self.select(frequency=frequency, source=source)
            )
        )


def _normalise_frequency(value: str) -> str:
    frequency = str(value).strip().upper()
    aliases = {"ANNUAL": "A", "YEARLY": "A", "Y": "A", "QUARTERLY": "Q", "QUARTER": "Q"}
    frequency = aliases.get(frequency, frequency)
    if frequency not in {"A", "Q"}:
        raise ValueError("frequency must be annual ('A') or quarterly ('Q')")
    return frequency


def _humanise(code: str) -> str:
    return code.replace("_", " ").title().replace("Gdp", "GDP").replace("Usd", "USD")


def _category_lookup(categories: Mapping[str, Sequence[str]]) -> dict[str, str]:
    return {code: category for category, codes in categories.items() for code in codes}


def _imf_provider_selector(raw: Mapping[str, object]) -> str:
    """Return provider key dimensions other than area and time for display."""
    explicit = str(raw.get("indicator", ""))
    if explicit:
        return explicit
    key = str(raw.get("key", ""))
    parts = key.replace("{area}", "AREA").replace("{unit}", "UNIT").split(".")
    return ".".join(parts[1:-1]) if len(parts) > 2 else key


def _oecd_provider_identity(code: str) -> tuple[str, str, str]:
    """Resolve an OECD concept to its flow, source measure, and key template."""
    if code == "REAL_YIELD_LT":
        return "IMF DataMapper rltir", "rltir", DATAMAPPER_RLTIR_URL

    for measure, concept in OECD_KEI_MEASURE_OUT.items():
        if concept == code:
            spec = OECD_KEI_SERIES[measure]
            frequency = spec.get("frequency", "M")
            key = (
                f"{{area}}.{frequency}.{measure}.{spec['unit']}."
                f"{spec['activity']}.{spec['adjustment']}.{spec['transformation']}"
            )
            return OECD_KEI_FLOW, measure, key

    if code == OECD_QNA_GDP_CONCEPT:
        return (
            OECD_QNA_FLOW,
            "B1GQ",
            f"Q.Y.{{area}}{OECD_QNA_GDP_KEY_SUFFIX}",
        )

    if code in OECD_PDB_QUARTERLY_SERIES:
        series_spec = OECD_PDB_QUARTERLY_SERIES[code]
        return (
            OECD_ULC_FLOW,
            series_spec["measure"],
            f"{{area}}{series_spec['key_suffix']}",
        )

    if code in OECD_QSA_ENTRY_OUT.values():
        source_concept = next(
            entry for entry, output in OECD_QSA_ENTRY_OUT.items() if output == code
        )
        return OECD_QSA_FLOW, source_concept, f"Q.Y.{{area}}{OECD_QSA_KEY_SUFFIX}"

    if code == "OECD_HOURLY_EARNINGS_MANUFACTURING":
        return (
            OECD_HOURLY_EARNINGS_FLOW,
            "EAR",
            f"{{area}}{OECD_HOURLY_EARNINGS_KEY_SUFFIX}.Q",
        )

    for measure, concept in OECD_AHPI_MEASURE_OUT.items():
        if concept == code:
            return OECD_AHPI_FLOW, measure, f"{{area}}.Q.{measure}.IX"

    for measure, concept in OECD_MEASURE_OUT.items():
        if concept != code:
            continue
        if measure in OECD_CLI_MEASURES:
            return (
                OECD_CLI_FLOW,
                measure,
                f"{{area}}.M.{measure}{OECD_CLI_KEY_SUFFIX}",
            )
        if measure == OECD_SHARE_PRICE_MEASURE:
            return (
                OECD_FINMARK_FLOW,
                measure,
                f"{{area}}.M.{measure}{OECD_SHARE_PRICE_KEY_SUFFIX}",
            )
        return OECD_FINMARK_FLOW, measure, f"{{area}}.Q.{measure}{OECD_RATE_KEY_SUFFIX}"

    dataset = OECD_DATASET_BY_CONCEPT.get(code, "")
    return dataset, code, ""


_FINANCIAL_DESCRIPTIONS = {
    "CB_POLICY_RATE": "Central-bank policy rate; the short-rate stance of monetary policy.",
    "CREDIT_TO_GDP": "Private non-financial-sector credit relative to GDP.",
    "CREDIT_GAP": "Credit-to-GDP deviation from its long-run trend.",
    "DEBT_SERVICE_RATIO": "Income share used for private-sector debt service.",
    "HOUSE_PRICE_REAL": "Residential property-price index adjusted for inflation.",
    "REER": "Real effective exchange-rate index.",
    "GOV_BOND_YIELD_LT": "Long-term government-bond yield.",
    "MONEY_MARKET_RATE": "Short-term interbank or money-market rate.",
    "REAL_YIELD_LT": "Long-term nominal yield adjusted for inflation.",
    "OECD_CLI": "OECD composite leading indicator.",
    "BUSINESS_CONFIDENCE": "OECD composite business-confidence indicator.",
    "CONSUMER_CONFIDENCE": "OECD composite consumer-confidence indicator.",
    "SHARE_PRICE_INDEX": "OECD share-price index (2015=100).",
    "DSR_HOUSEHOLDS": "Household debt-service ratio.",
    "DSR_CORPORATES": "Non-financial-corporate debt-service ratio.",
    "HOUSE_PRICE_NOMINAL": "Nominal residential property-price index.",
    "NEER": "Nominal effective exchange-rate index.",
}

_IMF_QUARTERLY_CONFIG = source_config("IMF_QUARTERLY", "Q")
_BIS_CONFIG = source_config("BIS", "A")
_OECD_CONFIGS = {
    frequency: source_config("OECD", frequency) for frequency in ("A", "Q")
}


def _build_registry() -> IndicatorRegistry:
    specs: list[IndicatorSpec] = []
    annual_categories = _category_lookup(IMF_INDICATOR_CATEGORIES)
    for code, label in IMF_ALL_INDICATORS.items():
        specs.append(
            IndicatorSpec(
                code=code,
                label=label,
                description=label,
                source="IMF",
                dataset="WEO",
                native_frequency="A",
                available_frequencies=("A",),
                category=annual_categories.get(code, ""),
                unit="See IMF WEO metadata",
                is_default_annual=code in IMF_DEFAULT_INDICATORS,
            )
        )

    quarterly_categories = _category_lookup(IMF_QUARTERLY_CATEGORIES)
    for code, raw in IMF_QUARTERLY_SERIES.items():
        aggregation = _IMF_QUARTERLY_CONFIG.aggregation_rules.get(code, "mean")
        specs.append(
            IndicatorSpec(
                code=code,
                label=_humanise(code),
                description=str(raw.get("processing", _humanise(code))),
                source="IMF",
                dataset=(
                    f"{raw.get('agency', IMF_QUARTERLY_AGENCY)}/{raw['flow']}/"
                    f"{raw.get('flow_version', '+')}"
                ),
                native_frequency="Q",
                available_frequencies=("Q",),
                category=quarterly_categories.get(code, ""),
                kind=str(raw.get("kind", "")),
                unit=str(raw.get("unit", "")),
                price_basis=str(raw.get("price_basis", "")),
                seasonal_adjustment=str(raw.get("seasonal_adjustment", "")),
                provider_transformation=str(raw.get("provider_transformation", "")),
                provider_concept=_imf_provider_selector(raw),
                provider_key_template=str(raw.get("key", "")),
                quarterly_aggregation="native quarterly provider observation",
                series_role=(
                    "alternate"
                    if code in {"NGDP", "NGDP_R_NSA"}
                    else (
                        "canonical"
                        if code in IMF_QUARTERLY_DEFAULT_CONCEPTS
                        else "optional"
                    )
                ),
                canonical_concept=(
                    "NGDP_NSA"
                    if code == "NGDP"
                    else "NGDP_R" if code == "NGDP_R_NSA" else code
                ),
                annual_aggregation=aggregation,
                release_lag_periods=_IMF_QUARTERLY_CONFIG.release_lags.get(code),
                is_default_quarterly=code in _IMF_QUARTERLY_CONFIG.concepts_for("Q"),
            )
        )

    for code in _BIS_CONFIG.concepts:
        specs.append(
            IndicatorSpec(
                code=code,
                label=_humanise(code),
                description=_FINANCIAL_DESCRIPTIONS.get(code, _humanise(code)),
                source="BIS",
                dataset=str(_BIS_CONFIG.dataset_id),
                native_frequency=_BIS_CONFIG.native_frequency,
                # Quarterly BIS ingestion is paused in the fetcher and update
                # workflow. Keep legacy annual entries discoverable, but do
                # not advertise BIS as an active quarterly owner or create
                # duplicate rows for concepts now assigned to IMF/OECD.
                available_frequencies=("A",),
                category="financial_conditions",
                kind="rate_or_index",
                annual_aggregation=_BIS_CONFIG.aggregation_rules.get(
                    code, "source-specific"
                ),
                release_lag_periods=_BIS_CONFIG.release_lags.get(code),
                is_default_annual=True,
                is_default_quarterly=False,
            )
        )
    oecd_concepts = tuple(
        dict.fromkeys(
            code for config in _OECD_CONFIGS.values() for code in config.concepts
        )
    )
    for code in oecd_concepts:
        frequencies = tuple(
            frequency
            for frequency, config in _OECD_CONFIGS.items()
            if code in config.concepts_for(frequency)
        )
        config_for_concept = next(_OECD_CONFIGS[frequency] for frequency in frequencies)
        dataset_flow, provider_concept, provider_key = _oecd_provider_identity(code)
        metadata = OECD_SERIES_METADATA.get(code, {})
        specs.append(
            IndicatorSpec(
                code=code,
                label=_humanise(code),
                description=OECD_SERIES_METADATA.get(code, {}).get(
                    "description", _FINANCIAL_DESCRIPTIONS.get(code, _humanise(code))
                ),
                source="OECD" if code != "REAL_YIELD_LT" else "IMF_DATAMAPPER",
                dataset=dataset_flow or "DATAMAPPER",
                native_frequency=(
                    OECD_SERIES_METADATA.get(code, {}).get("native_frequency", "Q")
                    if code in OECD_DATASET_BY_CONCEPT
                    and OECD_DATASET_BY_CONCEPT[code] == "DF_HOUSE_PRICES"
                    else (
                        OECD_SERIES_METADATA[code].get("native_frequency", "M")
                        if code in OECD_SERIES_METADATA
                        and "native_frequency" in OECD_SERIES_METADATA[code]
                        else (
                            "M"
                            if code
                            in {
                                "OECD_CLI",
                                "BUSINESS_CONFIDENCE",
                                "CONSUMER_CONFIDENCE",
                                "SHARE_PRICE_INDEX",
                            }
                            else ("mixed" if "Q" in frequencies else "A")
                        )
                    )
                ),
                available_frequencies=frequencies,
                category=(
                    OECD_SERIES_METADATA.get(code, {}).get(
                        "category",
                        (
                            "housing"
                            if code in OECD_SERIES_METADATA
                            else "financial_conditions"
                        ),
                    )
                ),
                kind=OECD_SERIES_METADATA.get(code, {}).get("kind", "rate"),
                unit=OECD_SERIES_METADATA.get(code, {}).get("unit", ""),
                price_basis=OECD_SERIES_METADATA.get(code, {}).get("price_basis", ""),
                seasonal_adjustment=OECD_SERIES_METADATA.get(code, {}).get(
                    "seasonal_adjustment", ""
                ),
                provider_transformation=OECD_SERIES_METADATA.get(code, {}).get(
                    "provider_transformation", ""
                ),
                provider_concept=provider_concept,
                provider_key_template=provider_key,
                quarterly_aggregation=metadata.get(
                    "quarterly_aggregation",
                    (
                        "last monthly observation in quarter"
                        if code == "SHARE_PRICE_INDEX"
                        else (
                            "mean of monthly observations"
                            if code
                            in {
                                "OECD_CLI",
                                "BUSINESS_CONFIDENCE",
                                "CONSUMER_CONFIDENCE",
                            }
                            else (
                                "native quarterly provider observation"
                                if "Q" in frequencies
                                else "not applicable"
                            )
                        )
                    ),
                ),
                series_role=(
                    "alternate" if code == OECD_QNA_GDP_CONCEPT else "canonical"
                ),
                canonical_concept=("NGDP_R" if code == OECD_QNA_GDP_CONCEPT else code),
                annual_aggregation=config_for_concept.aggregation_rules.get(
                    code, "mean"
                ),
                release_lag_periods=config_for_concept.release_lags.get(code),
                is_default_annual=(code in _OECD_CONFIGS["A"].concepts_for("A")),
                is_default_quarterly=(
                    code in _OECD_CONFIGS["Q"].concepts_for("Q")
                    and code != OECD_QNA_GDP_CONCEPT
                ),
            )
        )
    return IndicatorRegistry(specs)


INDICATOR_REGISTRY = _build_registry()
INDICATOR_REGISTRY.validate_source_coverage(ECONOMIC_SOURCE_REGISTRY)
