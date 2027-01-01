"""Typed runtime contracts shared by annual and quarterly data workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

import pandas as pd

from macropy.config.data.config_group_helpers import resolve_areas
from macropy.config.data.config_metadata import INDICATOR_REGISTRY

__all__ = [
    "AnnualDataRequest",
    "QuarterlyDataRequest",
    "SourceStatus",
    "EconomicDataResult",
]


def _normalise_groups(groups: str | Sequence[str]) -> tuple[str, ...]:
    values = (groups,) if isinstance(groups, str) else tuple(groups)
    if not values:
        raise ValueError("At least one country or country group is required.")
    return tuple(str(value).strip().upper() for value in values)


def _normalise_indicators(value: str | Sequence[str]) -> str | tuple[str, ...]:
    if isinstance(value, str):
        selection = value.strip().lower()
        if selection not in {"default", "all"}:
            raise ValueError("String indicator selection must be 'default' or 'all'.")
        return selection
    concepts = tuple(dict.fromkeys(str(code).strip() for code in value))
    if not concepts:
        raise ValueError("Indicator selection must not be empty.")
    return concepts


@dataclass(frozen=True)
class AnnualDataRequest:
    """Validated request for the annual structural data workflow."""

    groups: tuple[str, ...] | str = ("G7",)
    indicators: str | tuple[str, ...] = "default"
    start: str = "1980"
    end: str | None = None
    use_source_cache: bool = False
    cache_name: str | None = None
    refresh_source_cache: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", _normalise_groups(self.groups))
        object.__setattr__(self, "indicators", _normalise_indicators(self.indicators))
        start = int(str(self.start))
        end = int(str(self.end)) if self.end is not None else None
        if end is not None and end < start:
            raise ValueError("Annual request end must not precede start.")
        if isinstance(self.indicators, tuple):
            INDICATOR_REGISTRY.select(
                frequency="A", concepts=self.indicators, source="IMF"
            )
        for group in self.groups:
            resolve_areas(group)

    @classmethod
    def from_value(
        cls, value: "AnnualDataRequest | Mapping[str, Any] | None"
    ) -> "AnnualDataRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("AnnualDataRequest value must be a mapping or request.")
        return cls(**dict(value))

    def to_config(self) -> dict[str, Any]:
        return {
            "groups": list(self.groups),
            "indicators": self.indicators,
            "start": str(self.start),
            "end": self.end,
            "use_source_cache": self.use_source_cache,
            "refresh_source_cache": self.refresh_source_cache,
            "cache_name": self.cache_name,
        }


@dataclass(frozen=True)
class QuarterlyDataRequest:
    """Validated request for the quarterly current-conditions workflow."""

    groups: tuple[str, ...] | str = ("G7",)
    indicators: str | tuple[str, ...] = "default"
    start: str = "2000Q1"
    end: str | None = None
    max_staleness_quarters: int = 2
    stale_policy: str = "warn"
    use_source_cache: bool = False
    refresh_source_cache: bool = False
    oecd_indicators: str | tuple[str, ...] = "all"

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", _normalise_groups(self.groups))
        object.__setattr__(self, "indicators", _normalise_indicators(self.indicators))
        object.__setattr__(
            self, "oecd_indicators", _normalise_indicators(self.oecd_indicators)
        )
        start = pd.Period(self.start, freq="Q")
        end = pd.Period(self.end, freq="Q") if self.end is not None else None
        if end is not None and end < start:
            raise ValueError("Quarterly request end must not precede start.")
        if self.max_staleness_quarters < 0:
            raise ValueError("max_staleness_quarters must be non-negative.")
        policy = self.stale_policy.lower()
        if policy not in {"ignore", "warn", "raise"}:
            raise ValueError("stale_policy must be 'ignore', 'warn', or 'raise'.")
        object.__setattr__(self, "stale_policy", policy)
        if isinstance(self.indicators, tuple):
            INDICATOR_REGISTRY.select(
                frequency="Q", concepts=self.indicators, source="IMF"
            )
        if isinstance(self.oecd_indicators, tuple):
            INDICATOR_REGISTRY.select(
                frequency="Q", concepts=self.oecd_indicators, source="OECD"
            )
        for group in self.groups:
            resolve_areas(group)

    @classmethod
    def from_value(
        cls, value: "QuarterlyDataRequest | Mapping[str, Any] | None"
    ) -> "QuarterlyDataRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("QuarterlyDataRequest value must be a mapping or request.")
        return cls(**dict(value))

    def to_config(self) -> dict[str, Any]:
        return {
            "groups": list(self.groups),
            "indicators": self.indicators,
            "oecd_indicators": self.oecd_indicators,
            "start": str(self.start),
            "end": self.end,
            "use_source_cache": self.use_source_cache,
            "refresh_source_cache": self.refresh_source_cache,
            "max_staleness_quarters": self.max_staleness_quarters,
            "stale_policy": self.stale_policy,
        }


@dataclass(frozen=True)
class SourceStatus:
    """Machine-readable outcome for one provider in a data workflow."""

    source: str
    state: str
    dataset: str = ""
    rows: int = 0
    countries: int = 0
    first_period: object | None = None
    latest_period: object | None = None
    retrieved_at: datetime | None = None
    requested_concepts: tuple[str, ...] = ()
    returned_concepts: tuple[str, ...] = ()
    missing_concepts: tuple[str, ...] = ()
    requested_countries: tuple[str, ...] = ()
    returned_countries: tuple[str, ...] = ()
    missing_countries: tuple[str, ...] = ()
    coverage_ratio: float | None = None
    stale_series: int = 0
    message: str = ""

    @classmethod
    def from_panel(
        cls,
        source: str,
        panel: pd.DataFrame,
        *,
        dataset: str = "",
        state: str | None = None,
        message: str = "",
        retrieved_at: datetime | None = None,
        requested_concepts: Sequence[str] = (),
        requested_countries: Sequence[str] = (),
        freshness: pd.DataFrame | None = None,
    ) -> "SourceStatus":
        requested_concepts = tuple(dict.fromkeys(requested_concepts))
        requested_countries = tuple(dict.fromkeys(requested_countries))
        if panel.empty:
            missing_message = message or "No observations returned."
            return cls(
                source=source,
                state=state or "empty",
                dataset=dataset,
                retrieved_at=retrieved_at,
                requested_concepts=requested_concepts,
                missing_concepts=requested_concepts,
                requested_countries=requested_countries,
                missing_countries=requested_countries,
                coverage_ratio=(
                    0.0 if requested_concepts and requested_countries else None
                ),
                message=missing_message,
            )
        period = (
            panel["TIME_PERIOD"]
            if "TIME_PERIOD" in panel
            else panel.index.get_level_values("TIME_PERIOD")
        )
        area = (
            panel["REF_AREA"]
            if "REF_AREA" in panel
            else panel.index.get_level_values("REF_AREA")
        )
        metadata = {"REF_AREA", "TIME_PERIOD", "is_forecast"}
        returned_concepts = tuple(
            column
            for column in panel.columns
            if column not in metadata and panel[column].notna().any()
        )
        returned_countries = tuple(sorted(pd.Index(area).unique()))
        missing_concepts = tuple(
            concept
            for concept in requested_concepts
            if concept not in returned_concepts
        )
        missing_countries = tuple(
            country
            for country in requested_countries
            if country not in returned_countries
        )
        coverage_ratio: float | None = None
        if requested_concepts and requested_countries:
            available_pairs = 0
            for country in requested_countries:
                country_rows = (
                    panel.loc[panel["REF_AREA"] == country]
                    if "REF_AREA" in panel
                    else (
                        panel.loc[country]
                        if country in pd.Index(area)
                        else panel.iloc[0:0]
                    )
                )
                available_pairs += int(
                    sum(
                        concept in country_rows and country_rows[concept].notna().any()
                        for concept in requested_concepts
                    )
                )
            coverage_ratio = available_pairs / (
                len(requested_concepts) * len(requested_countries)
            )
        stale_series = 0
        if freshness is not None and not freshness.empty and "is_stale" in freshness:
            stale_series = int(freshness["is_stale"].fillna(False).sum())
        derived_state = state
        if derived_state is None:
            if (
                missing_concepts
                or missing_countries
                or (coverage_ratio is not None and coverage_ratio < 1.0)
            ):
                derived_state = "partial"
            elif stale_series:
                derived_state = "stale"
            else:
                derived_state = "ok"
        if not message:
            details = []
            if missing_concepts:
                details.append(f"missing concepts={list(missing_concepts)}")
            if missing_countries:
                details.append(f"missing countries={list(missing_countries)}")
            if stale_series:
                details.append(f"stale series={stale_series}")
            message = "; ".join(details)
        return cls(
            source=source,
            state=derived_state,
            dataset=dataset,
            rows=len(panel),
            countries=int(pd.Index(area).nunique()),
            first_period=period.min(),
            latest_period=period.max(),
            retrieved_at=retrieved_at,
            requested_concepts=requested_concepts,
            returned_concepts=returned_concepts,
            missing_concepts=missing_concepts,
            requested_countries=requested_countries,
            returned_countries=returned_countries,
            missing_countries=missing_countries,
            coverage_ratio=coverage_ratio,
            stale_series=stale_series,
            message=message,
        )


@dataclass(frozen=True)
class EconomicDataResult:
    """Common data and diagnostics returned by economic workflows."""

    frequency: str
    panel: pd.DataFrame
    enriched: pd.DataFrame
    source_panels: Mapping[str, pd.DataFrame]
    source_status: tuple[SourceStatus, ...]
    request: AnnualDataRequest | QuarterlyDataRequest
    actuals: pd.DataFrame | None = None
    projections: pd.DataFrame | None = None
    freshness: pd.DataFrame = field(default_factory=pd.DataFrame)
    provenance: pd.DataFrame = field(default_factory=pd.DataFrame)

    def status_table(self, *, detailed: bool = False) -> pd.DataFrame:
        """Return source outcomes in compact or fully detailed form."""
        table = pd.DataFrame([status.__dict__ for status in self.source_status])
        if detailed:
            return table
        compact = [
            "source",
            "dataset",
            "state",
            "rows",
            "countries",
            "first_period",
            "latest_period",
            "coverage_ratio",
            "stale_series",
            "retrieved_at",
            "message",
        ]
        return table.reindex(columns=compact)

    def provenance_table(self) -> pd.DataFrame:
        """Return normalized source-level provenance and coverage metadata."""
        columns = [
            "source",
            "dataset",
            "state",
            "retrieved_at",
            "first_period",
            "latest_period",
            "rows",
            "countries",
            "coverage_ratio",
            "requested_concepts",
            "returned_concepts",
            "missing_concepts",
            "requested_countries",
            "returned_countries",
            "missing_countries",
            "stale_series",
            "message",
        ]
        table = self.status_table(detailed=True)
        return table.reindex(columns=columns)

    def quality_report(self, contract, *, enriched: bool = True):
        """Evaluate this result against a reusable data-quality contract."""
        from macropy.data.core.quality import evaluate_data_quality

        data = self.enriched if enriched else self.panel
        return evaluate_data_quality(data, contract)

    def coverage_catalog(self) -> pd.DataFrame:
        """Return country × indicator availability for every workflow source."""
        from macropy.config.data.config_sources import source_configs
        from macropy.data.core.coverage import country_indicator_catalog

        areas = tuple(
            area for group in self.request.groups for area in resolve_areas(group)
        )
        requested = {
            status.source: status.requested_concepts for status in self.source_status
        }
        return country_indicator_catalog(
            self.source_panels,
            source_configs(self.frequency),
            frequency=self.frequency,
            countries=areas,
            requested_concepts=requested,
        )
