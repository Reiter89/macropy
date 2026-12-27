"""Country-by-indicator coverage catalogues for economic source panels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from macropy.config.data.config_source_metadata import EconomicSourceConfig
from macropy.data.core.periods import normalise_frequency

__all__ = ["country_indicator_catalog"]

_KEYS = ("REF_AREA", "TIME_PERIOD")
_META = {"REF_AREA", "TIME_PERIOD", "is_forecast"}


def country_indicator_catalog(
    source_panels: Mapping[str, pd.DataFrame],
    source_configs: Mapping[str, EconomicSourceConfig],
    *,
    frequency: str,
    countries: Sequence[str] = (),
    requested_concepts: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Return explicit country × indicator coverage, including missing pairs.

    ``source_panels`` may contain either tidy key columns or canonical
    ``(REF_AREA, TIME_PERIOD)`` panels.  The catalogue never infers that an
    absent column is available: configured/requested concepts are emitted with
    zero observations for every requested country.
    """
    normalised_frequency = normalise_frequency(frequency)
    requested = requested_concepts or {}
    rows: list[dict[str, Any]] = []
    configured_countries = tuple(
        dict.fromkeys(str(country).upper() for country in countries)
    )

    for source, config in source_configs.items():
        panel = _flat_panel(source_panels.get(source, pd.DataFrame()))
        source_countries = (
            tuple(panel["REF_AREA"].dropna().astype(str).str.upper().unique())
            if "REF_AREA" in panel
            else ()
        )
        areas = configured_countries or source_countries
        configured = config.concepts_for(normalised_frequency)
        observed_columns = [column for column in panel.columns if column not in _META]
        concepts = tuple(
            dict.fromkeys((*requested.get(source, ()), *configured, *observed_columns))
        )
        for area in areas:
            country = (
                panel.loc[panel["REF_AREA"].astype(str).str.upper() == area]
                if not panel.empty
                else panel
            )
            for concept in concepts:
                series = (
                    country.loc[country[concept].notna(), ["TIME_PERIOD", concept]]
                    if concept in country
                    else pd.DataFrame()
                )
                observations = int(len(series))
                rows.append(
                    {
                        "source": source,
                        "REF_AREA": area,
                        "CONCEPT": concept,
                        "frequency": normalised_frequency,
                        "observations": observations,
                        "first_period": (
                            series["TIME_PERIOD"].min() if observations else pd.NA
                        ),
                        "latest_period": (
                            series["TIME_PERIOD"].max() if observations else pd.NA
                        ),
                        "is_available": observations > 0,
                        "is_configured": concept in configured,
                        "is_requested": concept in requested.get(source, ()),
                    }
                )
    return (
        pd.DataFrame(rows).sort_values(
            ["source", "REF_AREA", "CONCEPT"], ignore_index=True
        )
        if rows
        else pd.DataFrame(
            columns=[
                "source",
                "REF_AREA",
                "CONCEPT",
                "frequency",
                "observations",
                "first_period",
                "latest_period",
                "is_available",
                "is_configured",
                "is_requested",
            ]
        )
    )


def _flat_panel(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel.copy()
    if isinstance(panel.index, pd.MultiIndex) and set(_KEYS).issubset(
        panel.index.names
    ):
        return panel.reset_index()
    return panel.copy()
