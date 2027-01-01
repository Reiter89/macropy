"""Semantic resampling rules for macroeconomic observations."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from macropy.config.data.config_sources import (
    aggregation_rules as configured_aggregation_rules,
)
from macropy.data.core.periods import normalise_frequency, normalise_periods

__all__ = ["aggregate_observations"]


def aggregate_observations(
    frame: pd.DataFrame,
    target_frequency: str,
    *,
    source_frequency: str,
    rules: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Aggregate a wide country-period frame using concept-specific semantics.

    Supported rules are ``last``, ``mean``, and ``sum``. Missing rules default
    to ``mean`` for rates/indices; callers should provide ``sum`` explicitly
    for flow concepts.
    """
    source_frequency = normalise_frequency(source_frequency)
    target_frequency = normalise_frequency(target_frequency)
    order = {"M": 3, "Q": 2, "A": 1}
    if order[target_frequency] > order[source_frequency]:
        raise ValueError("Upsampling is not supported by aggregate_observations().")
    if frame.empty or target_frequency == source_frequency:
        result = frame.copy()
        if not result.empty:
            result["TIME_PERIOD"] = normalise_periods(
                result["TIME_PERIOD"], target_frequency
            )
        return result

    result = frame.copy()
    periods = normalise_periods(result["TIME_PERIOD"], source_frequency)
    period_index = pd.PeriodIndex(periods)
    result["TIME_PERIOD"] = (
        period_index.asfreq("Q") if target_frequency == "Q" else period_index.year
    )
    concepts = [
        c for c in result.columns if c not in {"REF_AREA", "TIME_PERIOD", "is_forecast"}
    ]
    registry_frequency = "Q" if source_frequency in {"M", "Q"} else "A"
    configured = {
        **configured_aggregation_rules(registry_frequency),
        **dict(rules or {}),
    }
    aggregations = {c: configured.get(c, "mean") for c in concepts}
    if "is_forecast" in result:
        aggregations["is_forecast"] = "max"
    return (
        result.groupby(["REF_AREA", "TIME_PERIOD"], as_index=False, observed=True)
        .agg(aggregations)
        .sort_values(["REF_AREA", "TIME_PERIOD"])
        .reset_index(drop=True)
    )
