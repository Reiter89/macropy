"""Point-in-time availability masks for publication-lag-safe analysis."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from macropy.analysis.economic.frequency import infer_panel_frequency, period_distance
from macropy.config.data.config_sources import (
    release_lags as configured_release_lags,
)
from macropy.data.core.periods import normalise_period

__all__ = ["apply_release_lags", "availability_report"]


def apply_release_lags(
    panel: pd.DataFrame,
    as_of_period: Any,
    release_lags: Mapping[str, int] | None = None,
    *,
    default_lag: int = 0,
) -> pd.DataFrame:
    """Mask values unavailable at an historical as-of period.

    Lags are measured in panel periods. For a quarterly panel, lag ``1``
    means an observation for Q1 first becomes usable in Q2.
    """
    frequency = infer_panel_frequency(panel)
    lags = (
        dict(release_lags)
        if release_lags is not None
        else configured_release_lags(frequency)
    )
    as_of = normalise_period(as_of_period, frequency)
    result = panel.copy()
    periods = result.index.get_level_values("TIME_PERIOD")
    for concept in result.columns:
        lag = int(lags.get(concept, default_lag))
        if lag < 0:
            raise ValueError(f"Release lag for '{concept}' must be non-negative.")
        available = [period_distance(period, as_of) >= lag for period in periods]
        result.loc[~pd.Series(available, index=result.index), concept] = pd.NA
    return result


def availability_report(
    panel: pd.DataFrame,
    as_of_period: Any,
    release_lags: Mapping[str, int] | None = None,
    *,
    default_lag: int = 0,
) -> pd.DataFrame:
    """Report how many non-null values an as-of mask removes per concept."""
    frequency = infer_panel_frequency(panel)
    lags = (
        dict(release_lags)
        if release_lags is not None
        else configured_release_lags(frequency)
    )
    masked = apply_release_lags(panel, as_of_period, lags, default_lag=default_lag)
    rows = []
    for concept in panel.columns:
        before = int(panel[concept].notna().sum())
        after = int(masked[concept].notna().sum())
        rows.append(
            {
                "CONCEPT": concept,
                "release_lag_periods": int(lags.get(concept, default_lag)),
                "observations_before": before,
                "observations_available": after,
                "observations_masked": before - after,
            }
        )
    return pd.DataFrame(rows)
