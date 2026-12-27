"""Frequency inference and defaults shared by economic analyses."""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = ["infer_panel_frequency", "period_distance", "ANALYSIS_DEFAULTS"]


ANALYSIS_DEFAULTS = {
    "A": {
        "growth_col": "NGDP_RPCH",
        "inflation_col": "PCPIPCH",
        "period_label": "year",
        "periods_per_year": 1,
    },
    "Q": {
        "growth_col": "NGDP_R_YOY_PCH",
        "inflation_col": "PCPI_YOY_PCH",
        "period_label": "quarter",
        "periods_per_year": 4,
    },
}


def infer_panel_frequency(panel: pd.DataFrame) -> str:
    """Infer annual or quarterly frequency from the TIME_PERIOD index level."""
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise ValueError("Expected a two-level (REF_AREA, TIME_PERIOD) panel.")
    periods = panel.index.get_level_values("TIME_PERIOD")
    if isinstance(periods, pd.PeriodIndex):
        if periods.freqstr.startswith("Q"):
            return "Q"
        raise ValueError(f"Unsupported panel period frequency: {periods.freqstr}")
    if pd.api.types.is_integer_dtype(periods):
        return "A"
    raise ValueError(
        "TIME_PERIOD must contain integer years or quarterly Period values."
    )


def period_distance(start: Any, end: Any) -> int:
    """Return the number of periods between two compatible labels."""
    if isinstance(start, pd.Period) and isinstance(end, pd.Period):
        if start.freqstr != end.freqstr:
            raise ValueError("Cannot compare periods with different frequencies.")
        return end.ordinal - start.ordinal
    return int(end) - int(start)
