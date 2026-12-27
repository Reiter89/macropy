"""Forecast-period utilities shared by time-series models."""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = ["future_periods"]


def future_periods(last_period: Any, horizon: int) -> list[Any]:
    """Generate future annual integers or quarterly ``Period`` values."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if isinstance(last_period, pd.Period):
        if not last_period.freqstr.startswith("Q"):
            raise ValueError(
                f"Only quarterly Period values are supported, got {last_period.freqstr}."
            )
        return [last_period + step for step in range(1, horizon + 1)]
    last_year = int(last_period)
    return list(range(last_year + 1, last_year + horizon + 1))
