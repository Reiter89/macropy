"""Semantic resampling rules for macroeconomic observations."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from macropy.config.data.config_sources import (
    aggregation_rules as configured_aggregation_rules,
)
from macropy.data.core.periods import normalise_frequency, normalise_periods

__all__ = ["aggregate_daily_market_prices", "aggregate_observations"]


def aggregate_daily_market_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Build quarter-end closes and consecutive-quarter simple returns.

    The final available trading-day close in each calendar quarter becomes the
    quarter-end close. Returns are percentages and are emitted only when the
    preceding calendar quarter is present in the input.
    """
    columns = [
        "symbol",
        "quarter",
        "quarter_end_date",
        "quarter_end_close",
        "quarterly_return_percent",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    required = {"symbol", "date", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Daily market data is missing required columns: {sorted(missing)}"
        )
    daily = frame.loc[:, ["symbol", "date", "close"]].copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    if daily["date"].isna().any():
        raise ValueError("Daily market data contains invalid dates.")
    daily["close"] = pd.to_numeric(daily["close"], errors="coerce")
    daily = daily.dropna(subset=["close"]).sort_values(["symbol", "date"])
    daily["quarter"] = daily["date"].dt.to_period("Q")
    quarter_end = (
        daily.groupby(["symbol", "quarter"], as_index=False, observed=True)
        .agg(quarter_end_date=("date", "max"), quarter_end_close=("close", "last"))
        .sort_values(["symbol", "quarter"])
        .reset_index(drop=True)
    )
    quarter_end["quarterly_return_percent"] = float("nan")
    for _, positions in quarter_end.groupby("symbol", sort=False).groups.items():
        rows = list(positions)
        quarter_index = pd.PeriodIndex(quarter_end.loc[rows, "quarter"], freq="Q")
        consecutive = pd.Series(quarter_index.asi8).diff().eq(1).to_numpy()
        closes = quarter_end.loc[rows, "quarter_end_close"]
        returns = closes.pct_change(fill_method=None) * 100
        quarter_end.loc[rows, "quarterly_return_percent"] = returns.where(
            consecutive
        ).to_numpy()
    quarter_end["quarter"] = quarter_end["quarter"].astype(str)
    quarter_end["quarter_end_date"] = quarter_end["quarter_end_date"].dt.strftime(
        "%Y-%m-%d"
    )
    return quarter_end.loc[:, columns]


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
