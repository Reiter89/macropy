"""Coverage and freshness diagnostics for economic source panels."""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

from macropy.data.core.periods import normalise_period

__all__ = ["quarterly_freshness_report"]


def quarterly_freshness_report(
    frame: pd.DataFrame,
    *,
    concepts: Optional[Iterable[str]] = None,
    reference_period: Optional[object] = None,
    max_staleness_quarters: int = 2,
    source: Optional[str] = None,
) -> pd.DataFrame:
    """Summarize coverage and publication lag for every country-series pair.

    By default, freshness is measured against the last completed calendar
    quarter, not the currently incomplete quarter.
    """
    columns = [
        "source",
        "REF_AREA",
        "CONCEPT",
        "first_period",
        "latest_period",
        "observations",
        "expected_observations",
        "coverage_ratio",
        "staleness_quarters",
        "is_stale",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    required = {"REF_AREA", "TIME_PERIOD"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Freshness frame is missing columns: {sorted(missing)}")

    reference = (
        normalise_period(reference_period, "Q")
        if reference_period is not None
        else pd.Period.now("Q") - 1
    )
    selected = list(
        concepts
        or [
            column
            for column in frame.columns
            if column not in {"REF_AREA", "TIME_PERIOD", "is_forecast"}
        ]
    )
    rows: list[dict[str, object]] = []
    for area, group in frame.groupby("REF_AREA", sort=True):
        for concept in selected:
            if concept not in group:
                observed = pd.DataFrame(columns=["TIME_PERIOD", concept])
            else:
                observed = group.loc[
                    group[concept].notna(), ["TIME_PERIOD", concept]
                ].copy()
            if observed.empty:
                rows.append(
                    {
                        "source": source,
                        "REF_AREA": area,
                        "CONCEPT": concept,
                        "first_period": pd.NaT,
                        "latest_period": pd.NaT,
                        "observations": 0,
                        "expected_observations": 0,
                        "coverage_ratio": 0.0,
                        "staleness_quarters": pd.NA,
                        "is_stale": True,
                    }
                )
                continue
            periods = pd.PeriodIndex(observed["TIME_PERIOD"], freq="Q")
            first, latest = periods.min(), periods.max()
            first_period = pd.Period(first, freq="Q")
            latest_period = pd.Period(latest, freq="Q")
            reference_period_value = pd.Period(str(reference), freq="Q")
            expected = latest_period.ordinal - first_period.ordinal + 1
            lag = max(0, reference_period_value.ordinal - latest_period.ordinal)
            rows.append(
                {
                    "source": source,
                    "REF_AREA": area,
                    "CONCEPT": concept,
                    "first_period": first_period,
                    "latest_period": latest_period,
                    "observations": len(observed),
                    "expected_observations": expected,
                    "coverage_ratio": len(observed) / expected,
                    "staleness_quarters": lag,
                    "is_stale": lag > max_staleness_quarters,
                }
            )
    return pd.DataFrame(rows, columns=columns)
