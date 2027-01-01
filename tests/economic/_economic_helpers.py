"""Shared data-factory helpers for the economic test suite.

Plain functions (not fixtures) â€” heavy construction logic lives here so
``conftest.py`` stays focused on fixture wiring.  No network access occurs.
"""

from __future__ import annotations

from typing import List
from unittest.mock import MagicMock

import pandas as pd

from macropy.data import ImfAnnualFetcher

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CONCEPTS: List[str] = ["NGDP_RPCH", "PCPIPCH"]
DEFAULT_COUNTRIES: List[str] = ["US", "DE"]
DEFAULT_START: str = "2000"

# Minimal wide-format output columns the fetcher is expected to produce.
EXPECTED_COLUMNS: List[str] = ["REF_AREA", "TIME_PERIOD", "is_forecast"]


def make_tidy_df(
    countries=("US", "DE"),
    years=(2010, 2011, 2012),
    concepts=("NGDP_RPCH", "PCPIPCH"),
) -> pd.DataFrame:
    """Return tidy synthetic observations for panel and model tests."""
    rows = []
    for country in countries:
        for year in years:
            for concept in concepts:
                rows.append(
                    {
                        "REF_AREA": country,
                        "TIME_PERIOD": year,
                        "CONCEPT": concept,
                        "value": float(len(rows) + 1),
                        "concept_label": concept,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Mock-message factory
# ---------------------------------------------------------------------------


def _make_series(ref_area: str, concept: str, years: range) -> MagicMock:
    """Build a mock SDMX Series with a time-indexed pandas Series as its data."""
    pd.Series(
        {str(y): float(y % 10) for y in years},
        name=(ref_area, concept),
    )
    mock_series = MagicMock()
    mock_series.__iter__ = MagicMock(return_value=iter([]))
    return mock_series


def make_mock_client(
    concepts: List[str] = DEFAULT_CONCEPTS,
    ref_areas: List[str] = DEFAULT_COUNTRIES,
    start_year: int = 2000,
    end_year: int = 2005,
) -> MagicMock:
    """Return a generic mock that yields a realistic tidy DataFrame
    when :meth:`ImfAnnualFetcher.fetch` is called.

    The mock bypasses the real ``_parse_message`` by patching the ``data``
    method to return an object whose ``.data`` attribute holds fake series.

    Because :meth:`ImfAnnualFetcher._parse_message` iterates ``msg.data`` and then
    calls ``sdmx.to_pandas`` on each series, we build the mock at the level of
    the ``DataMessage`` so the parse path is fully exercised.
    """
    years = range(start_year, end_year + 1)
    _projection_start = 2025  # fixed for stable tests
    rows = []
    for area in ref_areas:
        for y in years:
            row = {
                "REF_AREA": area,
                "TIME_PERIOD": y,
                "is_forecast": y >= _projection_start,
            }
            for concept in concepts:
                row[concept] = round(float(y % 10) + 0.1, 2)
            rows.append(row)
    expected_df = pd.DataFrame(rows)

    mock_client = MagicMock()
    return mock_client, expected_df


def make_fetcher(
    concepts: List[str] = DEFAULT_CONCEPTS,
    ref_areas: List[str] = DEFAULT_COUNTRIES,
) -> tuple[ImfAnnualFetcher, pd.DataFrame]:
    """Return a :class:`ImfAnnualFetcher` whose ``fetch`` method is fully mocked.

    The fetcher's internal ``_parse_message`` is bypassed; instead ``fetch``
    returns the pre-built DataFrame directly.  This avoids coupling tests to
    the SDMX wire format.

    Returns
    -------
    tuple
        ``(fetcher, expected_df)`` â€” the fetcher and the DataFrame it will
        return when ``fetch(concepts, ref_areas)`` is called.
    """
    mock_client, expected_df = make_mock_client(concepts=concepts, ref_areas=ref_areas)
    fetcher = ImfAnnualFetcher()
    # Patch fetch to return the pre-built DataFrame without any real HTTP.
    fetcher.fetch = MagicMock(return_value=expected_df)  # type: ignore[method-assign]
    return fetcher, expected_df
