"""Tests for ``macropy.imf``.

Covers
------
- ``ImfAnnualFetcher`` instantiation
- ``fetch()`` argument validation (empty concepts / ref_areas)
- ``indicators`` property
- Config constants (source ID, dataset ID, frequency, dimension names)
"""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.config.data.fetchers.imf.config_imf_annual import (
    IMF_ALL_INDICATORS,
    IMF_DATASET_ID,
    IMF_DEFAULT_FREQUENCY,
    IMF_SOURCE_ID,
)
from macropy.data import ImfAnnualFetcher
from tests.economic._economic_helpers import (
    DEFAULT_CONCEPTS,
    DEFAULT_COUNTRIES,
)

# ===========================================================================
# 1. Config sanity checks
# ===========================================================================


class TestConfig:
    """Basic sanity checks on config constants."""

    def test_source_id_is_string(self) -> None:
        assert isinstance(IMF_SOURCE_ID, str)
        assert IMF_SOURCE_ID  # not empty

    def test_dataset_id_is_imf_dataflow(self) -> None:
        assert IMF_DATASET_ID == "WEO"

    def test_frequency_is_annual(self) -> None:
        """IMF is an annual dataset â€” frequency must never be quarterly."""
        assert IMF_DEFAULT_FREQUENCY == "A"

    def test_dimension_names_has_required_keys(self) -> None:
        assert ImfAnnualFetcher().get_dimensions() == ["REF_AREA", "CONCEPT", "FREQ"]

    def test_indicators_is_non_empty_dict(self) -> None:
        assert isinstance(IMF_ALL_INDICATORS, dict)
        assert len(IMF_ALL_INDICATORS) > 0

    def test_indicators_contains_gdp_growth(self) -> None:
        assert "NGDP_RPCH" in IMF_ALL_INDICATORS

    def test_indicators_contains_inflation(self) -> None:
        assert "PCPIPCH" in IMF_ALL_INDICATORS


# ===========================================================================
# 2. ImfAnnualFetcher instantiation
# ===========================================================================


class TestInstantiation:
    """ImfAnnualFetcher constructor contract."""

    def test_creates_instance(self) -> None:
        fetcher = ImfAnnualFetcher()
        assert isinstance(fetcher, ImfAnnualFetcher)

    def test_source_name(self) -> None:
        fetcher = ImfAnnualFetcher()
        assert fetcher.source_name == "IMF"

    def test_get_dimensions_returns_expected_keys(self) -> None:
        fetcher = ImfAnnualFetcher()
        dims = fetcher.get_dimensions()
        assert "REF_AREA" in dims
        assert "CONCEPT" in dims
        assert "FREQ" in dims

    def test_indicators_property_returns_copy(self) -> None:
        fetcher = ImfAnnualFetcher()
        result = fetcher.indicators
        result["FAKE"] = (
            "fake"  # mutating the returned dict must not affect the original
        )
        assert "FAKE" not in fetcher.indicators


# ===========================================================================
# 3. fetch() argument validation
# ===========================================================================


class TestFetchArgumentValidation:
    """fetch() raises ValueError for invalid arguments."""

    def test_empty_concepts_raises(self, fetcher: ImfAnnualFetcher) -> None:
        with pytest.raises(ValueError, match="concepts"):
            fetcher.fetch(concepts=[], ref_areas=DEFAULT_COUNTRIES)

    def test_empty_ref_areas_raises(self, fetcher: ImfAnnualFetcher) -> None:
        with pytest.raises(ValueError, match="ref_areas"):
            fetcher.fetch(concepts=DEFAULT_CONCEPTS, ref_areas=[])


# ===========================================================================
# 4. fetch() DataMapper forwarding
# ===========================================================================

_EMPTY_DF = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "is_forecast"])


# ===========================================================================
# 5. fetch() end-to-end with mocked fetch
# ===========================================================================


class TestFetchEndToEnd:
    """Integration-style test using fully mocked fetch() return value."""

    def test_returns_dataframe(self, fetcher_with_data: tuple) -> None:
        fetcher, _ = fetcher_with_data
        result = fetcher.fetch(concepts=DEFAULT_CONCEPTS, ref_areas=DEFAULT_COUNTRIES)
        assert isinstance(result, pd.DataFrame)

    def test_dataframe_has_expected_rows(self, fetcher_with_data: tuple) -> None:
        fetcher, expected = fetcher_with_data
        result = fetcher.fetch(concepts=DEFAULT_CONCEPTS, ref_areas=DEFAULT_COUNTRIES)
        assert len(result) == len(expected)

    def test_dataframe_contains_all_requested_countries(
        self, fetcher_with_data: tuple
    ) -> None:
        fetcher, _ = fetcher_with_data
        result = fetcher.fetch(concepts=DEFAULT_CONCEPTS, ref_areas=DEFAULT_COUNTRIES)
        for country in DEFAULT_COUNTRIES:
            assert country in result["REF_AREA"].values

    def test_dataframe_contains_all_requested_concepts(
        self, fetcher_with_data: tuple
    ) -> None:
        fetcher, _ = fetcher_with_data
        result = fetcher.fetch(concepts=DEFAULT_CONCEPTS, ref_areas=DEFAULT_COUNTRIES)
        for concept in DEFAULT_CONCEPTS:
            assert concept in result.columns
