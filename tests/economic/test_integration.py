"""Integration test: ImfAnnualFetcher â†’ PanelBuilder â†’ LocalCache â†’ PanelStore.

Verifies that the full data-acquisition chain works end-to-end with no
live network access â€” the ImfAnnualFetcher is replaced by the shared mock helper.
"""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.data import LocalCache, PanelBuilder, PanelStore
from tests.economic._economic_helpers import (
    DEFAULT_CONCEPTS,
    DEFAULT_COUNTRIES,
    make_fetcher,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_panel() -> pd.DataFrame:
    """Build a small panel from the mock fetcher."""
    fetcher, _ = make_fetcher()
    tidy = fetcher.fetch(concepts=DEFAULT_CONCEPTS, ref_areas=DEFAULT_COUNTRIES)
    return PanelBuilder().build(tidy)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFetchToPanelChain:
    """ImfAnnualFetcher â†’ PanelBuilder produces a valid MultiIndex panel."""

    def test_panel_has_multiindex(self):
        panel = _make_panel()
        assert isinstance(panel.index, pd.MultiIndex)

    def test_panel_has_two_levels(self):
        panel = _make_panel()
        assert panel.index.nlevels == 2

    def test_panel_level_names(self):
        panel = _make_panel()
        assert "REF_AREA" in panel.index.names
        assert "TIME_PERIOD" in panel.index.names

    def test_panel_contains_expected_countries(self):
        panel = _make_panel()
        countries = set(panel.index.get_level_values("REF_AREA"))
        assert set(DEFAULT_COUNTRIES).issubset(countries)

    def test_panel_contains_expected_indicators(self):
        panel = _make_panel()
        for indicator in DEFAULT_CONCEPTS:
            assert indicator in panel.columns

    def test_panel_no_all_nan_rows(self):
        panel = _make_panel()
        # Every row should have at least one non-NaN value
        assert not panel.isna().all(axis=1).any()


class TestLocalCacheRoundTrip:
    """PanelBuilder â†’ LocalCache.save() â†’ LocalCache.load() preserves data."""

    def test_round_trip_shape(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "integration_test")
        loaded = cache.load("integration_test")
        assert loaded.shape == panel.shape

    def test_round_trip_values(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "integration_test")
        loaded = cache.load("integration_test")
        pd.testing.assert_frame_equal(panel, loaded)

    def test_round_trip_index(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "integration_test")
        loaded = cache.load("integration_test")
        assert list(loaded.index.names) == list(panel.index.names)

    def test_overwrite_false_raises(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "dup")
        with pytest.raises(FileExistsError):
            cache.save(panel, "dup", overwrite=False)

    def test_load_missing_raises(self, tmp_path):
        cache = LocalCache(cache_dir=tmp_path)
        with pytest.raises(FileNotFoundError):
            cache.load("does_not_exist")


class TestPanelStoreFromCache:
    """Full chain: fetch â†’ build â†’ cache â†’ PanelStore slicing."""

    def test_store_countries_match_panel(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "store_test")
        loaded = cache.load("store_test")
        store = PanelStore(loaded)
        assert set(store.countries) == set(DEFAULT_COUNTRIES)

    def test_store_indicators_match_concepts(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "store_test")
        loaded = cache.load("store_test")
        store = PanelStore(loaded)
        for concept in DEFAULT_CONCEPTS:
            assert concept in store.indicators

    def test_country_slice_returns_dataframe(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "store_test")
        loaded = cache.load("store_test")
        store = PanelStore(loaded)
        result = store.country("US")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_full_returns_same_panel(self, tmp_path):
        panel = _make_panel()
        cache = LocalCache(cache_dir=tmp_path)
        cache.save(panel, "store_test")
        loaded = cache.load("store_test")
        store = PanelStore(loaded)
        pd.testing.assert_frame_equal(store.full(), loaded)
