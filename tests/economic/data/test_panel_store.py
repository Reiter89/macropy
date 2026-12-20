"""Tests for PanelStore â€” slicing API over the canonical panel."""

import pandas as pd
import pytest

from macropy.data import PanelStore


class TestPanelStoreInit:
    def test_accepts_valid_panel(self, panel_df):
        store = PanelStore(panel_df)
        assert store is not None

    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"A": [1, 2]})
        with pytest.raises(ValueError):
            PanelStore(flat)

    def test_rejects_single_level_index(self, panel_df):
        bad = panel_df.reset_index(level=0, drop=True)
        with pytest.raises(ValueError):
            PanelStore(bad)


class TestPanelStoreProperties:
    def test_countries_sorted(self, panel_df):
        store = PanelStore(panel_df)
        assert store.countries == sorted(store.countries)

    def test_countries_content(self, panel_df):
        store = PanelStore(panel_df)
        assert set(store.countries) == {"US", "DE"}

    def test_years_sorted(self, panel_df):
        store = PanelStore(panel_df)
        assert store.years == sorted(store.years)

    def test_years_content(self, panel_df):
        store = PanelStore(panel_df)
        assert set(store.years) == {2010, 2011, 2012}

    def test_indicators_content(self, panel_df):
        store = PanelStore(panel_df)
        assert set(store.indicators) == {"NGDP_RPCH", "PCPIPCH"}

    def test_panel_property_returns_dataframe(self, panel_df):
        store = PanelStore(panel_df)
        assert isinstance(store.panel, pd.DataFrame)


class TestPanelStoreCountry:
    def test_returns_dataframe(self, panel_df):
        store = PanelStore(panel_df)
        result = store.country("US")
        assert isinstance(result, pd.DataFrame)

    def test_single_level_index(self, panel_df):
        store = PanelStore(panel_df)
        assert not isinstance(store.country("US").index, pd.MultiIndex)

    def test_index_is_time_period(self, panel_df):
        store = PanelStore(panel_df)
        assert store.country("US").index.name == "TIME_PERIOD"

    def test_row_count(self, panel_df):
        store = PanelStore(panel_df)
        # 3 years in default fixture
        assert len(store.country("DE")) == 3

    def test_unknown_country_raises(self, panel_df):
        store = PanelStore(panel_df)
        with pytest.raises(KeyError):
            store.country("XX")


class TestPanelStoreGroup:
    def test_list_input(self, panel_df):
        store = PanelStore(panel_df)
        result = store.group(["US", "DE"])
        assert set(result.index.get_level_values(0)) == {"US", "DE"}

    def test_named_group_g7(self, panel_df):
        """G7 contains US and DE; only those two are in the fixture panel."""
        store = PanelStore(panel_df)
        result = store.group("G7")
        # Only the countries actually in the panel are returned.
        assert len(result) > 0

    def test_unknown_group_name_raises(self, panel_df):
        store = PanelStore(panel_df)
        with pytest.raises(KeyError):
            store.group("NOT_A_GROUP")

    def test_no_overlap_raises(self, panel_df):
        store = PanelStore(panel_df)
        with pytest.raises(KeyError):
            store.group(["ZZ", "XX"])


class TestPanelStoreSnapshot:
    def test_returns_dataframe(self, panel_df):
        store = PanelStore(panel_df)
        result = store.snapshot(2010)
        assert isinstance(result, pd.DataFrame)

    def test_single_level_index(self, panel_df):
        store = PanelStore(panel_df)
        assert not isinstance(store.snapshot(2010).index, pd.MultiIndex)

    def test_row_count(self, panel_df):
        # 2 countries in fixture
        store = PanelStore(panel_df)
        assert len(store.snapshot(2010)) == 2

    def test_unknown_year_raises(self, panel_df):
        store = PanelStore(panel_df)
        with pytest.raises(KeyError):
            store.snapshot(1800)


class TestPanelStoreIndicator:
    def test_returns_single_column(self, panel_df):
        store = PanelStore(panel_df)
        result = store.indicator("NGDP_RPCH")
        assert list(result.columns) == ["NGDP_RPCH"]

    def test_preserves_multiindex(self, panel_df):
        store = PanelStore(panel_df)
        assert isinstance(store.indicator("NGDP_RPCH").index, pd.MultiIndex)

    def test_unknown_indicator_raises(self, panel_df):
        store = PanelStore(panel_df)
        with pytest.raises(KeyError):
            store.indicator("NOT_REAL")


class TestPanelStoreWindow:
    def test_filters_years(self, panel_df):
        store = PanelStore(panel_df)
        result = store.window(2010, 2011)
        years = result.index.get_level_values(1).unique()
        assert set(years) == {2010, 2011}

    def test_all_countries_preserved(self, panel_df):
        store = PanelStore(panel_df)
        result = store.window(2010, 2011)
        assert set(result.index.get_level_values(0)) == {"US", "DE"}


class TestPanelStoreFull:
    def test_returns_full_panel(self, panel_df):
        store = PanelStore(panel_df)
        pd.testing.assert_frame_equal(store.full(), panel_df)
