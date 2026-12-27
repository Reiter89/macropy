"""Tests for BaseFetcher and SourceRegistry."""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.data.core.base_fetcher import BaseFetcher, SourceRegistry
from macropy.data.storage.cache import LocalCache
from macropy.data.orchestration.dataset_annual import AnnualDataset
from macropy.data.orchestration.fetcher_annual import AnnualFetcher
from macropy.data.fetchers.bis.fetcher_bis import BisFetcher
from macropy.data.fetchers.oecd.fetcher_oecd import OecdFetcher

# ===========================================================================
# BaseFetcher
# ===========================================================================


class ConcreteTestFetcher(BaseFetcher):
    """Minimal concrete fetcher for testing the abstract base."""

    @property
    def source_name(self) -> str:
        return "TEST"

    def fetch(self, concepts, ref_areas=None, start_period=None, end_period=None):
        df = pd.DataFrame(
            {
                "REF_AREA": ["US", "DE"],
                "TIME_PERIOD": [2020, 2020],
                "INDICATOR": [1.0, 2.0],
            }
        )
        self.validate_output(df)
        return df


class StaticBisSubFetcher(BaseFetcher):
    """Small stand-in for one BIS dataset fetcher."""

    def __init__(self, source_name: str, concept: str, value: float):
        self._source_name = source_name
        self._concept = concept
        self._value = value

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch(self, concepts, ref_areas=None, start_period=None, end_period=None):
        concept = concepts[0] if concepts else self._concept
        df = pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": [2020],
                concept: [self._value],
            }
        )
        self.validate_output(df)
        return df


class TestBaseFetcher:
    def test_instantiation(self):
        f = ConcreteTestFetcher()
        assert f.source_name == "TEST"

    def test_fetch_returns_dataframe(self):
        f = ConcreteTestFetcher()
        df = f.fetch(["INDICATOR"])
        assert isinstance(df, pd.DataFrame)
        assert "REF_AREA" in df.columns
        assert "TIME_PERIOD" in df.columns

    def test_validate_missing_ref_area(self):
        f = ConcreteTestFetcher()
        bad = pd.DataFrame({"TIME_PERIOD": [2020], "X": [1.0]})
        with pytest.raises(ValueError, match="REF_AREA"):
            f.validate_output(bad)

    def test_validate_missing_time_period(self):
        f = ConcreteTestFetcher()
        bad = pd.DataFrame({"REF_AREA": ["US"], "X": [1.0]})
        with pytest.raises(ValueError, match="TIME_PERIOD"):
            f.validate_output(bad)

    def test_validate_nan_ref_area(self):
        f = ConcreteTestFetcher()
        bad = pd.DataFrame({"REF_AREA": [None], "TIME_PERIOD": [2020]})
        with pytest.raises(ValueError, match="NaN"):
            f.validate_output(bad)

    def test_validate_duplicate_panel_key(self):
        f = ConcreteTestFetcher()
        bad = pd.DataFrame(
            {
                "REF_AREA": ["US", "US"],
                "TIME_PERIOD": [2020, 2020],
                "X": [1.0, 2.0],
            }
        )
        with pytest.raises(ValueError, match="duplicate"):
            f.validate_output(bad)

    def test_validate_non_numeric_concept(self):
        f = ConcreteTestFetcher()
        bad = pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": [2020],
                "X": ["bad"],
            }
        )
        with pytest.raises(ValueError, match="numeric"):
            f.validate_output(bad)

    def test_validate_non_integer_year(self):
        f = ConcreteTestFetcher()
        bad = pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": ["2020Q1"],
                "X": [1.0],
            }
        )
        with pytest.raises(ValueError, match="integer-like"):
            f.validate_output(bad)

    def test_normalise_area_codes(self):
        f = ConcreteTestFetcher()
        df = pd.DataFrame({"REF_AREA": [" us ", " de "]})
        result = f.normalise_area_codes(df)
        assert result["REF_AREA"].tolist() == ["US", "DE"]

    def test_repr(self):
        f = ConcreteTestFetcher()
        assert "ConcreteTestFetcher" in repr(f)
        assert "TEST" in repr(f)


class TestBisFetcher:
    def test_source_name(self):
        fetcher = BisFetcher()
        assert fetcher.source_name == "BIS"

    def test_merges_source_specific_results(self):
        fetcher = BisFetcher()
        fetcher._sub_fetchers = {
            "BIS_POLICY_RATE": StaticBisSubFetcher(
                "BIS_POLICY_RATE", "CB_POLICY_RATE", 1.0
            ),
            "BIS_CREDIT": StaticBisSubFetcher("BIS_CREDIT", "CREDIT_TO_GDP", 2.0),
        }

        result = fetcher.fetch(
            concepts=["CB_POLICY_RATE", "CREDIT_TO_GDP"],
            ref_areas=["US"],
            start_period="2020",
            end_period="2020",
        )

        assert result.loc[0, "CB_POLICY_RATE"] == 1.0
        assert result.loc[0, "CREDIT_TO_GDP"] == 2.0


class TestOecdFetcher:
    def test_source_name(self):
        fetcher = OecdFetcher()
        assert fetcher.source_name == "OECD"


class TestDatasetDescribe:
    def test_describe_registered_source_panels(self, capsys):
        index = pd.MultiIndex.from_tuples(
            [("US", 2020), ("DE", 2021)],
            names=["REF_AREA", "TIME_PERIOD"],
        )
        imf_panel = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0]}, index=index)
        bis_panel = pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": [2020],
                "CB_POLICY_RATE": [5.0],
            }
        )
        oecd_panel = pd.DataFrame(
            {
                "REF_AREA": ["DE"],
                "TIME_PERIOD": [2021],
                "GOV_BOND_YIELD_LT": [2.0],
            }
        )
        full_panel = imf_panel.join(
            bis_panel.set_index(["REF_AREA", "TIME_PERIOD"]),
            how="left",
        )

        dataset = object.__new__(AnnualDataset)
        dataset._source_panels = {}
        dataset._full_panel = None
        dataset.register_source_panels(
            {"IMF": imf_panel, "BIS": bis_panel, "OECD": oecd_panel},
            full_panel=full_panel,
        )

        dataset.describe()
        out = capsys.readouterr().out

        assert "AnnualDataset" in out
        assert "IMF" in out
        assert "BIS" in out
        assert "OECD" in out
        assert "FULL" in out
        assert "Indicators (1): ['CB_POLICY_RATE']" in out
        assert "Countries : 2" in out
        assert "Years     : 2020-2021 (2 years)" in out

    def test_describe_as_frame(self):
        panel = pd.DataFrame(
            {"NGDP_RPCH": [1.0]},
            index=pd.MultiIndex.from_tuples(
                [("US", 2020)],
                names=["REF_AREA", "TIME_PERIOD"],
            ),
        )
        dataset = object.__new__(AnnualDataset)
        dataset._source_panels = {"IMF": panel}
        dataset._full_panel = panel

        summary = dataset.describe(as_frame=True)

        assert list(summary["source"]) == ["IMF", "FULL"]
        assert summary.loc[0, "indicator_count"] == 1
        assert summary.loc[0, "country_count"] == 1


class TestLocalCacheSourceKeys:
    def test_source_key_is_deterministic(self):
        left = LocalCache.source_key(
            "BIS", ["DE", "US"], ["CREDIT_GAP", "CB_POLICY_RATE"], "1990", None
        )
        right = LocalCache.source_key(
            "BIS", ["US", "DE"], ["CB_POLICY_RATE", "CREDIT_GAP"], "1990", None
        )
        assert left == right
        assert left.startswith("source_BIS_1990_latest_")


class TestAnnualFetcherLifecycle:
    def test_auto_run_false_defers_fetch(self):
        fetcher = AnnualFetcher(auto_run=False)
        with pytest.raises(RuntimeError, match="run"):
            _ = fetcher.enriched


# ===========================================================================
# SourceRegistry
# ===========================================================================


class TestSourceRegistry:
    def test_register_and_retrieve(self):
        reg = SourceRegistry()
        f = ConcreteTestFetcher()
        reg.register(f)
        assert reg["TEST"] is f

    def test_available_sorted(self):
        reg = SourceRegistry()
        reg.register(ConcreteTestFetcher())
        assert "TEST" in reg.available

    def test_missing_key_raises(self):
        reg = SourceRegistry()
        with pytest.raises(KeyError, match="NONEXISTENT"):
            _ = reg["NONEXISTENT"]

    def test_repr(self):
        reg = SourceRegistry()
        assert "SourceRegistry" in repr(reg)
