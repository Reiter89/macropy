"""Tests for ComparativeAnalysis."""

import pandas as pd
import pytest

from macropy.analysis import ComparativeAnalysis
from macropy.data import PanelBuilder
from tests.economic._economic_helpers import make_tidy_df


@pytest.fixture
def panel():
    return PanelBuilder().build(
        make_tidy_df(
            countries=("US", "DE", "FR", "GB", "JP", "CA"),
            years=range(2010, 2021),
            concepts=("NGDP_RPCH", "GGXWDG_NGDP"),
        )
    )


class TestComparativeAnalysisInit:
    def test_accepts_valid_panel(self, panel):
        assert ComparativeAnalysis(panel) is not None

    def test_rejects_flat_dataframe(self):
        with pytest.raises(ValueError):
            ComparativeAnalysis(pd.DataFrame({"A": [1]}))


class TestGapAnalysis:
    def test_returns_dataframe(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.gap("US", ["US", "DE", "FR"], "NGDP_RPCH")
        assert isinstance(result, pd.DataFrame)

    def test_columns_present(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.gap("US", ["US", "DE", "FR"], "NGDP_RPCH")
        assert "country" in result.columns
        assert "group_benchmark" in result.columns
        assert "gap" in result.columns

    def test_gap_is_country_minus_benchmark(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.gap("US", ["US", "DE", "FR"], "NGDP_RPCH", benchmark="mean")
        for yr in result.index:
            expected = result.loc[yr, "country"] - result.loc[yr, "group_benchmark"]
            assert result.loc[yr, "gap"] == pytest.approx(expected, abs=0.01)

    def test_median_benchmark(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.gap("US", ["US", "DE", "FR"], "NGDP_RPCH", benchmark="median")
        assert result["gap"].notna().any()

    def test_invalid_benchmark_raises(self, panel):
        ca = ComparativeAnalysis(panel)
        with pytest.raises(ValueError):
            ca.gap("US", ["US", "DE"], "NGDP_RPCH", benchmark="mode")

    def test_named_group(self, panel):
        ca = ComparativeAnalysis(panel)
        # G7 includes US, DE, FR, GB, JP, CA â€” all in fixture
        result = ca.gap("US", "G7", "NGDP_RPCH")
        assert len(result) > 0

    def test_unknown_group_raises(self, panel):
        ca = ComparativeAnalysis(panel)
        with pytest.raises(KeyError):
            ca.gap("US", "NOT_A_GROUP", "NGDP_RPCH")


class TestRankOverTime:
    def test_returns_dataframe(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.rank_over_time(["US", "DE", "FR"], "NGDP_RPCH")
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_countries(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.rank_over_time(["US", "DE", "FR"], "NGDP_RPCH")
        assert set(result.columns) == {"US", "DE", "FR"}

    def test_rank_min_is_1(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.rank_over_time(["US", "DE", "FR"], "NGDP_RPCH")
        assert result.min().min() == 1

    def test_rank_max_equals_group_size(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.rank_over_time(["US", "DE", "FR"], "NGDP_RPCH")
        assert result.max().max() == 3


class TestSigmaConvergence:
    def test_returns_dataframe(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.sigma_convergence(["US", "DE", "FR"], "NGDP_RPCH")
        assert isinstance(result, pd.DataFrame)

    def test_has_std_mean_cv(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.sigma_convergence(["US", "DE", "FR"], "NGDP_RPCH")
        assert "std" in result.columns
        assert "mean" in result.columns
        assert "cv" in result.columns

    def test_std_non_negative(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.sigma_convergence(["US", "DE", "FR"], "NGDP_RPCH")
        assert (result["std"].dropna() >= 0).all()

    def test_cv_near_zero_mean_is_nan(self):
        """CV should be NaN (not inf) when the cross-sectional mean is ~0."""

        # Build a panel where the indicator is centred at zero across countries
        years = list(range(2010, 2016))
        countries = ["A", "B", "C"]
        rows = []
        for yr in years:
            for i, country in enumerate(countries):
                rows.append(
                    {
                        "REF_AREA": country,
                        "TIME_PERIOD": yr,
                        "CONCEPT": "IND",
                        "value": float(i) - 1.0,  # mean â‰ˆ 0
                        "concept_label": "IND",
                    }
                )
        tidy = pd.DataFrame(rows)
        zero_panel = PanelBuilder().build(tidy)
        ca = ComparativeAnalysis(zero_panel)
        result = ca.sigma_convergence(["A", "B", "C"], "IND")
        # All means are exactly 0 â†’ CV column should be all NaN, not inf
        assert not result["cv"].isin([float("inf"), float("-inf")]).any()


class TestGroupStats:
    def test_returns_dataframe(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.group_stats(["US", "DE", "FR"], "NGDP_RPCH")
        assert isinstance(result, pd.DataFrame)

    def test_single_year(self, panel):
        ca = ComparativeAnalysis(panel)
        result = ca.group_stats(["US", "DE", "FR"], "NGDP_RPCH", year=2015)
        assert "count" in result.index
