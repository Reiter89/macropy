"""Tests for SummaryReport and RegimeDetector."""

import pandas as pd
import pytest

from macropy.analysis import RegimeDetector, SummaryReport
from macropy.data import PanelBuilder
from tests.economic._economic_helpers import make_tidy_df


@pytest.fixture
def panel():
    """10-year panel, 3 countries, 3 indicators."""
    return PanelBuilder().build(
        make_tidy_df(
            countries=("US", "DE", "FR"),
            years=range(2010, 2021),
            concepts=("NGDP_RPCH", "PCPIPCH", "LUR"),
        )
    )


@pytest.fixture
def growth_panel():
    """Panel with a controlled NGDP_RPCH series for regime testing."""
    rows = []
    # US: positive growth throughout
    for yr, g in zip(range(2010, 2016), [2.5, 2.0, 1.5, 3.0, 2.8, 2.1], strict=False):
        rows.append(
            {
                "REF_AREA": "US",
                "TIME_PERIOD": yr,
                "CONCEPT": "NGDP_RPCH",
                "value": g,
                "concept_label": "",
            }
        )
    # DE: recession in 2012â€“2013, then recovery
    for yr, g in zip(range(2010, 2016), [1.5, 1.0, -0.5, -1.0, 1.8, 2.0], strict=False):
        rows.append(
            {
                "REF_AREA": "DE",
                "TIME_PERIOD": yr,
                "CONCEPT": "NGDP_RPCH",
                "value": g,
                "concept_label": "",
            }
        )
    tidy = pd.DataFrame(rows)
    return PanelBuilder().build(tidy)


# ======================================================================
# SummaryReport
# ======================================================================


class TestSummaryReportInit:
    def test_accepts_valid_panel(self, panel):
        assert SummaryReport(panel) is not None

    def test_rejects_flat_dataframe(self):
        with pytest.raises(ValueError):
            SummaryReport(pd.DataFrame({"A": [1]}))


class TestSummaryReportBuild:
    def test_returns_dataframe(self, panel):
        result = SummaryReport(panel).build()
        assert isinstance(result, pd.DataFrame)

    def test_index_is_countries(self, panel):
        result = SummaryReport(panel).build(year=2020)
        assert set(result.index) == {"US", "DE", "FR"}

    def test_column_multiindex(self, panel):
        result = SummaryReport(panel).build(year=2020, indicators=["NGDP_RPCH"])
        assert isinstance(result.columns, pd.MultiIndex)

    def test_metric_levels(self, panel):
        result = SummaryReport(panel).build(year=2020, indicators=["NGDP_RPCH"])
        metrics = result.columns.get_level_values(1).unique().tolist()
        assert "value" in metrics
        assert "pct_rank" in metrics
        assert "zscore" in metrics

    def test_indicator_subset(self, panel):
        result = SummaryReport(panel).build(year=2020, indicators=["NGDP_RPCH"])
        assert list(result.columns.get_level_values(0).unique()) == ["NGDP_RPCH"]

    def test_ref_areas_subset(self, panel):
        result = SummaryReport(panel).build(year=2020, ref_areas=["US", "DE"])
        assert set(result.index) == {"US", "DE"}

    def test_pct_rank_between_0_and_100(self, panel):
        result = SummaryReport(panel).build(year=2020, indicators=["NGDP_RPCH"])
        ranks = result[("NGDP_RPCH", "pct_rank")].dropna()
        assert (ranks >= 0).all()
        assert (ranks <= 100).all()

    def test_latest_year_default(self, panel):
        report = SummaryReport(panel)
        assert report.latest_year() == 2020

    def test_available_years(self, panel):
        report = SummaryReport(panel)
        assert report.available_years() == list(range(2010, 2021))

    def test_change_column_present(self, panel):
        result = SummaryReport(panel).build(
            year=2020, indicators=["NGDP_RPCH"], lookback_years=3
        )
        metric_names = result.columns.get_level_values(1).unique().tolist()
        assert "change_3y" in metric_names


# ======================================================================
# RegimeDetector
# ======================================================================


class TestRegimeDetectorInit:
    def test_accepts_valid_panel(self, growth_panel):
        assert RegimeDetector(growth_panel) is not None

    def test_rejects_flat_dataframe(self):
        with pytest.raises(ValueError):
            RegimeDetector(pd.DataFrame({"A": [1]}))

    def test_rejects_missing_growth_col(self, growth_panel):
        with pytest.raises(ValueError):
            RegimeDetector(growth_panel, growth_col="NOT_REAL")


class TestRegimeDetectorDetect:
    def test_returns_series(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        assert isinstance(result, pd.Series)

    def test_multiindex(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        assert isinstance(result.index, pd.MultiIndex)

    def test_label_values(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        valid = {"expansion", "slowdown", "recession", "recovery", "unknown"}
        assert set(result.dropna()).issubset(valid)

    def test_recession_detected(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        de_labels = result.loc["DE"]
        # DE has negative growth in 2012 and 2013
        assert de_labels[2012] == "recession" or de_labels[2013] == "recession"

    def test_recovery_after_recession(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        de_labels = result.loc["DE"]
        # 2014 should be recovery (first year positive after recession)
        assert de_labels[2014] == "recovery"

    def test_us_mostly_positive(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        us_labels = result.loc["US"]
        positive = {"expansion", "recovery"}
        non_unknown = us_labels[us_labels != "unknown"]
        assert all(label in positive or label == "slowdown" for label in non_unknown)

    def test_first_year_unknown(self, growth_panel):
        result = RegimeDetector(growth_panel).detect()
        # First year has no prior â€” must be unknown
        for country in ["US", "DE"]:
            first_yr = growth_panel.loc[country].index.min()
            assert result.loc[(country, first_yr)] == "unknown"


class TestRegimeDetectorBinary:
    def test_binary_returns_series(self, growth_panel):
        result = RegimeDetector(growth_panel).detect_binary()
        assert set(result.unique()).issubset({0, 1})

    def test_broad_binary_returns_series(self, growth_panel):
        result = RegimeDetector(growth_panel).detect_broad_binary()
        assert set(result.unique()).issubset({0, 1})


class TestRegimeDetectorSummary:
    def test_summary_returns_dataframe(self, growth_panel):
        result = RegimeDetector(growth_panel).summary()
        assert isinstance(result, pd.DataFrame)

    def test_summary_columns_are_countries(self, growth_panel):
        result = RegimeDetector(growth_panel).summary()
        assert "US" in result.columns
        assert "DE" in result.columns
