"""Tests for DerivedIndicators and FeatureMatrixPreparer."""

import pandas as pd
import pytest

from macropy.analysis.transformation import DerivedIndicators, FeatureMatrixPreparer
from macropy.data import PanelBuilder
from tests.economic._economic_helpers import make_tidy_df


@pytest.fixture
def panel():
    return PanelBuilder().build(make_tidy_df(years=range(2000, 2015)))


# ======================================================================
# DerivedIndicators
# ======================================================================


class TestDerivedIndicatorsInit:
    def test_accepts_valid_panel(self, panel):
        di = DerivedIndicators(panel)
        assert di is not None

    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"A": [1, 2]})
        with pytest.raises(ValueError):
            DerivedIndicators(flat)


class TestDerivedIndicatorsAddLags:
    def test_adds_lag_column(self, panel):
        result = DerivedIndicators(panel).add_lags(["NGDP_RPCH"], lags=[1]).build()
        assert "NGDP_RPCH_lag_1" in result.columns

    def test_adds_multiple_lags(self, panel):
        result = DerivedIndicators(panel).add_lags(["NGDP_RPCH"], lags=[1, 2]).build()
        assert "NGDP_RPCH_lag_1" in result.columns
        assert "NGDP_RPCH_lag_2" in result.columns

    def test_original_column_preserved(self, panel):
        result = DerivedIndicators(panel).add_lags(["NGDP_RPCH"]).build()
        assert "NGDP_RPCH" in result.columns

    def test_lag_value_correct(self, panel):
        result = DerivedIndicators(panel).add_lags(["NGDP_RPCH"], lags=[1]).build()
        us = result.loc["US"]
        # lag1 for year 2001 should equal the value at year 2000
        val_2000 = us.loc[2000, "NGDP_RPCH"]
        val_lag1_2001 = us.loc[2001, "NGDP_RPCH_lag_1"]
        assert val_lag1_2001 == pytest.approx(val_2000)

    def test_first_year_lag_is_nan(self, panel):
        result = DerivedIndicators(panel).add_lags(["NGDP_RPCH"], lags=[1]).build()
        # First year for each country must be NaN for lag1
        for country in ["US", "DE"]:
            first_year = result.loc[country].index.min()
            assert pd.isna(result.loc[(country, first_year), "NGDP_RPCH_lag_1"])

    def test_lag_does_not_bleed_across_countries(self, panel):
        result = DerivedIndicators(panel).add_lags(["NGDP_RPCH"], lags=[1]).build()
        # DE's first year lag must be NaN, not the last year of US
        first_de = result.loc["DE"].index.min()
        assert pd.isna(result.loc[("DE", first_de), "NGDP_RPCH_lag_1"])

    def test_unknown_concept_skipped(self, panel):
        result = DerivedIndicators(panel).add_lags(["NOT_REAL"], lags=[1]).build()
        assert "NOT_REAL_lag_1" not in result.columns


class TestDerivedIndicatorsAddYoy:
    def test_adds_yoy_column(self, panel):
        result = DerivedIndicators(panel).add_yoy(["NGDP_RPCH"]).build()
        assert "NGDP_RPCH_yoy" in result.columns

    def test_first_year_yoy_is_nan(self, panel):
        result = DerivedIndicators(panel).add_yoy(["NGDP_RPCH"]).build()
        for country in ["US", "DE"]:
            first_year = result.loc[country].index.min()
            assert pd.isna(result.loc[(country, first_year), "NGDP_RPCH_yoy"])


class TestDerivedIndicatorsAddDiff:
    def test_adds_diff_column(self, panel):
        result = DerivedIndicators(panel).add_diff(["NGDP_RPCH"]).build()
        assert "NGDP_RPCH_diff" in result.columns

    def test_diff_value_correct(self, panel):
        result = DerivedIndicators(panel).add_diff(["NGDP_RPCH"]).build()
        us = result.loc["US"]
        diff_2001 = us.loc[2001, "NGDP_RPCH_diff"]
        expected = us.loc[2001, "NGDP_RPCH"] - us.loc[2000, "NGDP_RPCH"]
        assert diff_2001 == pytest.approx(expected)


class TestDerivedIndicatorsAddRollingMean:
    def test_adds_ma_column(self, panel):
        result = (
            DerivedIndicators(panel).add_rolling_mean(["NGDP_RPCH"], window=3).build()
        )
        assert "NGDP_RPCH_ma3" in result.columns

    def test_rolling_mean_not_all_nan(self, panel):
        result = (
            DerivedIndicators(panel).add_rolling_mean(["NGDP_RPCH"], window=3).build()
        )
        assert result["NGDP_RPCH_ma3"].notna().any()


class TestDerivedIndicatorsAddZscore:
    def test_time_zscore_column(self, panel):
        result = (
            DerivedIndicators(panel).add_zscore(["NGDP_RPCH"], across="time").build()
        )
        assert "NGDP_RPCH_z" in result.columns

    def test_cross_zscore_column(self, panel):
        result = (
            DerivedIndicators(panel).add_zscore(["NGDP_RPCH"], across="cross").build()
        )
        assert "NGDP_RPCH_z" in result.columns

    def test_invalid_across_raises(self, panel):
        with pytest.raises(ValueError):
            DerivedIndicators(panel).add_zscore(["NGDP_RPCH"], across="invalid")


class TestDerivedIndicatorsChaining:
    def test_chaining_returns_self(self, panel):
        di = DerivedIndicators(panel)
        result = (
            di.add_lags(["NGDP_RPCH"]).add_yoy(["NGDP_RPCH"]).add_diff(["NGDP_RPCH"])
        )
        assert isinstance(result, DerivedIndicators)

    def test_build_returns_dataframe(self, panel):
        result = DerivedIndicators(panel).build()
        assert isinstance(result, pd.DataFrame)

    def test_original_not_mutated(self, panel):
        original_cols = list(panel.columns)
        DerivedIndicators(panel).add_lags(["NGDP_RPCH"]).build()
        assert list(panel.columns) == original_cols


class TestDerivedIndicatorsHpFilter:
    def test_adds_hp_columns(self, panel):
        pytest.importorskip("statsmodels")
        result = DerivedIndicators(panel).add_hp_cycle(["NGDP_RPCH"]).build()
        assert "NGDP_RPCH_hp_trend" in result.columns
        assert "NGDP_RPCH_hp_cycle" in result.columns


# ======================================================================
# FeatureMatrixPreparer
# ======================================================================


@pytest.fixture
def enriched_panel(panel):
    return DerivedIndicators(panel).add_lags(["NGDP_RPCH"], lags=[1]).build()


class TestFeatureMatrixPreparerInit:
    def test_accepts_valid_panel(self, panel):
        assert FeatureMatrixPreparer(panel) is not None

    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"A": [1, 2]})
        with pytest.raises(ValueError):
            FeatureMatrixPreparer(flat)


class TestFeatureMatrixPreparerCountryYear:
    def test_x_shape(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(sample_dim="country_year")
        # 2 countries Ã— 15 years = 30 rows
        assert X.shape[0] == 30

    def test_y_none_without_target(self, panel):
        _, y = FeatureMatrixPreparer(panel).build(sample_dim="country_year")
        assert y is None

    def test_y_numeric_with_target(self, panel):
        X, y = FeatureMatrixPreparer(panel).build(
            sample_dim="country_year", target="NGDP_RPCH"
        )
        assert y is not None
        assert len(X) == len(y)

    def test_feature_subset(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(
            sample_dim="country_year", features=["NGDP_RPCH"]
        )
        assert list(X.columns) == ["NGDP_RPCH"]

    def test_ref_areas_filter(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(
            sample_dim="country_year", ref_areas=["US"]
        )
        assert all(c == "US" for c in X.index.get_level_values(0))

    def test_year_range_filter(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(
            sample_dim="country_year", year_range=(2005, 2010)
        )
        years = X.index.get_level_values(1).unique()
        assert years.min() >= 2005
        assert years.max() <= 2010

    def test_dropna_removes_rows(self, enriched_panel):
        X, _ = FeatureMatrixPreparer(enriched_panel).build(
            sample_dim="country_year", dropna=True
        )
        assert X.isna().sum().sum() == 0


class TestFeatureMatrixPreparerByYear:
    def test_x_index_is_years(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(sample_dim="year")
        assert X.index.name == "TIME_PERIOD"

    def test_x_row_count(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(sample_dim="year")
        assert len(X) == 15  # 15 years in fixture

    def test_y_from_target_groups(self, panel):
        X, y = FeatureMatrixPreparer(panel).build(
            sample_dim="year",
            target_groups={"early": range(2000, 2007), "late": range(2007, 2015)},
        )
        assert y is not None
        assert y.notna().any()


class TestFeatureMatrixPreparerByCountry:
    def test_x_index_is_countries(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(sample_dim="country")
        assert X.index.name == "REF_AREA"

    def test_x_row_count(self, panel):
        X, _ = FeatureMatrixPreparer(panel).build(sample_dim="country")
        assert len(X) == 2  # US + DE

    def test_y_from_country_groups(self, panel):
        X, y = FeatureMatrixPreparer(panel).build(
            sample_dim="country",
            country_groups={"A": ["US"], "B": ["DE"]},
        )
        assert y is not None
        assert set(y.dropna()) == {"A", "B"}


class TestFeatureMatrixPreparerEdgeCases:
    def test_target_and_target_groups_raises(self, panel):
        with pytest.raises(ValueError):
            FeatureMatrixPreparer(panel).build(
                sample_dim="country_year",
                target="NGDP_RPCH",
                target_groups={"a": [2010]},
            )

    def test_invalid_sample_dim_raises(self, panel):
        with pytest.raises(ValueError):
            FeatureMatrixPreparer(panel).build(sample_dim="invalid")  # type: ignore

    def test_include_group_dummies_country_year(self, panel):
        """include_group_dummies=True should add grp_* columns to X."""
        X, _ = FeatureMatrixPreparer(panel).build(
            sample_dim="country_year",
            include_group_dummies=True,
        )
        grp_cols = [c for c in X.columns if c.startswith("grp_")]
        assert len(grp_cols) > 0, (
            "Expected at least one grp_* column with include_group_dummies=True"
        )

    def test_include_group_dummies_country(self, panel):
        """include_group_dummies=True with sample_dim='country' also appends dummies."""
        X, _ = FeatureMatrixPreparer(panel).build(
            sample_dim="country",
            include_group_dummies=True,
        )
        grp_cols = [c for c in X.columns if c.startswith("grp_")]
        assert len(grp_cols) > 0

    def test_include_group_dummies_values_binary(self, panel):
        """All grp_* dummy values must be 0 or 1."""
        X, _ = FeatureMatrixPreparer(panel).build(
            sample_dim="country_year",
            include_group_dummies=True,
        )
        grp_cols = [c for c in X.columns if c.startswith("grp_")]
        for col in grp_cols:
            unique_vals = set(X[col].dropna().unique())
            assert unique_vals.issubset({0, 1}), (
                f"{col} has non-binary values: {unique_vals}"
            )
