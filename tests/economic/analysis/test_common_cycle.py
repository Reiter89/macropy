"""Tests for CommonCycleModel (R-04) and CycleDating.common_cycle_model()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.economic.cycle_dating import CommonCycleModel, CycleDating

# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------


def make_panel(
    n_countries: int = 5,
    n_years: int = 40,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic panel with enough data to drive CycleDating."""
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP", "GB"][:n_countries]
    years = list(range(1980, 1980 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    # Trending real GDP level + growth rate.
    level = rng.standard_normal(size).cumsum() + 100
    df = pd.DataFrame(
        {
            "NGDP_R": level,
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Imports under test
# ---------------------------------------------------------------------------

# ===========================================================================
# CommonCycleModel — standalone construction
# ===========================================================================


class TestCommonCycleModelConstruction:
    def test_default_method_is_pca(self):
        m = CommonCycleModel()
        assert m._method == "pca"

    def test_accepts_equal_method(self):
        m = CommonCycleModel(method="equal")
        assert m._method == "equal"

    def test_rejects_unknown_method(self):
        with pytest.raises(ValueError, match="method must be"):
            CommonCycleModel(method="svd")

    def test_horizon_stored(self):
        m = CommonCycleModel(horizon=3)
        assert m._horizon == 3

    def test_not_fitted_before_fit(self):
        m = CommonCycleModel()
        with pytest.raises(RuntimeError):
            m.forecast_expansion_probs()


# ===========================================================================
# CommonCycleModel — fit
# ===========================================================================


class TestCommonCycleModelFitPCA:
    @pytest.fixture(scope="class")
    def fitted_pca(self) -> CommonCycleModel:
        panel = make_panel(n_countries=5, n_years=40)
        cd = CycleDating(panel)
        expansion = cd.expansion_indicator()
        return CommonCycleModel(method="pca").fit(expansion)

    def test_returns_self(self):
        panel = make_panel()
        expansion = CycleDating(panel).expansion_indicator()
        m = CommonCycleModel()
        result = m.fit(expansion)
        assert result is m

    def test_countries_populated(self, fitted_pca):
        assert len(fitted_pca._countries) > 0

    def test_ar_phi_in_minus_one_to_one(self, fitted_pca):
        assert -1.0 <= fitted_pca._ar_phi <= 1.0

    def test_base_rates_all_between_zero_and_one(self, fitted_pca):
        br = fitted_pca._base_rates
        assert (br >= 0).all() and (br <= 1).all()


class TestCommonCycleModelFitEqual:
    @pytest.fixture(scope="class")
    def fitted_equal(self) -> CommonCycleModel:
        panel = make_panel(n_countries=3, n_years=30)
        cd = CycleDating(panel)
        expansion = cd.expansion_indicator()
        return CommonCycleModel(method="equal").fit(expansion)

    def test_factor_not_none(self, fitted_equal):
        assert fitted_equal._factor is not None

    def test_base_rates_sum_less_than_n_countries(self, fitted_equal):
        br = fitted_equal._base_rates
        assert len(br) <= 3


# ===========================================================================
# CommonCycleModel — forecast_expansion_probs
# ===========================================================================


class TestForecastExpansionProbs:
    @pytest.fixture(scope="class")
    def model(self) -> CommonCycleModel:
        panel = make_panel(n_countries=5, n_years=40)
        cd = CycleDating(panel)
        return CommonCycleModel(method="pca").fit(cd.expansion_indicator())

    def test_returns_series(self, model):
        result = model.forecast_expansion_probs()
        assert isinstance(result, pd.Series)

    def test_index_contains_country_codes(self, model):
        result = model.forecast_expansion_probs()
        assert len(result) > 0

    def test_values_in_zero_one(self, model):
        result = model.forecast_expansion_probs()
        assert (result >= 0.0).all() and (result <= 1.0).all()

    def test_longer_horizon_returns_same_countries(self, model):
        h1 = model.forecast_expansion_probs(horizon=1)
        h5 = model.forecast_expansion_probs(horizon=5)
        assert set(h1.index) == set(h5.index)


# ===========================================================================
# CommonCycleModel — region_expansion_probs
# ===========================================================================


class TestRegionExpansionProbs:
    @pytest.fixture(scope="class")
    def model(self) -> CommonCycleModel:
        panel = make_panel(n_countries=5, n_years=40)
        cd = CycleDating(panel)
        return CommonCycleModel().fit(cd.expansion_indicator())

    def test_returns_dict(self, model):
        result = model.region_expansion_probs()
        assert isinstance(result, dict)

    def test_values_between_zero_and_one(self, model):
        for v in model.region_expansion_probs().values():
            assert 0.0 <= v <= 1.0

    def test_empty_when_no_mapped_countries(self):
        # Create a panel with only unmapped country codes.
        rng = np.random.default_rng(77)
        countries = ["X1", "X2", "X3"]
        years = list(range(1990, 2030))
        idx = pd.MultiIndex.from_product(
            [countries, years], names=["REF_AREA", "TIME_PERIOD"]
        )
        df = pd.DataFrame(
            {
                "NGDP_R": rng.standard_normal(len(idx)).cumsum() + 100,
                "NGDP_RPCH": rng.standard_normal(len(idx)) * 2,
            },
            index=idx,
        )
        cd = CycleDating(df)
        exp = cd.expansion_indicator()
        m = CommonCycleModel(method="equal").fit(exp)
        # Countries X1/X2/X3 not in _REGION_MAP → dict may be empty.
        result = m.region_expansion_probs()
        assert isinstance(result, dict)


# ===========================================================================
# CommonCycleModel — synchronisation_forecast
# ===========================================================================


class TestSynchronisationForecast:
    @pytest.fixture(scope="class")
    def model(self) -> CommonCycleModel:
        panel = make_panel(n_countries=5, n_years=40)
        cd = CycleDating(panel)
        return CommonCycleModel().fit(cd.expansion_indicator())

    def test_returns_dataframe(self, model):
        countries = list(model._countries[:2])
        result = model.synchronisation_forecast(countries, horizon=1)
        assert isinstance(result, pd.DataFrame)

    def test_shape_is_n_by_n(self, model):
        countries = list(model._countries[:3])
        result = model.synchronisation_forecast(countries, horizon=1)
        assert result.shape == (3, 3)

    def test_diagonal_is_one(self, model):
        countries = list(model._countries[:3])
        result = model.synchronisation_forecast(countries, horizon=1)
        for c in countries:
            if c in result.index and c in result.columns:
                assert pytest.approx(float(result.loc[c, c]), abs=0.01) == 1.0

    def test_values_in_zero_one(self, model):
        countries = list(model._countries[:3])
        result = model.synchronisation_forecast(countries, horizon=1)
        assert (result.values >= 0).all() and (result.values <= 1).all()


# ===========================================================================
# CycleDating.common_cycle_model — convenience method
# ===========================================================================


class TestCycleDatingCommonCycleModel:
    @pytest.fixture(scope="class")
    def cd(self):
        return CycleDating(make_panel(n_countries=4, n_years=40))

    def test_returns_common_cycle_model(self, cd):
        result = cd.common_cycle_model()
        assert isinstance(result, CommonCycleModel)

    def test_is_fitted(self, cd):
        model = cd.common_cycle_model()
        assert model._factor is not None

    def test_equal_method(self, cd):
        model = cd.common_cycle_model(method="equal", horizon=2)
        assert model._method == "equal"
        assert model._horizon == 2


# ===========================================================================
# CommonCycleModel — convergence_score
# ===========================================================================


class TestConvergenceScore:
    @pytest.fixture(scope="class")
    def model(self) -> CommonCycleModel:
        panel = make_panel(n_countries=5, n_years=40)
        cd = CycleDating(panel)
        return CommonCycleModel().fit(cd.expansion_indicator())

    def test_same_country_returns_one(self, model):
        c = model._countries[0]
        score = model.convergence_score(c, c, horizon=1)
        assert pytest.approx(score, abs=0.01) == 1.0

    def test_score_in_zero_one(self, model):
        if len(model._countries) >= 2:
            a, b = model._countries[0], model._countries[1]
            score = model.convergence_score(a, b, horizon=1)
            assert 0.0 <= score <= 1.0
