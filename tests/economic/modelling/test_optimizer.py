"""Tests for ModelOptimizer and extended FeatureMatrixPreparer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler, StandardScaler

from macropy.analysis.modelling import ModelOptimizer, OptimizationResult
from macropy.analysis.transformation import FeatureMatrixPreparer
from macropy.data import PanelBuilder
from tests.economic._economic_helpers import make_tidy_df

# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture
def xy_regression():
    """Small regression dataset: 30 samples, 4 features, continuous y."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.standard_normal((30, 4)), columns=["A", "B", "C", "D"])
    y = pd.Series(rng.standard_normal(30), name="target")
    return X, y


@pytest.fixture
def xy_classification():
    """Small classification dataset: 40 samples, 4 features, binary y."""
    rng = np.random.default_rng(13)
    X = pd.DataFrame(rng.standard_normal((40, 4)), columns=["A", "B", "C", "D"])
    y = pd.Series(["A"] * 20 + ["B"] * 20, name="label")
    return X, y


@pytest.fixture
def panel():
    return PanelBuilder().build(make_tidy_df(years=range(2000, 2015)))


# ======================================================================
# ModelOptimizer â€” basic behaviour
# ======================================================================


class TestModelOptimizerInit:
    def test_instantiates_with_defaults(self):
        opt = ModelOptimizer(
            estimator=Ridge(), param_grid={"estimator__alpha": [0.1, 1.0]}
        )
        assert opt is not None

    def test_accepts_list_param_grid(self):
        opt = ModelOptimizer(
            estimator=Ridge(),
            param_grid=[
                {"estimator__alpha": [0.1]},
                {"estimator__alpha": [1.0]},
            ],
        )
        assert opt is not None


class TestModelOptimizerInputValidation:
    def test_non_dataframe_X_raises(self, xy_regression):
        _, y = xy_regression
        opt = ModelOptimizer(Ridge(), param_grid={"estimator__alpha": [1.0]})
        with pytest.raises(TypeError, match="DataFrame"):
            opt.fit(np.ones((10, 3)), y)

    def test_non_series_y_raises(self, xy_regression):
        X, _ = xy_regression
        opt = ModelOptimizer(Ridge(), param_grid={"estimator__alpha": [1.0]})
        with pytest.raises(TypeError, match="Series"):
            opt.fit(X, X.values)

    def test_nan_in_X_raises(self, xy_regression):
        X, y = xy_regression
        X_bad = X.copy()
        X_bad.iloc[0, 0] = np.nan
        opt = ModelOptimizer(Ridge(), param_grid={"estimator__alpha": [1.0]})
        with pytest.raises(ValueError, match="NaN"):
            opt.fit(X_bad, y)


class TestModelOptimizerFitReturnsResult:
    def test_returns_optimization_result(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [0.1, 1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_best_params_in_grid(self, xy_regression):
        X, y = xy_regression
        alphas = [0.1, 1.0, 10.0]
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": alphas},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert result.best_params["estimator__alpha"] in alphas

    def test_r2_train_between_minus_one_and_one(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert -1.0 <= result.r2_train <= 1.0

    def test_q2_finite(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert np.isfinite(result.q2)

    def test_q2_std_non_negative(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert result.q2_std >= 0.0


class TestModelOptimizerCvResults:
    def test_cv_results_is_dataframe(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [0.1, 1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert isinstance(result.cv_results, pd.DataFrame)

    def test_cv_results_has_expected_rows(self, xy_regression):
        X, y = xy_regression
        alphas = [0.1, 1.0, 10.0]
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": alphas},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert len(result.cv_results) == len(alphas)

    def test_cv_results_sorted_descending(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [0.1, 1.0, 10.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        scores = result.cv_results["mean_test_score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


# ======================================================================
# Pipeline with fixed scaler (data-leakage prevention)
# ======================================================================


class TestModelOptimizerPipeline:
    def test_pipeline_always_has_scaler_step(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(), param_grid={"estimator__alpha": [1.0]}, cv=3, n_repeats=1
        )
        result = opt.fit(X, y)
        from sklearn.pipeline import Pipeline

        assert isinstance(result.best_estimator, Pipeline)
        assert "scaler" in result.best_estimator.named_steps

    def test_default_scaler_is_standard(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(), param_grid={"estimator__alpha": [1.0]}, cv=3, n_repeats=1
        )
        result = opt.fit(X, y)
        assert isinstance(result.best_estimator.named_steps["scaler"], StandardScaler)

    def test_custom_scaler_used(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            scaler=RobustScaler(),
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert isinstance(result.best_estimator.named_steps["scaler"], RobustScaler)

    def test_passthrough_scaler_accepted(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            scaler="passthrough",
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert result.best_params is not None


# ======================================================================
# CV strategies
# ======================================================================


class TestModelOptimizerCvStrategies:
    def test_kfold_explicit(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
            cv_strategy="kfold",
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_stratified_kfold_classification(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=4,
            n_repeats=1,
            cv_strategy="stratified_kfold",
            scoring="r2",
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_auto_uses_stratified_for_categorical(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=3,
            n_repeats=1,
            cv_strategy="auto",
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_stratified_kfold_fallback_to_kfold_for_continuous(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [1.0]},
            cv=3,
            n_repeats=1,
            cv_strategy="stratified_kfold",
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)


# ======================================================================
# Search strategies
# ======================================================================


class TestModelOptimizerSearchStrategies:
    def test_random_search(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=3,
            n_repeats=1,
            search_strategy="random",
            n_iter=3,
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_grid_search_default(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(),
            param_grid={"estimator__alpha": [0.1, 1.0]},
            cv=3,
            n_repeats=1,
            search_strategy="grid",
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)


# ======================================================================
# Repeated K-Fold
# ======================================================================


class TestModelOptimizerNRepeats:
    def test_n_repeats_1(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(), param_grid={"estimator__alpha": [1.0]}, cv=3, n_repeats=1
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_n_repeats_3_adds_split_columns(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(), param_grid={"estimator__alpha": [1.0]}, cv=3, n_repeats=3
        )
        result = opt.fit(X, y)
        split_cols = [c for c in result.cv_results.columns if c.startswith("split")]
        # 3 folds Ã— 3 repeats = 9 split_*_test_score columns
        assert len(split_cols) >= 9

    def test_default_n_repeats_is_2(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(Ridge(), param_grid={"estimator__alpha": [1.0]}, cv=3)
        result = opt.fit(X, y)
        split_cols = [c for c in result.cv_results.columns if c.startswith("split")]
        assert len(split_cols) >= 6  # 3 folds Ã— 2 repeats = 6


# ======================================================================
# PLS-type model (RÂ² and QÂ² semantics)
# ======================================================================


class TestModelOptimizerPLS:
    def test_pls_regression_r2_and_q2(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [1, 2, 3]},
            cv=3,
            scoring="r2",
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert np.isfinite(result.r2_train)
        assert np.isfinite(result.q2)
        assert result.q2_std >= 0.0


# ======================================================================
# Auto encode_y â€” categorical y is automatically dummy-encoded
# ======================================================================


class TestModelOptimizerAutoEncodeY:
    def test_categorical_y_populates_classes(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert result.classes_ is not None
        assert set(result.classes_) == {"A", "B"}

    def test_multi_class_classes_count(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame(rng.standard_normal((60, 4)), columns=["A", "B", "C", "D"])
        y = pd.Series(["low"] * 20 + ["mid"] * 20 + ["high"] * 20, name="label")
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert result.classes_ is not None
        assert len(result.classes_) == 3
        assert set(result.classes_) == {"low", "mid", "high"}

    def test_continuous_y_classes_is_none(self, xy_regression):
        X, y = xy_regression
        opt = ModelOptimizer(
            Ridge(), param_grid={"estimator__alpha": [1.0]}, cv=3, n_repeats=1
        )
        result = opt.fit(X, y)
        assert result.classes_ is None

    def test_categorical_r2_and_q2_finite(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=3,
            scoring="r2",
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert np.isfinite(result.r2_train)
        assert np.isfinite(result.q2)

    def test_categorical_stratified_compatible(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=4,
            cv_strategy="stratified_kfold",
            n_repeats=1,
        )
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)

    def test_categorical_predict_shape(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        predictions = result.best_estimator.predict(X.values)
        assert predictions.shape == (len(X), len(result.classes_))

    def test_categorical_predict_labels_via_argmax(self, xy_classification):
        X, y = xy_classification
        opt = ModelOptimizer(
            PLSRegression(),
            param_grid={"estimator__n_components": [2]},
            cv=3,
            n_repeats=1,
        )
        result = opt.fit(X, y)
        scores = result.best_estimator.predict(X.values)
        predicted = result.classes_[np.argmax(scores, axis=1)]
        assert set(predicted).issubset({"A", "B"})


# ======================================================================
# Auto n_components_range
# ======================================================================


class TestModelOptimizerAutoNComponents:
    def test_auto_range_with_pls(self):
        rng = np.random.default_rng(5)
        X = pd.DataFrame(rng.standard_normal((40, 5)), columns=list("ABCDE"))
        y = pd.Series(rng.standard_normal(40), name="target")
        opt = ModelOptimizer(PLSRegression(), cv=3, n_repeats=1)
        result = opt.fit(X, y)
        assert isinstance(result, OptimizationResult)
        assert "param_estimator__n_components" in result.cv_results.columns

    def test_explicit_n_components_range(self):
        rng = np.random.default_rng(5)
        X = pd.DataFrame(rng.standard_normal((40, 5)), columns=list("ABCDE"))
        y = pd.Series(rng.standard_normal(40), name="target")
        opt = ModelOptimizer(
            PLSRegression(), n_components_range=range(2, 5), cv=3, n_repeats=1
        )
        result = opt.fit(X, y)
        n_vals = sorted(result.cv_results["param_estimator__n_components"].unique())
        assert n_vals == [2, 3, 4]


# ======================================================================
# FeatureMatrixPreparer â€” new features
# ======================================================================


class TestFeatureMatrixPreparerTargetEntity:
    def test_target_entity_country_year(self, panel):
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="country_year",
            features=["NGDP_RPCH", "PCPIPCH"],
            target_entity=True,
        )
        assert y is not None
        assert y.name == "country"
        # All values should be country codes present in the panel
        countries_in_panel = panel.index.get_level_values(0).unique()
        assert set(y.unique()).issubset(set(countries_in_panel))

    def test_target_entity_country(self, panel):
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="country",
            features=["NGDP_RPCH", "PCPIPCH"],
            target_entity=True,
        )
        assert y is not None
        assert y.name == "country"
        assert len(y) == len(X)

    def test_target_entity_year_raises(self, panel):
        prep = FeatureMatrixPreparer(panel)
        with pytest.raises(ValueError, match="target_entity"):
            prep.build(
                sample_dim="year",
                features=["NGDP_RPCH"],
                target_entity=True,
            )

    def test_target_entity_mutual_exclusion_with_target(self, panel):
        prep = FeatureMatrixPreparer(panel)
        with pytest.raises(ValueError, match="at most one"):
            prep.build(
                sample_dim="country_year",
                target="NGDP_RPCH",
                target_entity=True,
            )


class TestFeatureMatrixPreparerCountryGroupsCountryYear:
    def test_country_groups_country_year_assigns_labels(self, panel):
        countries = panel.index.get_level_values(0).unique().tolist()
        half = len(countries) // 2
        groups = {"A": countries[:half], "B": countries[half:]}
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="country_year",
            features=["NGDP_RPCH", "PCPIPCH"],
            country_groups=groups,
            dropna=False,
        )
        assert y is not None
        assert set(y.dropna().unique()).issubset({"A", "B"})

    def test_country_groups_country_year_aligned_with_X(self, panel):
        countries = panel.index.get_level_values(0).unique().tolist()
        groups = {"G1": countries[:1], "G2": countries[1:]}
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="country_year",
            features=["NGDP_RPCH"],
            country_groups=groups,
            dropna=False,
        )
        assert len(X) == len(y)


class TestFeatureMatrixPreparerCountryGroupsYear:
    def test_stacked_groups_multiindex(self, panel):
        countries = panel.index.get_level_values(0).unique().tolist()
        half = len(countries) // 2
        groups = {"G1": countries[:half], "G2": countries[half:]}
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="year",
            features=["NGDP_RPCH", "PCPIPCH"],
            country_groups=groups,
            dropna=False,
        )
        assert isinstance(X.index, pd.MultiIndex)
        assert X.index.names[0] == "group"

    def test_stacked_groups_y_labels(self, panel):
        countries = panel.index.get_level_values(0).unique().tolist()
        half = len(countries) // 2
        groups = {"G1": countries[:half], "G2": countries[half:]}
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="year",
            features=["NGDP_RPCH"],
            country_groups=groups,
            dropna=False,
        )
        assert y is not None
        assert set(y.unique()).issubset({"G1", "G2"})

    def test_stacked_groups_X_aligned_with_y(self, panel):
        countries = panel.index.get_level_values(0).unique().tolist()
        half = len(countries) // 2
        groups = {"G1": countries[:half], "G2": countries[half:]}
        prep = FeatureMatrixPreparer(panel)
        X, y = prep.build(
            sample_dim="year",
            features=["NGDP_RPCH"],
            country_groups=groups,
            dropna=False,
        )
        assert len(X) == len(y)

    def test_unknown_group_members_skipped_with_warning(self, panel):
        groups = {"real": ["US", "DE"], "ghost": ["ZZ", "XX"]}
        prep = FeatureMatrixPreparer(panel)
        # Should not raise; 'ghost' group is skipped (no matching countries)
        X, y = prep.build(
            sample_dim="year",
            features=["NGDP_RPCH"],
            country_groups=groups,
            dropna=False,
        )
        assert "real" in y.values

    def test_all_unknown_groups_raises(self, panel):
        groups = {"ghost": ["ZZ", "XX"]}
        prep = FeatureMatrixPreparer(panel)
        with pytest.raises(ValueError, match="None of the country_groups"):
            prep.build(
                sample_dim="year",
                features=["NGDP_RPCH"],
                country_groups=groups,
            )
