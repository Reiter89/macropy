"""Tests for PCAModel and PLSDAModel."""

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.modelling import PCAModel, PLSDAModel


@pytest.fixture
def X():
    """Simple 20Ã—4 numeric feature matrix with no NaNs."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((20, 4))
    return pd.DataFrame(data, columns=["A", "B", "C", "D"])


@pytest.fixture
def y_binary(X):
    """Binary labels: first 10 = 0, last 10 = 1."""
    return pd.Series([0] * 10 + [1] * 10, index=X.index, name="label")


@pytest.fixture
def y_multiclass(X):
    """Three-class labels."""
    labels = ["low"] * 7 + ["mid"] * 7 + ["high"] * 6
    return pd.Series(labels, index=X.index, name="label")


# ======================================================================
# PCAModel
# ======================================================================


class TestPCAModelInit:
    def test_instantiates(self):
        assert PCAModel(n_components=2) is not None

    def test_not_fitted_raises_on_scores(self, X):
        with pytest.raises(RuntimeError):
            PCAModel().scores(X)

    def test_not_fitted_raises_on_loadings(self):
        with pytest.raises(RuntimeError):
            PCAModel().loadings()


class TestPCAModelFit:
    def test_fit_returns_self(self, X):
        model = PCAModel(n_components=2)
        result = model.fit(X)
        assert result is model

    def test_non_dataframe_raises(self):
        with pytest.raises(TypeError):
            PCAModel().fit(np.ones((5, 3)))

    def test_nan_raises(self):
        X_nan = pd.DataFrame({"A": [1.0, np.nan], "B": [2.0, 3.0]})
        with pytest.raises(ValueError):
            PCAModel().fit(X_nan)


class TestPCAModelScores:
    def test_scores_shape(self, X):
        model = PCAModel(n_components=2).fit(X)
        scores = model.scores(X)
        assert scores.shape == (len(X), 2)

    def test_scores_columns(self, X):
        model = PCAModel(n_components=3).fit(X)
        scores = model.scores(X)
        assert list(scores.columns) == ["PC1", "PC2", "PC3"]

    def test_scores_index_preserved(self, X):
        X_idx = X.set_index(pd.Index(range(100, 120)))
        model = PCAModel(n_components=2).fit(X_idx)
        scores = model.scores(X_idx)
        assert list(scores.index) == list(X_idx.index)


class TestPCAModelLoadings:
    def test_loadings_shape(self, X):
        model = PCAModel(n_components=2).fit(X)
        ld = model.loadings()
        assert ld.shape == (4, 2)  # 4 features, 2 PCs

    def test_loadings_index_is_features(self, X):
        model = PCAModel(n_components=2).fit(X)
        assert list(model.loadings().index) == ["A", "B", "C", "D"]


class TestPCAModelExplainedVariance:
    def test_evr_sums_to_one(self, X):
        model = PCAModel(n_components=4).fit(X)
        assert model.explained_variance_ratio().sum() == pytest.approx(1.0, abs=1e-6)

    def test_table_has_cumulative(self, X):
        model = PCAModel(n_components=3).fit(X)
        tbl = model.explained_variance_table()
        assert "cumulative" in tbl.columns
        assert "explained" in tbl.columns

    def test_n_components_for_variance(self, X):
        model = PCAModel(n_components=4).fit(X)
        n = model.n_components_for_variance(target=0.01)
        assert n >= 1

    def test_top_features_length(self, X):
        model = PCAModel(n_components=2).fit(X)
        top = model.top_features(pc=1, n=2)
        assert len(top) == 2


# ======================================================================
# PLSDAModel
# ======================================================================


class TestPLSDAModelInit:
    def test_instantiates(self):
        assert PLSDAModel(n_components=2) is not None

    def test_not_fitted_raises(self, X):
        with pytest.raises(RuntimeError):
            PLSDAModel().scores(X)


class TestPLSDAModelFit:
    def test_fit_returns_self(self, X, y_binary):
        model = PLSDAModel(n_components=2)
        assert model.fit(X, y_binary) is model

    def test_nan_raises(self, y_binary):
        X_nan = pd.DataFrame({"A": [np.nan, 1.0], "B": [1.0, 2.0]})
        y_short = y_binary.iloc[:2]
        with pytest.raises(ValueError):
            PLSDAModel().fit(X_nan, y_short)


class TestPLSDAModelScores:
    def test_scores_shape(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        scores = model.scores(X)
        assert scores.shape == (len(X), 2)

    def test_scores_columns(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        assert list(model.scores(X).columns) == ["LV1", "LV2"]


class TestPLSDAModelLoadings:
    def test_x_loadings_shape(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        ld = model.x_loadings()
        assert ld.shape == (4, 2)

    def test_y_loadings_shape(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        yl = model.y_loadings()
        assert yl.shape[1] == 2


class TestPLSDAModelVIP:
    def test_vip_length(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        vip = model.vip_scores()
        assert len(vip) == 4

    def test_vip_non_negative(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        assert (model.vip_scores() >= 0).all()

    def test_vip_index_is_features(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        assert list(model.vip_scores().index) == ["A", "B", "C", "D"]


class TestPLSDAModelPredict:
    def test_predict_returns_series(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        pred = model.predict(X)
        assert isinstance(pred, pd.Series)
        assert len(pred) == len(X)

    def test_predict_classes_in_training_set(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        pred = model.predict(X)
        assert set(pred.unique()).issubset({0, 1})

    def test_predict_proba_shape(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)

    def test_predict_proba_sums_to_one(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        proba = model.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


class TestPLSDAModelMulticlass:
    def test_fit_multiclass(self, X, y_multiclass):
        model = PLSDAModel(n_components=2).fit(X, y_multiclass)
        assert model._pls is not None

    def test_predict_multiclass(self, X, y_multiclass):
        model = PLSDAModel(n_components=2).fit(X, y_multiclass)
        pred = model.predict(X)
        assert set(pred.unique()).issubset({"low", "mid", "high"})


class TestPLSDAModelCrossVal:
    def test_cross_val_returns_dict(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        result = model.cross_val_accuracy(X, y_binary, cv=2)
        assert "mean_accuracy" in result
        assert "fold_accuracies" in result
        assert "std_accuracy" in result

    def test_mean_accuracy_in_range(self, X, y_binary):
        model = PLSDAModel(n_components=2).fit(X, y_binary)
        result = model.cross_val_accuracy(X, y_binary, cv=2)
        assert 0.0 <= result["mean_accuracy"] <= 1.0


class TestPLSDAModelEdgeCases:
    def test_single_class_y_raises(self, X):
        """Fitting with only one class in y must raise ValueError."""
        y_single = pd.Series([1] * len(X), index=X.index, name="label")
        with pytest.raises(ValueError, match="at least 2 distinct classes"):
            PLSDAModel(n_components=1).fit(X, y_single)

    def test_single_component_pca(self, X):
        """PCAModel with n_components=1 should still produce loadings with 1 column."""
        model = PCAModel(n_components=1).fit(X)
        loadings = model.loadings()
        assert loadings.shape[1] == 1
