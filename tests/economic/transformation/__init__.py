"""Tests for Normalizer."""

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.transformation import Normalizer


@pytest.fixture
def X():
    return pd.DataFrame(
        {
            "A": [1.0, 2.0, 3.0, 4.0, 5.0],
            "B": [10.0, 20.0, 30.0, 40.0, 50.0],
            "C": [100.0, 100.0, 100.0, 100.0, 100.0],  # constant column
        }
    )


class TestNormalizerInit:
    def test_default_strategy(self):
        assert Normalizer().strategy == "robust"

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError):
            Normalizer(strategy="invalid")

    def test_not_fitted_initially(self):
        assert not Normalizer().is_fitted


class TestNormalizerMinmax:
    def test_fit_transform_range(self, X):
        result = Normalizer("minmax").fit_transform(X)
        assert result["A"].min() == pytest.approx(0.0)
        assert result["A"].max() == pytest.approx(1.0)
        assert result["B"].min() == pytest.approx(0.0)
        assert result["B"].max() == pytest.approx(1.0)

    def test_constant_column_no_div_zero(self, X):
        result = Normalizer("minmax").fit_transform(X)
        assert result["C"].isna().sum() == 0

    def test_transform_test_data(self, X):
        norm = Normalizer("minmax").fit(X)
        X_test = pd.DataFrame({"A": [3.0], "B": [30.0], "C": [100.0]})
        result = norm.transform(X_test)
        assert result["A"].iloc[0] == pytest.approx(0.5)

    def test_inverse_roundtrip(self, X):
        norm = Normalizer("minmax")
        X_scaled = norm.fit_transform(X)
        X_back = norm.inverse_transform(X_scaled)
        pd.testing.assert_frame_equal(X_back, X, check_like=True)


class TestNormalizerRobust:
    def test_fit_transform_median_zero(self, X):
        result = Normalizer("robust").fit_transform(X)
        # Median of [1,2,3,4,5] = 3 â†’ scaled median should be 0
        assert result["A"].median() == pytest.approx(0.0)

    def test_inverse_roundtrip(self, X):
        norm = Normalizer("robust")
        X_scaled = norm.fit_transform(X)
        X_back = norm.inverse_transform(X_scaled)
        pd.testing.assert_frame_equal(X_back, X, check_like=True)


class TestNormalizerPassthrough:
    def test_data_unchanged(self, X):
        result = Normalizer("passthrough").fit_transform(X)
        pd.testing.assert_frame_equal(result, X)


class TestNormalizerUnfittedErrors:
    def test_transform_without_fit_raises(self, X):
        with pytest.raises(RuntimeError):
            Normalizer().transform(X)

    def test_inverse_without_fit_raises(self, X):
        with pytest.raises(RuntimeError):
            Normalizer().inverse_transform(X)

    def test_center_without_fit_raises(self):
        with pytest.raises(RuntimeError):
            _ = Normalizer().center_

    def test_scale_without_fit_raises(self):
        with pytest.raises(RuntimeError):
            _ = Normalizer().scale_


class TestNormalizerIndexPreservation:
    def test_index_preserved(self, X):
        X_idx = X.set_index(pd.Index(range(10, 15)))
        result = Normalizer("minmax").fit_transform(X_idx)
        assert list(result.index) == list(X_idx.index)

    def test_extra_columns_passed_through(self, X):
        X_extra = X.copy()
        X_extra["label"] = ["a", "b", "c", "d", "e"]
        result = Normalizer("minmax").fit_transform(X_extra)
        # Non-numeric 'label' column should pass through unchanged.
        assert list(result["label"]) == ["a", "b", "c", "d", "e"]
