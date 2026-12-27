"""Tests for WalkForwardCV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge

from macropy.analysis.modelling.supervised.walk_forward_cv import (
    WalkForwardCV,
    WalkForwardResult,
)

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def make_panel(n_countries: int = 3, n_years: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = [f"C{i}" for i in range(n_countries)]
    years = list(range(2000, 2000 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.5,
            "LUR": rng.standard_normal(size) + 5.0,
            "PCPIPCH": rng.standard_normal(size) + 2.0,
        },
        index=idx,
    )
    return df


# ======================================================================
# Validation
# ======================================================================


class TestWalkForwardCVValidation:
    def test_rejects_flat_dataframe(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1, 2], "LUR": [3, 4]})
        with pytest.raises(ValueError, match="MultiIndex"):
            WalkForwardCV(flat, target="NGDP_RPCH", features=["LUR"])

    def test_rejects_missing_target(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            WalkForwardCV(panel, target="MISSING", features=["LUR"])

    def test_rejects_missing_feature(self):
        panel = make_panel()
        with pytest.raises(ValueError, match="not found"):
            WalkForwardCV(panel, target="NGDP_RPCH", features=["MISSING"])

    def test_not_enough_years_raises(self):
        panel = make_panel(n_years=5)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR"], min_train=10)
        with pytest.raises(ValueError, match="Not enough years"):
            cv.run(Ridge())


# ======================================================================
# Splits
# ======================================================================


class TestWalkForwardCVSplits:
    def test_expanding_split_count(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(
            panel,
            target="NGDP_RPCH",
            features=["LUR"],
            min_train=10,
            horizon=1,
            step=1,
            strategy="expanding",
        )
        splits = cv.splits()
        # 20 years, min_train=10, horizon=1, step=1 â†’ 10 folds
        assert len(splits) == 10

    def test_train_test_non_overlapping(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(
            panel,
            target="NGDP_RPCH",
            features=["LUR"],
            min_train=10,
            horizon=1,
            step=1,
            strategy="expanding",
        )
        for train_yrs, test_yrs in cv.splits():
            assert max(train_yrs) < min(test_yrs)

    def test_rolling_train_window_constant(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(
            panel,
            target="NGDP_RPCH",
            features=["LUR"],
            min_train=8,
            horizon=1,
            step=1,
            strategy="rolling",
            train_window=8,
        )
        for train_yrs, _ in cv.splits():
            assert len(train_yrs) == 8

    def test_expanding_train_grows(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(
            panel,
            target="NGDP_RPCH",
            features=["LUR"],
            min_train=10,
            horizon=1,
            step=1,
            strategy="expanding",
        )
        train_lengths = [len(t) for t, _ in cv.splits()]
        assert train_lengths == sorted(train_lengths)


# ======================================================================
# Run
# ======================================================================


class TestWalkForwardCVRun:
    def test_returns_walk_forward_result(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR", "PCPIPCH"])
        result = cv.run(Ridge())
        assert isinstance(result, WalkForwardResult)

    def test_metrics_has_expected_columns(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR", "PCPIPCH"])
        result = cv.run(Ridge())
        for col in (
            "fold",
            "train_end",
            "test_start",
            "test_end",
            "rmse",
            "mae",
            "r2",
            "n_test",
        ):
            assert col in result.metrics.columns

    def test_oos_predictions_has_y_true_y_pred(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR", "PCPIPCH"])
        result = cv.run(Ridge())
        assert "y_true" in result.oos_predictions.columns
        assert "y_pred" in result.oos_predictions.columns

    def test_mean_metrics_is_series(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR"])
        result = cv.run(Ridge())
        assert isinstance(result.mean_metrics, pd.Series)

    def test_rmse_is_non_negative(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR"])
        result = cv.run(Ridge())
        assert (result.metrics["rmse"] >= 0).all()

    def test_number_of_folds_matches_splits(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(
            panel, target="NGDP_RPCH", features=["LUR"], min_train=10, horizon=1
        )
        n_splits = len(cv.splits())
        result = cv.run(Ridge())
        assert len(result.metrics) == n_splits

    def test_estimator_not_mutated_across_folds(self):
        """Each fold should receive a fresh clone â€” the original estimator state
        must not be modified by any single fold."""
        panel = make_panel(n_years=20)
        estimator = Ridge(alpha=1.0)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR"])
        cv.run(estimator)
        # Alpha should be unchanged
        assert estimator.alpha == 1.0

    def test_summary_string(self):
        panel = make_panel(n_years=20)
        cv = WalkForwardCV(panel, target="NGDP_RPCH", features=["LUR"])
        result = cv.run(Ridge())
        summary = result.summary()
        assert "WalkForwardCV summary" in summary
        assert "RMSE" in summary
