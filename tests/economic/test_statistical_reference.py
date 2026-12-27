"""Independent reference and invariant tests for statistical workflows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

from macropy.analysis.evaluation import (
    ExpandingRidgeForecaster,
    NaiveForecaster,
    compare_common_sample,
    interval_forecast_metrics,
)
from macropy.analysis.modelling.forecasting.arima import ARIMAForecast


def _panel(values: list[float]) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [["US"], range(2000, 2000 + len(values))],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    return pd.DataFrame({"Y": values}, index=index)


def test_naive_forecast_is_last_observable_value_with_correct_horizon() -> None:
    panel = _panel([10.0, 12.0, 15.0, 14.0, 18.0])
    model = NaiveForecaster(target="Y", dataset="naive", horizon=2, min_train=2)
    result = model.backtest(panel)
    assert result[["origin", "target_period", "prediction", "actual"]].to_dict(
        orient="records"
    ) == [
        {"origin": 2001, "target_period": 2003, "prediction": 12.0, "actual": 14.0},
        {"origin": 2002, "target_period": 2004, "prediction": 15.0, "actual": 18.0},
    ]


def test_information_lag_prevents_unreleased_value_use() -> None:
    panel = _panel([10.0, 12.0, 15.0, 14.0, 18.0])
    model = NaiveForecaster(
        target="Y", dataset="delayed", horizon=1, min_train=2, information_lag=1
    )
    result = model.backtest(panel)
    assert (result["target_period"] == result["origin"] + 1).all()
    assert result.iloc[0]["prediction"] == 12.0
    assert result.iloc[0]["origin"] == 2002


def test_expanding_backtest_has_no_future_value_leakage() -> None:
    original = _panel([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    changed = original.copy()
    changed.loc[("US", 2007), "Y"] = 8000.0
    model = ExpandingRidgeForecaster(
        target="Y", predictors=(), dataset="ridge", horizon=1, lags=2, min_train=3
    )
    left = model.backtest(original)
    right = model.backtest(changed)
    cutoff = left["target_period"] < 2007
    assert left.loc[cutoff, "prediction"].tolist() == pytest.approx(
        right.loc[cutoff, "prediction"].tolist()
    )


def test_ridge_primitive_matches_sklearn_reference() -> None:
    model = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="ridge",
        horizon=1,
        lags=1,
        min_train=2,
        alpha=2.0,
    )
    x_train = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 5.0], [4.0, 7.0]])
    y_train = np.array([2.0, 2.5, 4.0, 5.5])
    x_test = np.array([2.5, 4.0])
    expected = (
        make_pipeline(StandardScaler(), Ridge(alpha=2.0))
        .fit(x_train, y_train)
        .predict(x_test[None, :])[0]
    )
    assert model._ridge_predict(x_train, y_train, x_test) == pytest.approx(expected)


def test_arima_wrapper_matches_direct_statsmodels_forecast() -> None:
    values = [1.0, 1.4, 1.2, 1.8, 2.1, 1.9, 2.5, 2.7, 2.4, 3.0, 3.2, 3.1]
    panel = _panel(values)
    actual = pd.Series(values, index=range(2000, 2012), dtype=float)
    expected = ARIMA(actual, order=(1, 0, 0)).fit().get_forecast(steps=2)
    result = (
        ARIMAForecast(panel, "Y", order=(1, 0, 0), horizon=2, min_obs=10)
        .fit_predict()
        .loc["US"]
    )
    assert result["forecast"].to_numpy() == pytest.approx(
        np.asarray(expected.predicted_mean)
    )


def test_interval_metrics_match_hand_calculation() -> None:
    intervals = pd.DataFrame(
        {
            "actual": [0.0, 3.0],
            "lower": [-1.0, 0.0],
            "upper": [1.0, 2.0],
        }
    )
    result = interval_forecast_metrics(intervals, nominal_coverage=0.80)
    assert result["empirical_coverage"] == pytest.approx(0.5)
    assert result["coverage_gap"] == pytest.approx(-0.3)
    assert result["mean_interval_width"] == pytest.approx(2.0)
    assert result["mean_interval_score"] == pytest.approx(7.0)


def test_model_comparison_requires_same_observations_as_naive_baseline() -> None:
    panel = _panel([1.0, 2.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0])
    naive = NaiveForecaster(target="Y", dataset="naive", horizon=1, min_train=3)
    ridge = ExpandingRidgeForecaster(
        target="Y", predictors=(), dataset="ridge", horizon=1, lags=1, min_train=3
    )
    predictions = pd.concat([naive.backtest(panel), ridge.backtest(panel)])
    comparison = compare_common_sample(predictions, datasets=("naive", "ridge"))
    counts = comparison.sample.groupby("dataset").size()
    assert counts["naive"] == counts["ridge"]
    assert (
        comparison.sample.groupby(["country", "target_period"])["dataset"]
        .nunique()
        .eq(2)
        .all()
    )


def test_interval_metrics_reject_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="lower bounds"):
        interval_forecast_metrics(
            pd.DataFrame({"actual": [1.0], "lower": [2.0], "upper": [0.0]})
        )
