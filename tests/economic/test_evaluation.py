"""Tests for shared annual/quarterly forecast evaluation."""

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.evaluation import (
    ExpandingRidgeForecaster,
    common_prediction_sample,
    feature_availability,
    forecast_metrics,
    matched_year_end,
    panel_coverage,
    panel_forecast_to_predictions,
    select_available_features,
)


def _panel(periods, values, *, country="US", column="Y"):
    index = pd.MultiIndex.from_product(
        [[country], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    return pd.DataFrame({column: values}, index=index)


def test_expanding_forecaster_returns_canonical_predictions():
    panel = _panel(range(2000, 2020), np.linspace(1.0, 3.0, 20))
    model = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="annual",
        horizon=1,
        lags=2,
        min_train=5,
    )
    result = model.backtest(panel)
    assert not result.empty
    assert set(["dataset", "country", "origin", "target_period", "error"]).issubset(
        result
    )
    assert (result["target_period"] == result["origin"] + 1).all()


def test_matched_year_end_uses_common_q4_targets():
    annual = pd.DataFrame(
        {
            "dataset": ["annual"] * 2,
            "country": ["US"] * 2,
            "origin": [2020, 2021],
            "target_period": [2021, 2022],
            "actual": [1.0, 2.0],
            "prediction": [1.1, 1.9],
            "error": [0.1, -0.1],
        }
    )
    quarterly = pd.DataFrame(
        {
            "dataset": ["quarterly"] * 3,
            "country": ["US"] * 3,
            "origin": pd.PeriodIndex(["2020Q4", "2021Q1", "2021Q4"], freq="Q"),
            "target_period": pd.PeriodIndex(["2021Q4", "2022Q1", "2022Q4"], freq="Q"),
            "actual": [1.0, 1.5, 2.0],
            "prediction": [1.2, 1.4, 2.1],
            "error": [0.2, -0.1, 0.1],
        }
    )
    matched = matched_year_end(annual, quarterly)
    assert len(matched) == 4
    assert set(matched["target_year"]) == {2021, 2022}


def test_forecast_metrics():
    frame = pd.DataFrame(
        {
            "dataset": ["x", "x"],
            "country": ["US", "US"],
            "origin": [2020, 2021],
            "target_period": [2021, 2022],
            "actual": [1.0, -2.0],
            "prediction": [2.0, -1.0],
            "error": [1.0, 1.0],
        }
    )
    metrics = forecast_metrics(frame)
    assert metrics["MAE"] == pytest.approx(1.0)
    assert metrics["RMSE"] == pytest.approx(1.0)
    assert metrics["direction_accuracy"] == pytest.approx(1.0)


def test_panel_forecast_adapter_preserves_period_type():
    periods = pd.period_range("2024Q1", periods=3, freq="Q")
    actual = _panel(periods, [1.0, 2.0, 3.0])
    forecast = _panel(periods[1:], [1.5, 2.5])
    result = panel_forecast_to_predictions(
        forecast, actual, target="Y", dataset="VAR", horizon=1
    )
    assert result["origin"].tolist() == list(periods[:2])
    assert result["target_period"].tolist() == list(periods[1:])


def test_panel_coverage_reports_each_country_history():
    panel = pd.concat(
        [
            _panel(range(2000, 2003), [1.0, 2.0, 3.0], country="US"),
            _panel(range(2001, 2003), [4.0, 5.0], country="DE"),
        ]
    )
    result = panel_coverage(panel, "Y", dataset="Annual WEO")
    assert set(result["country"]) == {"US", "DE"}
    assert result.set_index("country").loc["US", "observations"] == 3
    assert (result["dataset"] == "Annual WEO").all()


def test_common_prediction_sample_uses_identical_origins():
    frame = pd.DataFrame(
        {
            "dataset": ["base", "rich", "base"],
            "country": ["US", "US", "US"],
            "origin": [2020, 2020, 2021],
            "target_period": [2021, 2021, 2022],
            "actual": [1.0, 1.0, 2.0],
            "prediction": [0.9, 1.1, 2.2],
            "error": [-0.1, 0.1, 0.2],
        }
    )
    result = common_prediction_sample(frame, datasets=["base", "rich"])
    assert len(result) == 2
    assert set(result["target_period"]) == {2021}


def test_forecaster_reports_and_enforces_country_eligibility():
    periods = range(2000, 2010)
    us = _panel(periods, np.arange(10.0)).assign(X=np.arange(10.0))
    de = _panel(periods, np.arange(10.0), country="DE").assign(X=np.nan)
    panel = pd.concat([us, de]).sort_index()
    strict = ExpandingRidgeForecaster(
        target="Y",
        predictors=("X",),
        dataset="annual",
        horizon=1,
        lags=2,
        min_train=3,
    )

    eligibility = strict.eligibility(panel)
    by_country = eligibility.set_index("country")
    assert bool(by_country.loc["US", "is_eligible"])
    assert not bool(by_country.loc["DE", "is_eligible"])
    assert "usable samples 0" in by_country.loc["DE", "reason"]
    with pytest.raises(ValueError, match="DE"):
        strict.backtest(panel)

    permissive = ExpandingRidgeForecaster(
        target="Y",
        predictors=("X",),
        dataset="annual",
        horizon=1,
        lags=2,
        min_train=3,
        eligibility_policy="skip",
    )
    assert set(permissive.backtest(panel)["country"]) == {"US"}


def test_latest_eligibility_accounts_for_information_lag():
    panel = _panel(range(2000, 2008), np.arange(8.0))
    model = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="annual",
        horizon=1,
        lags=1,
        min_train=6,
        eligibility_policy="skip",
    )

    assert bool(model.eligibility(panel, mode="latest").iloc[0]["is_eligible"])
    delayed = model.eligibility(panel, mode="latest", information_lag=2).iloc[0]
    assert not bool(delayed["is_eligible"])
    assert delayed["information_lag"] == 2
    assert model.latest(panel, information_lag=2).empty


def test_backtest_eligibility_accounts_for_model_information_lag():
    panel = _panel(range(2000, 2010), np.arange(10.0))
    current = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="current",
        horizon=1,
        lags=1,
        min_train=3,
    )
    delayed = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="delayed",
        horizon=1,
        lags=1,
        min_train=3,
        information_lag=1,
    )

    current_samples = current.eligibility(panel).iloc[0]["usable_samples"]
    delayed_status = delayed.eligibility(panel).iloc[0]
    assert delayed_status["information_lag"] == 1
    assert delayed_status["usable_samples"] == current_samples - 1
    predictions = delayed.backtest(panel)
    assert (predictions["target_period"] == predictions["origin"] + 1).all()


def test_latest_requires_complete_information_window():
    panel = _panel(range(2000, 2010), np.arange(10.0))
    panel.iloc[-2, 0] = np.nan
    model = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="latest",
        horizon=1,
        lags=1,
        min_train=3,
        information_lag=1,
        eligibility_policy="skip",
    )
    status = model.eligibility(panel, mode="latest").iloc[0]
    assert not bool(status["is_eligible"])
    assert "latest information window" in status["reason"]
    assert model.latest(panel).empty


def test_feature_selection_has_explicit_missing_policy():
    panel = _panel(range(2000, 2003), [1.0, 2.0, 3.0]).assign(X=[1.0, np.nan, 2.0])
    availability = feature_availability(panel, ("X", "MISSING"))
    status = availability.set_index("feature")
    assert status.loc["X", "countries_with_data"] == 1
    assert not bool(status.loc["MISSING", "is_present"])
    with pytest.raises(ValueError, match="MISSING"):
        select_available_features(panel, ("X", "MISSING"))
    assert select_available_features(panel, ("X", "MISSING"), policy="skip") == ("X",)


def test_forecaster_rejects_invalid_eligibility_policy():
    panel = _panel(range(2000, 2005), np.arange(5.0))
    model = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="annual",
        horizon=1,
        lags=1,
        min_train=2,
        eligibility_policy="ignore",
    )
    with pytest.raises(ValueError, match="eligibility_policy"):
        model.backtest(panel)


def test_feature_availability_handles_no_candidates():
    panel = _panel(range(2000, 2003), [1.0, 2.0, 3.0])
    availability = feature_availability(panel, ())
    assert availability.empty
    assert "is_present" in availability
    assert select_available_features(panel, (), policy="skip") == ()
