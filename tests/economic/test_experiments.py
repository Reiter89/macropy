"""Tests for package-level forecast experiment orchestration."""

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.evaluation import (
    ExpandingRidgeForecaster,
    compare_annual_quarterly,
    compare_common_sample,
    run_backtests,
)


def _panel(periods, values):
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    return pd.DataFrame({"Y": values}, index=index)


def _predictions(dataset, periods, errors):
    return pd.DataFrame(
        {
            "dataset": dataset,
            "country": "US",
            "origin": [period - 1 for period in periods],
            "target_period": periods,
            "actual": np.arange(1.0, len(periods) + 1),
            "prediction": np.arange(1.0, len(periods) + 1) + errors,
            "error": errors,
        }
    )


def test_run_backtests_collects_predictions_and_eligibility():
    panel = _panel(range(2000, 2012), np.arange(12.0))
    models = [
        ExpandingRidgeForecaster(
            target="Y",
            predictors=(),
            dataset=label,
            horizon=1,
            lags=1,
            min_train=4,
        )
        for label in ("base", "alternative")
    ]

    result = run_backtests([(model, panel) for model in models])

    assert set(result.predictions["dataset"]) == {"base", "alternative"}
    assert set(result.eligibility["dataset"]) == {"base", "alternative"}
    assert result.eligibility["is_eligible"].all()
    assert set(result.predictions_for("base")["dataset"]) == {"base"}


def test_run_backtests_rejects_duplicate_dataset_labels():
    panel = _panel(range(2000, 2010), np.arange(10.0))
    model = ExpandingRidgeForecaster(
        target="Y",
        predictors=(),
        dataset="duplicate",
        horizon=1,
        lags=1,
        min_train=4,
    )
    with pytest.raises(ValueError, match="unique"):
        run_backtests(((model, panel), (model, panel)))


def test_compare_common_sample_returns_aligned_scores():
    base = _predictions("base", [2020, 2021, 2022], [1.0, 1.0, 1.0])
    rich = _predictions("rich", [2021, 2022], [0.5, 0.5])

    result = compare_common_sample(pd.concat([base, rich], ignore_index=True))

    assert set(result.sample["target_period"]) == {2021, 2022}
    assert result.by_country.loc[("US", "base"), "forecasts"] == 2
    assert result.aggregate.loc["rich", "MAE"] == pytest.approx(0.5)
    deltas = result.deltas("base")
    assert deltas.loc[("rich", "RMSE"), "improvement"] == pytest.approx(0.5)
    decision = result.decisions("base").loc["rich"]
    assert decision["assessment"] == "supported"
    assert decision["country_RMSE_win_ratio"] == pytest.approx(1.0)


def test_compare_annual_quarterly_matches_q4_years():
    annual = _predictions("annual", [2021, 2022], [1.0, 1.0])
    quarters = pd.PeriodIndex(["2021Q4", "2022Q1", "2022Q4"], freq="Q")
    quarterly = _predictions("quarterly", quarters, [0.5, 5.0, 0.5])

    result = compare_annual_quarterly(annual, quarterly)

    assert len(result.sample) == 4
    assert set(result.sample["target_year"]) == {2021, 2022}
    assert result.aggregate.loc["quarterly", "MAE"] == pytest.approx(0.5)


def test_run_backtests_handles_no_experiments():
    result = run_backtests(())
    assert result.predictions.empty
    assert result.eligibility.empty


def test_comparison_decision_rejects_worse_candidate():
    base = _predictions("base", [2020, 2021], [0.5, 0.5])
    worse = _predictions("worse", [2020, 2021], [1.0, 1.0])
    result = compare_common_sample(pd.concat([base, worse], ignore_index=True))
    decision = result.decisions("base").loc["worse"]
    assert decision["assessment"] == "not_supported"
    assert decision["RMSE_improvement"] < 0


def test_comparison_decision_validates_reference():
    base = _predictions("base", [2020, 2021], [0.5, 0.5])
    rich = _predictions("rich", [2020, 2021], [0.4, 0.4])
    result = compare_common_sample(pd.concat([base, rich], ignore_index=True))
    with pytest.raises(ValueError, match="Reference dataset"):
        result.decisions("missing")
