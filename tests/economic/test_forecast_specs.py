"""Tests for validated forecast model specifications and presets."""

import pandas as pd
import pytest

from macropy.analysis.evaluation import (
    ANNUAL_BASELINE_SPEC,
    ANNUAL_COMMON_MACRO_SPEC,
    QUARTERLY_BASELINE_SPEC,
    ForecastModelSpec,
)


def _panel(periods):
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    return pd.DataFrame({"Y": range(len(periods))}, index=index)


def test_baseline_presets_have_equal_calendar_horizons():
    assert ANNUAL_BASELINE_SPEC.horizon_years == 1.0
    assert QUARTERLY_BASELINE_SPEC.horizon_years == 1.0
    assert ANNUAL_BASELINE_SPEC.information_lag == 0
    assert QUARTERLY_BASELINE_SPEC.information_lag == 1


def test_spec_builds_forecaster_with_explicit_policy():
    model = ANNUAL_BASELINE_SPEC.forecaster(eligibility_policy="skip")
    assert model.target == ANNUAL_BASELINE_SPEC.target
    assert model.eligibility_policy == "skip"


def test_spec_rejects_panel_frequency_mismatch():
    quarterly = _panel(pd.period_range("2020Q1", periods=8, freq="Q"))
    with pytest.raises(ValueError, match="does not match"):
        ANNUAL_BASELINE_SPEC.forecaster(quarterly)


def test_with_features_preserves_base_spec_and_deduplicates():
    result = ANNUAL_COMMON_MACRO_SPEC.with_features(
        ("LUR", "CREDIT_GAP"), dataset="Annual: financial", alpha=4.0
    )
    assert result.predictors == ("PCPIPCH", "LUR", "CREDIT_GAP")
    assert result.alpha == 4.0
    assert ANNUAL_COMMON_MACRO_SPEC.predictors == ("PCPIPCH", "LUR")


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"frequency": "M"}, "frequency"),
        ({"target": ""}, "target"),
        ({"predictors": ("Y",)}, "also be a predictor"),
        ({"predictors": ("X", "X")}, "unique"),
        ({"horizon": 0}, "horizon"),
        ({"alpha": -1.0}, "alpha"),
        ({"information_lag": -1}, "information_lag"),
    ],
)
def test_spec_validation(changes, message):
    values = {
        "dataset": "test",
        "frequency": "A",
        "target": "Y",
        "predictors": (),
        "horizon": 1,
        "lags": 1,
        "min_train": 4,
        "alpha": 0.0,
    }
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        ForecastModelSpec(**values)
