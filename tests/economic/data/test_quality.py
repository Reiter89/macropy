"""Tests for reusable economic data-quality contracts."""

import pandas as pd
import pytest

from macropy.data.core.quality import (
    QUARTERLY_MONITOR_CONTRACT,
    DataQualityContract,
    IndicatorQualityRequirement,
    evaluate_data_quality,
)


def _quarterly_panel() -> pd.DataFrame:
    latest_completed = pd.Period.now("Q") - 1
    periods = pd.period_range(latest_completed - 7, periods=8, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US", "DE"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame(
        {
            "NGDP_R_YOY_PCH": range(16),
            "PCPI_YOY_PCH": range(16),
            "LUR": range(16),
        },
        index=index,
        dtype=float,
    )
    panel.loc[("DE", periods[-3:]), "LUR"] = pd.NA
    return panel


def test_quality_report_combines_indicator_and_joint_history_checks():
    report = evaluate_data_quality(_quarterly_panel(), QUARTERLY_MONITOR_CONTRACT)

    assert not report.is_ready
    assert report.countries.set_index("REF_AREA").loc["US", "is_ready"]
    assert not report.countries.set_index("REF_AREA").loc["DE", "is_ready"]
    failure = report.failures().query("REF_AREA == 'DE' and CONCEPT == 'LUR'").iloc[0]
    assert failure["observations"] == 5
    assert failure["staleness_periods"] == 3
    assert "observations 5 < 8" in failure["reason"]


def test_quality_contract_reports_missing_concepts():
    contract = DataQualityContract(
        name="missing_input",
        frequency="Q",
        indicators=(IndicatorQualityRequirement("MISSING", 1),),
        min_complete_periods=1,
    )
    report = evaluate_data_quality(_quarterly_panel(), contract)
    assert (
        report.countries["missing_concepts"]
        .map(lambda value: value == ("MISSING",))
        .all()
    )
    assert not report.countries["is_ready"].any()


def test_quality_contract_rejects_invalid_requirements_and_frequency():
    with pytest.raises(ValueError, match="between 0 and 1"):
        IndicatorQualityRequirement("X", min_coverage_ratio=1.1)
    with pytest.raises(ValueError, match="must be unique"):
        DataQualityContract(
            name="duplicate",
            frequency="Q",
            indicators=(
                IndicatorQualityRequirement("X"),
                IndicatorQualityRequirement("X"),
            ),
        )
    annual_index = pd.MultiIndex.from_product(
        [["US"], [2023, 2024]], names=["REF_AREA", "TIME_PERIOD"]
    )
    annual = pd.DataFrame({"X": [1.0, 2.0]}, index=annual_index)
    with pytest.raises(ValueError, match="does not match"):
        evaluate_data_quality(annual, QUARTERLY_MONITOR_CONTRACT)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"concept": ""}, "concept must not be empty"),
        ({"concept": "X", "min_observations": -1}, "non-negative"),
        ({"concept": "X", "max_staleness_periods": -1}, "non-negative"),
    ],
)
def test_quality_requirement_rejects_invalid_boundaries(kwargs, message):
    with pytest.raises(ValueError, match=message):
        IndicatorQualityRequirement(**kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": "", "frequency": "Q"}, "name must not be empty"),
        ({"name": "x", "frequency": "M"}, "frequency must be"),
        ({"name": "x", "frequency": "Q", "indicators": ()}, "must contain"),
        ({"name": "x", "frequency": "Q", "min_complete_periods": -1}, "non-negative"),
        (
            {"name": "x", "frequency": "Q", "reference_policy": "today"},
            "reference_policy",
        ),
    ],
)
def test_quality_contract_rejects_invalid_boundaries(kwargs, message):
    defaults = {"indicators": (IndicatorQualityRequirement("X"),)}
    defaults.update(kwargs)
    with pytest.raises(ValueError, match=message):
        DataQualityContract(**defaults)


def test_ready_report_and_empty_failure_contract():
    contract = DataQualityContract(
        name="ready",
        frequency="Q",
        indicators=(IndicatorQualityRequirement("X", 2, 1.0),),
        min_complete_periods=2,
    )
    periods = pd.period_range("2024Q1", periods=2, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    report = evaluate_data_quality(
        pd.DataFrame({"X": [1.0, 2.0]}, index=index), contract
    )
    assert report.is_ready
    assert report.failures().empty
    assert report.contract.concepts == ("X",)
