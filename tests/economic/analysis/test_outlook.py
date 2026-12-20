"""Tests for integrated annual/quarterly outlook synthesis."""

from types import SimpleNamespace

import pandas as pd
import pytest

from macropy.analysis import EconomicOutlook


def test_outlook_can_be_constructed_from_completed_fetchers():
    index = pd.MultiIndex.from_tuples([("US", 2024)], names=["REF_AREA", "TIME_PERIOD"])
    annual = pd.DataFrame({"NGDP_RPCH": [2.0]}, index=index)
    quarter_index = pd.MultiIndex.from_tuples(
        [("US", pd.Period("2024Q4", "Q"))], names=["REF_AREA", "TIME_PERIOD"]
    )
    quarterly = pd.DataFrame(
        {"NGDP_R_YOY_PCH": [2.0], "PCPI_YOY_PCH": [2.5]}, index=quarter_index
    )
    outlook = EconomicOutlook.from_fetchers(
        SimpleNamespace(enriched=annual), SimpleNamespace(enriched=quarterly)
    )
    assert outlook.annual_panel is annual
    assert outlook.quarterly_panel is quarterly


def test_outlook_rejects_flat_source_panel():
    flat = pd.DataFrame({"NGDP_RPCH": [2.0]})
    with pytest.raises(ValueError, match="annual panel must use"):
        EconomicOutlook(flat, flat)


def test_integrated_snapshot_reports_missing_required_concept():
    annual_index = pd.MultiIndex.from_tuples(
        [("US", 2024)], names=["REF_AREA", "TIME_PERIOD"]
    )
    quarter_index = pd.MultiIndex.from_tuples(
        [("US", pd.Period("2024Q4", "Q"))], names=["REF_AREA", "TIME_PERIOD"]
    )
    outlook = EconomicOutlook(
        pd.DataFrame({"OTHER": [2.0]}, index=annual_index),
        pd.DataFrame(
            {"NGDP_R_YOY_PCH": [2.0], "PCPI_YOY_PCH": [2.5]},
            index=quarter_index,
        ),
    )
    with pytest.raises(ValueError, match="annual panel is missing.*NGDP_RPCH"):
        outlook.integrated_snapshot()


def test_outlook_uses_latest_complete_cycle_quarter():
    annual_index = pd.MultiIndex.from_tuples(
        [("US", 2024)], names=["REF_AREA", "TIME_PERIOD"]
    )
    annual = pd.DataFrame(
        {
            "NGDP_RPCH": [2.0],
            "GGXWDG_NGDP": [100.0],
            "GGXCNL_NGDP": [-5.0],
            "BCA_NGDPD": [-2.0],
        },
        index=annual_index,
    )
    quarterly_index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2024Q1", periods=6, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    quarterly = pd.DataFrame(
        {
            "NGDP_R_YOY_PCH": [1.0, 1.2, 1.4, 1.6, 1.8, float("nan")],
            "PCPI_YOY_PCH": [2.0, 2.1, 2.2, 2.3, 2.4, 2.5],
            "YIELD_CURVE_SLOPE": [0.5] * 6,
        },
        index=quarterly_index,
    )
    outlook = EconomicOutlook(annual, quarterly)
    snapshot = outlook.integrated_snapshot()
    assert snapshot.loc["US", "latest_quarter"] == pd.Period("2025Q1", "Q")
    assert snapshot.loc["US", "quarterly_growth"] == 1.8
    assert outlook.risk_dashboard().loc["US", "YIELD_CURVE_SLOPE"] == 0.5
