"""Tests for frequency-aware economic data infrastructure."""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.analysis.economic.cycle_dating import CycleDating
from macropy.analysis.economic.economic_clock import EconomicClock
from macropy.analysis.economic.frequency import infer_panel_frequency, period_distance
from macropy.analysis.economic.regime import RegimeDetector
from macropy.analysis.modelling.forecasting.bvar import BVARForecast
from macropy.analysis.modelling.forecasting.periods import future_periods
from macropy.analysis.modelling.supervised.walk_forward_cv import WalkForwardCV
from macropy.analysis.transformation.quarterly import QuarterlyDerivedIndicators
from macropy.config.data.config_group_helpers import resolve_areas
from macropy.data import PanelBuilder, PanelStore
from macropy.data.core.aggregation import aggregate_observations
from macropy.data.core.availability import (
    apply_release_lags,
    availability_report,
)
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.freshness import quarterly_freshness_report
from macropy.data.core.periods import normalise_period, normalise_periods
from macropy.data.fetchers.bis.fetcher_bis import (
    _aggregate_monthly_to_quarterly,
    _period_dict_to_frame,
)
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher


class QuarterlyTestFetcher(BaseFetcher):
    @property
    def source_name(self):
        return "QUARTERLY_TEST"

    def fetch(
        self,
        concepts,
        ref_areas=None,
        start_period=None,
        end_period=None,
        *,
        frequency=None,
    ):
        raise NotImplementedError


def test_normalise_quarter_variants():
    assert normalise_period("2024-Q1", "Q") == pd.Period("2024Q1", freq="Q")
    assert normalise_period("2024Q1", "Q") == pd.Period("2024Q1", freq="Q")
    assert isinstance(normalise_periods(["2024Q1", "2024Q2"], "Q"), pd.PeriodIndex)


def test_validate_quarterly_output_and_reject_mixed_periods():
    fetcher = QuarterlyTestFetcher()
    good = pd.DataFrame({"REF_AREA": ["US"], "TIME_PERIOD": ["2024Q1"], "X": [1.0]})
    fetcher.validate_output(good, frequency="Q")
    bad = pd.DataFrame({"REF_AREA": ["US"], "TIME_PERIOD": ["2024"], "X": [1.0]})
    with pytest.raises(ValueError, match="valid Q periods"):
        fetcher.validate_output(bad, frequency="Q")


def test_quarterly_panel_builder_and_store():
    tidy = pd.DataFrame(
        {
            "REF_AREA": ["US", "US"],
            "TIME_PERIOD": ["2024-Q2", "2024-Q1"],
            "X": [2.0, 1.0],
        }
    )
    panel = PanelBuilder(frequency="Q").build(tidy)
    assert isinstance(panel.index.get_level_values("TIME_PERIOD"), pd.PeriodIndex)
    store = PanelStore(panel)
    assert store.frequency == "Q"
    assert store.snapshot("2024Q1").loc["US", "X"] == 1.0
    assert len(store.window("2024Q1", "2024Q1")) == 1


def test_semantic_monthly_to_quarterly_aggregation():
    monthly = {"US": {"2024-01": 1.0, "2024-02": 2.0, "2024-03": 4.0}}
    last = _aggregate_monthly_to_quarterly(monthly, "RATE", method="last")
    mean = _aggregate_monthly_to_quarterly(monthly, "INDEX", method="mean")
    assert last.loc[0, "RATE"] == 4.0
    assert mean.loc[0, "INDEX"] == pytest.approx(7 / 3, abs=0.01)


def test_native_quarter_dictionary_is_not_annualised():
    frame = _period_dict_to_frame({"US": {"2024-Q1": 1.0, "2024-Q2": 2.0}}, "X", "Q")
    assert list(frame["TIME_PERIOD"]) == [
        pd.Period("2024Q1", "Q"),
        pd.Period("2024Q2", "Q"),
    ]


def test_flow_and_index_aggregation_rules():
    frame = pd.DataFrame(
        {
            "REF_AREA": ["US"] * 4,
            "TIME_PERIOD": ["2024Q1", "2024Q2", "2024Q3", "2024Q4"],
            "FLOW": [1.0, 2.0, 3.0, 4.0],
            "INDEX": [10.0, 20.0, 30.0, 40.0],
        }
    )
    annual = aggregate_observations(
        frame, "A", source_frequency="Q", rules={"FLOW": "sum", "INDEX": "mean"}
    )
    assert annual.loc[0, "FLOW"] == 10.0
    assert annual.loc[0, "INDEX"] == 25.0


def test_registry_aggregation_rules_apply_without_manual_overrides():
    frame = pd.DataFrame(
        {
            "REF_AREA": ["US"] * 4,
            "TIME_PERIOD": ["2024Q1", "2024Q2", "2024Q3", "2024Q4"],
            "NGDP": [1.0, 2.0, 3.0, 4.0],
            "CB_POLICY_RATE": [1.0, 2.0, 3.0, 4.0],
        }
    )
    annual = aggregate_observations(frame, "A", source_frequency="Q")
    assert annual.loc[0, "NGDP"] == 10.0
    assert annual.loc[0, "CB_POLICY_RATE"] == 2.5


def test_imf_parser_reads_quarter_observations():
    payload = {
        "data": {
            "dataSets": [
                {"series": {"0": {"observations": {"0": [1.25], "1": [2.5]}}}}
            ],
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"value": "2024-Q1"}, {"value": "2024-Q2"}],
                            }
                        ]
                    }
                }
            ],
        }
    }
    assert ImfQuarterlyFetcher._parse_observations(payload) == [
        (pd.Period("2024Q1", "Q"), 1.25),
        (pd.Period("2024Q2", "Q"), 2.5),
    ]


def test_quarterly_default_group_expansion():
    from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher

    fetcher = QuarterlyFetcher(auto_run=False)
    groups = fetcher._config["groups"]
    areas = list(
        dict.fromkeys(area for group in groups for area in resolve_areas(group))
    )
    assert "US" in areas
    assert "G7" not in areas


def test_freshness_report_uses_last_completed_quarter():
    frame = pd.DataFrame(
        {
            "REF_AREA": ["US", "US"],
            "TIME_PERIOD": pd.PeriodIndex(["2025Q4", "2026Q1"], freq="Q"),
            "X": [1.0, 2.0],
        }
    )
    report = quarterly_freshness_report(
        frame, reference_period="2026Q2", max_staleness_quarters=1, source="TEST"
    )
    assert report.loc[0, "latest_period"] == pd.Period("2026Q1", "Q")
    assert report.loc[0, "staleness_quarters"] == 1
    assert not bool(report.loc[0, "is_stale"])


def test_freshness_report_flags_missing_series():
    frame = pd.DataFrame(
        {
            "REF_AREA": ["US"],
            "TIME_PERIOD": pd.PeriodIndex(["2026Q1"], freq="Q"),
            "X": [float("nan")],
        }
    )
    report = quarterly_freshness_report(
        frame, concepts=["X", "ABSENT"], reference_period="2026Q2"
    )
    assert set(report["CONCEPT"]) == {"X", "ABSENT"}
    assert (report["observations"] == 0).all()
    assert report["is_stale"].all()


def test_quarterly_derived_growth_and_lag_signals():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2025Q1", periods=5, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame(
        {
            "NGDP": [100.0, 101.0, 102.0, 103.0, 104.0],
            "NGDP_R": [100.0, 100.5, 101.0, 101.5, 102.0],
            "PCPI": [100.0, 101.0, 102.0, 103.0, 104.0],
            "CB_POLICY_RATE": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=index,
    )
    result = QuarterlyDerivedIndicators(panel).add_standard_signals(
        lag_concepts=["CB_POLICY_RATE"]
    )
    assert result.iloc[-1]["NGDP_YOY_PCH"] == pytest.approx(4.0)
    assert result.iloc[-1]["NGDP_R_YOY_PCH"] == pytest.approx(2.0)
    assert result.iloc[-1]["PCPI_YOY_PCH"] == pytest.approx(4.0)
    assert result.iloc[-1]["CB_POLICY_RATE_LAG1Q"] == 4.0


def test_quarterly_growth_does_not_fill_missing_source_quarter():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2024Q1", periods=6, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame(
        {
            "NGDP_R": [100.0, 101.0, 102.0, 103.0, 104.0, float("nan")],
            "PCPI": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
        },
        index=index,
    )
    result = QuarterlyDerivedIndicators(panel).add_standard_signals()
    assert pd.isna(result.iloc[-1]["NGDP_R_QOQ_PCH"])
    assert pd.isna(result.iloc[-1]["NGDP_R_YOY_PCH"])
    assert pd.notna(result.iloc[-1]["PCPI_YOY_PCH"])


def test_quarterly_financial_condition_signals():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2024Q1", periods=5, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame(
        {
            "PCPI": [100.0, 101.0, 102.0, 103.0, 104.0],
            "GOV_BOND_YIELD_LT": [4.0] * 5,
            "MONEY_MARKET_RATE": [2.0] * 5,
            "CB_POLICY_RATE": [2.5] * 5,
        },
        index=index,
    )
    result = QuarterlyDerivedIndicators(panel).add_standard_signals()
    last = result.iloc[-1]
    assert last["YIELD_CURVE_SLOPE"] == 1.5
    assert last["REAL_YIELD_LT"] == pytest.approx(0.0)
    assert last["REAL_SHORT_RATE"] == pytest.approx(-2.0)
    assert last["REAL_POLICY_RATE"] == pytest.approx(-1.5)


def test_quarterly_external_condition_signals():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2024Q1", periods=5, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame(
        {
            "BCA_USD": [-10.0] * 5,
            "NGDP_NSA": [200.0] * 5,
            "FX_XDC_USD": [2.0] * 5,
            "REER_IX": [100.0, 102.0, 104.0, 106.0, 110.0],
        },
        index=index,
    )
    result = QuarterlyDerivedIndicators(panel).add_standard_signals()
    assert result.iloc[-1]["BCA_NGDP_PCT"] == pytest.approx(-10.0)
    assert result.iloc[-1]["REER_YOY_PCH"] == pytest.approx(10.0)


def test_quarterly_gross_debt_uses_trailing_four_quarter_gdp():
    index = pd.MultiIndex.from_product(
        [["DE"], pd.period_range("2024Q1", periods=4, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame(
        {
            "NGDP_NSA": [25.0, 25.0, 25.0, 25.0],
            "GG_DEBT_GROSS_XDC": [50.0, 55.0, 60.0, 65.0],
        },
        index=index,
    )
    result = QuarterlyDerivedIndicators(panel).add_standard_signals()
    assert result.iloc[-1]["GG_DEBT_GROSS_NGDP_PCT"] == pytest.approx(65.0)
    assert result["GG_DEBT_GROSS_NGDP_PCT"].iloc[:3].isna().all()


def test_qnea_configuration_distinguishes_sa_and_nsa():
    from macropy.config.data.fetchers.imf.config_imf_quarterly import (
        IMF_QUARTERLY_SERIES,
    )

    assert IMF_QUARTERLY_SERIES["NGDP"]["seasonal_adjustment"] == "SA"
    assert IMF_QUARTERLY_SERIES["NGDP_NSA"]["seasonal_adjustment"] == "NSA"
    assert IMF_QUARTERLY_SERIES["NGDP_R"]["key"] == "{area}.B1GQ.Q.SA.XDC.Q"
    assert IMF_QUARTERLY_SERIES["NGDP_R"]["seasonal_adjustment"] == "SA"
    assert IMF_QUARTERLY_SERIES["NGDP_R_NSA"]["seasonal_adjustment"] == "NSA"


def test_external_mappings_have_explicit_units_and_flows():
    from macropy.config.data.fetchers.imf.config_imf_quarterly import (
        IMF_QUARTERLY_SERIES,
    )

    assert IMF_QUARTERLY_SERIES["BCA_USD"]["flow"] == "BOP"
    assert IMF_QUARTERLY_SERIES["BCA_USD"]["unit"] == "USD"
    assert IMF_QUARTERLY_SERIES["REER_IX"]["flow"] == "EER"
    assert IMF_QUARTERLY_SERIES["FX_XDC_USD"]["flow"] == "ER"


def test_qgfs_mappings_use_general_government_sector():
    from macropy.config.data.fetchers.imf.config_imf_quarterly import (
        IMF_QUARTERLY_SERIES,
    )

    assert ".S13." in IMF_QUARTERLY_SERIES["GGR"]["key"]
    assert ".S1311B." not in IMF_QUARTERLY_SERIES["GGR"]["key"]
    assert IMF_QUARTERLY_SERIES["GG_DEBT_GROSS_XDC"]["kind"] == "stock"


def test_oecd_fetcher_preserves_native_quarters(monkeypatch):
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {"id": "FREQ", "values": [{"id": "Q"}]},
                    {"id": "MEASURE", "values": [{"id": "IRLT"}]},
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [
                            {"id": "2025-Q4"},
                            {"id": "2026-Q1"},
                        ],
                    }
                ],
            }
        },
        "dataSets": [{"series": {"0:0:0": {"observations": {"0": [4.1], "1": [4.2]}}}}],
    }

    class Response:
        status_code = 200
        url = "https://example.invalid/oecd"
        headers = {}

        @staticmethod
        def json():
            return payload

    import requests

    calls = []

    def fake_get(*args, **kwargs):
        calls.append((args, kwargs))
        return Response()

    monkeypatch.setattr(requests, "get", fake_get)
    result = OecdQuarterlyFetcher().fetch(
        ["GOV_BOND_YIELD_LT"],
        ["US"],
        start_period="2025Q4",
        end_period="2026Q1",
        frequency="Q",
    )
    assert isinstance(result["TIME_PERIOD"].dtype, pd.PeriodDtype)
    assert result["TIME_PERIOD"].tolist() == [
        pd.Period("2025Q4", "Q"),
        pd.Period("2026Q1", "Q"),
    ]
    assert calls[0][1]["params"] == {"startPeriod": "2025-Q4", "endPeriod": "2026-Q1"}


def test_oecd_open_quarterly_query_uses_last_observations(monkeypatch):
    payload = {
        "structure": {
            "dimensions": {
                "series": [
                    {"id": "REF_AREA", "values": [{"id": "USA"}]},
                    {"id": "FREQ", "values": [{"id": "Q"}]},
                    {"id": "MEASURE", "values": [{"id": "IRLT"}]},
                ],
                "observation": [
                    {
                        "id": "TIME_PERIOD",
                        "values": [
                            {"id": "2025-Q4"},
                            {"id": "2026-Q1"},
                        ],
                    }
                ],
            }
        },
        "dataSets": [{"series": {"0:0:0": {"observations": {"0": [4.1], "1": [4.2]}}}}],
    }
    calls = []

    class Response:
        status_code = 200
        url = "https://example.invalid/oecd"
        headers = {}

        @staticmethod
        def json():
            return payload

    import requests

    def fake_get(*args, **kwargs):
        calls.append(kwargs)
        return Response()

    monkeypatch.setattr(requests, "get", fake_get)
    OecdQuarterlyFetcher().fetch(
        ["GOV_BOND_YIELD_LT"], ["US"], start_period="2025Q4", frequency="Q"
    )
    assert "lastNObservations" in calls[0]["params"]
    assert "startPeriod" not in calls[0]["params"]


def test_quarterly_oecd_config_excludes_annual_real_yield():
    from macropy.config.data.fetchers.oecd.config_oecd_common import (
        OECD_QUARTERLY_OUT_CONCEPTS,
    )

    assert "REAL_YIELD_LT" not in OECD_QUARTERLY_OUT_CONCEPTS


def test_quarterly_source_configs_include_financial_cycle_extensions():
    from macropy.config.data.config_sources import source_configs

    sources = source_configs("Q")
    assert {
        "OECD_CLI",
        "BUSINESS_CONFIDENCE",
        "CONSUMER_CONFIDENCE",
        "SHARE_PRICE_INDEX",
    }.issubset(sources["OECD"].concepts_for("Q"))
    assert sources["BIS"].concepts_for("Q") == []


def test_equity_signals_use_quarter_end_returns_and_rolling_risk():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2024Q1", periods=5, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"SHARE_PRICE_INDEX": [100, 110, 99, 121, 121]}, index=index)
    result = QuarterlyDerivedIndicators(panel).add_standard_signals()
    assert result.loc[
        ("US", pd.Period("2024Q2", "Q")), "EQUITY_RETURN_QOQ"
    ] == pytest.approx(10.0)
    assert result.loc[
        ("US", pd.Period("2024Q3", "Q")), "EQUITY_DRAWDOWN_1Y"
    ] == pytest.approx(-10.0)
    assert result["EQUITY_VOLATILITY_1Y"].iloc[:4].isna().all()
    assert result["EQUITY_VOLATILITY_1Y"].iloc[-1] > 0


def test_model_readiness_reports_complete_quarters():
    from macropy.data.core.panel import PanelStore
    from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher

    index = pd.MultiIndex.from_product(
        [["US", "DE"], pd.period_range("2025Q1", periods=4, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"A": range(8), "B": range(8)}, index=index)
    fetcher = object.__new__(QuarterlyFetcher)
    fetcher._has_run = True
    fetcher._enriched = panel
    fetcher._store = PanelStore(panel, frequency="Q")
    report = fetcher.model_readiness(["A", "B"], min_complete_quarters=4)
    assert report["is_ready"].all()
    assert set(report["complete_quarters"]) == {4}


def test_profile_readiness_uses_configured_feature_profile(monkeypatch):
    from macropy.data.core.panel import PanelStore
    from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher

    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2024Q1", periods=4, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"A": range(4)}, index=index)
    monkeypatch.setattr(
        "macropy.data.orchestration.fetcher_quarterly.feature_profile",
        lambda name: ("A",),
    )
    fetcher = object.__new__(QuarterlyFetcher)
    fetcher._has_run = True
    fetcher._enriched = panel
    fetcher._store = PanelStore(panel, frequency="Q")
    assert fetcher.profile_readiness("core_cycle", min_complete_quarters=4)[
        "is_ready"
    ].all()


def test_require_concepts_raises_for_missing_input():
    from macropy.data.core.panel import PanelStore
    from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher

    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2025Q1", periods=4, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"A": range(4)}, index=index)
    fetcher = object.__new__(QuarterlyFetcher)
    fetcher._has_run = True
    fetcher._enriched = panel
    fetcher._store = PanelStore(panel, frequency="Q")
    with pytest.raises(ValueError, match="not ready"):
        fetcher.require_concepts(["A", "MISSING"], min_complete_quarters=1)


def test_frequency_inference_and_period_distance():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2025Q1", periods=2, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"X": [1.0, 2.0]}, index=index)
    assert infer_panel_frequency(panel) == "Q"
    assert period_distance(pd.Period("2025Q1", "Q"), pd.Period("2026Q1", "Q")) == 4


def test_quarterly_regime_and_clock_use_quarterly_defaults():
    index = pd.MultiIndex.from_product(
        [["US"], pd.period_range("2025Q1", periods=5, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame(
        {
            "NGDP_R_YOY_PCH": [1.0, 2.0, -1.0, 1.0, 2.0],
            "PCPI_YOY_PCH": [2.0, 2.5, 5.0, 1.0, 2.0],
            "LUR": [4.0, 4.0, 5.0, 4.5, 4.0],
        },
        index=index,
    )
    regimes = RegimeDetector(panel)
    clock = EconomicClock(panel)
    assert regimes.frequency == "Q"
    assert clock.frequency == "Q"
    assert regimes.detect().loc[("US", pd.Period("2025Q3", "Q"))] == "recession"
    assert (
        clock.classify().loc[("US", pd.Period("2025Q3", "Q")), "quadrant"]
        == "stagflation"
    )


def test_cycle_dating_preserves_quarter_periods():
    import numpy as np

    periods = pd.period_range("2015Q1", periods=40, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    values = 100.0 + np.sin(np.arange(40) * np.pi / 4)
    panel = pd.DataFrame({"PRODUCTION_INDEX": values}, index=index)
    dating = CycleDating(
        panel, indicator="PRODUCTION_INDEX", window=2, min_phase=2, min_cycle=5
    )
    turns = dating.detect_peaks_troughs()
    assert dating.frequency == "Q"
    assert not turns.empty
    assert all(isinstance(period, pd.Period) for period in turns["TIME_PERIOD"])
    expansion = dating.expansion_indicator()
    assert isinstance(expansion.index.get_level_values("TIME_PERIOD"), pd.PeriodIndex)


def test_future_periods_preserve_annual_and_quarterly_types():
    assert future_periods(2025, 3) == [2026, 2027, 2028]
    assert future_periods(pd.Period("2025Q4", "Q"), 3) == [
        pd.Period("2026Q1", "Q"),
        pd.Period("2026Q2", "Q"),
        pd.Period("2026Q3", "Q"),
    ]


def test_quarterly_walk_forward_splits_keep_period_labels():
    index = pd.MultiIndex.from_product(
        [["US", "DE"], pd.period_range("2020Q1", periods=24, freq="Q")],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    panel = pd.DataFrame({"target": range(48), "feature": range(48)}, index=index)
    cv = WalkForwardCV(
        panel,
        target="target",
        features=["feature"],
        min_train=12,
        horizon=4,
        step=4,
    )
    splits = cv.splits()
    assert splits
    train, test = splits[0]
    assert train[-1] == pd.Period("2022Q4", "Q")
    assert test == list(pd.period_range("2023Q1", periods=4, freq="Q"))


def test_quarterly_bvar_forecast_index_advances_by_quarter():
    import numpy as np

    rng = np.random.default_rng(42)
    periods = pd.period_range("2018Q1", periods=32, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame(
        {
            "GROWTH": rng.normal(2.0, 1.0, len(index)),
            "INFLATION": rng.normal(2.0, 0.5, len(index)),
        },
        index=index,
    )
    forecast = BVARForecast(
        panel,
        indicators=["GROWTH", "INFLATION"],
        maxlags=1,
        horizon=4,
        min_obs=16,
        n_draws=10,
    ).fit_predict()
    assert list(forecast.loc["US"].index) == list(
        pd.period_range("2026Q1", periods=4, freq="Q")
    )


def test_release_lag_mask_blocks_unpublished_quarter():
    periods = pd.period_range("2025Q1", periods=4, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame(
        {
            "GDP": [1.0, 2.0, 3.0, 4.0],
            "RATE": [1.0, 2.0, 3.0, 4.0],
        },
        index=index,
    )
    masked = apply_release_lags(panel, "2025Q4", {"GDP": 1, "RATE": 0})
    assert pd.isna(masked.loc[("US", pd.Period("2025Q4", "Q")), "GDP"])
    assert masked.loc[("US", pd.Period("2025Q4", "Q")), "RATE"] == 4.0
    report = availability_report(panel, "2025Q4", {"GDP": 1, "RATE": 0})
    assert report.set_index("CONCEPT").loc["GDP", "observations_masked"] == 1


def test_release_lag_mask_uses_registry_defaults():
    periods = pd.period_range("2025Q1", periods=4, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame(
        {
            "NGDP": [1.0, 2.0, 3.0, 4.0],
            "GOV_BOND_YIELD_LT": [1.0, 2.0, 3.0, 4.0],
        },
        index=index,
    )
    masked = apply_release_lags(panel, "2025Q4")
    assert pd.isna(masked.loc[("US", pd.Period("2025Q4", "Q")), "NGDP"])
    assert masked.loc[("US", pd.Period("2025Q4", "Q")), "GOV_BOND_YIELD_LT"] == 4.0


def test_walk_forward_training_slice_respects_release_lags():
    periods = pd.period_range("2024Q1", periods=8, freq="Q")
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame(
        {
            "target": range(8),
            "feature": range(8),
        },
        index=index,
    )
    cv = WalkForwardCV(
        panel,
        target="target",
        features=["feature"],
        min_train=4,
        horizon=1,
        release_lags={"target": 1, "feature": 1},
    )
    train_periods, _ = cv.splits()[0]
    X_train, y_train = cv._slice(train_periods, as_of=train_periods[-1])
    assert len(X_train) == 3
    assert len(y_train) == 3
    assert X_train.index.get_level_values("TIME_PERIOD").max() == pd.Period(
        "2024Q3", "Q"
    )
