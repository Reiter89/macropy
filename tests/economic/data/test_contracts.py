"""Tests for economic request, metadata, and result contracts."""

import pandas as pd
import pytest

from macropy import (
    INDICATOR_REGISTRY,
    AnnualDataRequest,
    IndicatorRegistry,
    IndicatorSpec,
    QuarterlyDataRequest,
)
from macropy.config.data.config_sources import (
    aggregation_rules,
    release_lags,
    source_config,
    source_configs,
    validate_source_registry,
)
from macropy.config.data.config_source_metadata import EconomicSourceConfig
from macropy.data import (
    AnnualFetcher,
    EconomicDataResult,
    QuarterlyFetcher,
    SourceStatus,
)


def _panel(frequency: str = "A") -> pd.DataFrame:
    periods = (
        [2023, 2024]
        if frequency == "A"
        else pd.period_range("2023Q1", periods=2, freq="Q")
    )
    index = pd.MultiIndex.from_product(
        [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
    )
    return pd.DataFrame({"Y": [1.0, 2.0]}, index=index)


def test_annual_request_normalises_and_validates():
    request = AnnualDataRequest(
        groups=["g7", "us"], indicators=["NGDP_RPCH"], start="2000", end="2025"
    )
    assert request.groups == ("G7", "US")
    assert request.indicators == ("NGDP_RPCH",)
    assert request.to_config()["groups"] == ["G7", "US"]


def test_quarterly_request_rejects_annual_only_indicator():
    with pytest.raises(KeyError):
        QuarterlyDataRequest(indicators=["NGDP_RPCH"])


def test_request_rejects_reversed_periods():
    with pytest.raises(ValueError):
        AnnualDataRequest(start="2025", end="2020")
    with pytest.raises(ValueError):
        QuarterlyDataRequest(start="2025Q1", end="2024Q4")


def test_registry_preserves_source_specific_gdp_concepts():
    annual = INDICATOR_REGISTRY.select(frequency="A", concepts=["NGDP_R"], source="IMF")
    quarterly = INDICATOR_REGISTRY.select(
        frequency="Q", concepts=["NGDP_R"], source="IMF"
    )
    assert annual[0].dataset == "WEO"
    assert quarterly[0].dataset == "QNEA"


def test_registry_table_contains_methodological_metadata():
    row = INDICATOR_REGISTRY.table(
        frequency="Q", concepts=["NGDP_R"], source="IMF"
    ).iloc[0]
    assert row["seasonal_adjustment"] == "SA"
    assert row["annual_aggregation"] == "sum"
    assert row["release_lag_periods"] == 1


def test_source_status_and_result_status_table():
    panel = _panel()
    status = SourceStatus.from_panel(
        "TEST",
        panel,
        dataset="SAMPLE",
        requested_concepts=["Y"],
        requested_countries=["US"],
    )
    result = EconomicDataResult(
        frequency="A",
        panel=panel,
        enriched=panel,
        source_panels={"TEST": panel},
        source_status=(status,),
        request=AnnualDataRequest(groups="US"),
        actuals=panel,
    )
    table = result.status_table()
    assert table.loc[0, "state"] == "ok"
    assert table.loc[0, "countries"] == 1
    assert table.loc[0, "latest_period"] == 2024
    assert table.loc[0, "coverage_ratio"] == pytest.approx(1.0)
    assert result.provenance_table().loc[0, "dataset"] == "SAMPLE"


def test_result_coverage_catalog_includes_unavailable_configured_pairs():
    panel = _panel("Q")
    status = SourceStatus.from_panel(
        "IMF_QUARTERLY",
        panel,
        requested_concepts=["Y", "MISSING"],
        requested_countries=["US", "DE"],
    )
    result = EconomicDataResult(
        frequency="Q",
        panel=panel,
        enriched=panel,
        source_panels={"IMF_QUARTERLY": panel},
        source_status=(status,),
        request=QuarterlyDataRequest(groups=["US", "DE"]),
        actuals=panel,
    )
    catalog = result.coverage_catalog()
    missing = catalog.loc[
        (catalog["source"] == "IMF_QUARTERLY")
        & (catalog["REF_AREA"] == "DE")
        & (catalog["CONCEPT"] == "MISSING")
    ].iloc[0]
    assert not missing["is_available"]
    assert missing["observations"] == 0


def test_source_status_distinguishes_partial_and_stale():
    panel = _panel().reset_index()
    partial = SourceStatus.from_panel(
        "TEST",
        panel,
        requested_concepts=["Y", "MISSING"],
        requested_countries=["US", "DE"],
    )
    assert partial.state == "partial"
    assert partial.missing_concepts == ("MISSING",)
    assert partial.missing_countries == ("DE",)
    assert partial.coverage_ratio == pytest.approx(0.25)

    freshness = pd.DataFrame({"is_stale": [True, False]})
    stale = SourceStatus.from_panel(
        "TEST",
        panel,
        requested_concepts=["Y"],
        requested_countries=["US"],
        freshness=freshness,
    )
    assert stale.state == "stale"
    assert stale.stale_series == 1


def test_empty_and_skipped_source_statuses_are_explicit():
    empty = pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD", "Y"])
    status = SourceStatus.from_panel(
        "TEST",
        empty,
        state="skipped",
        message="Disabled.",
        requested_concepts=["Y"],
        requested_countries=["US"],
    )
    assert status.state == "skipped"
    assert status.coverage_ratio == 0.0
    assert status.message == "Disabled."


def test_source_registry_is_frequency_aware():
    annual = source_configs("A")
    quarterly = source_configs("Q")

    assert set(annual) == {"IMF", "BIS", "OECD"}
    assert set(quarterly) == {"IMF_QUARTERLY", "BIS", "OECD"}
    assert "REAL_YIELD_LT" in annual["OECD"].concepts_for("A")
    assert "REAL_YIELD_LT" not in quarterly["OECD"].concepts_for("Q")
    assert source_config("IMF_QUARTERLY", "quarterly").dataset_id == "IMF_TOPICAL"


def test_workflows_expose_their_source_capabilities_without_fetching():
    annual = AnnualFetcher(auto_run=False)
    quarterly = QuarterlyFetcher(auto_run=False)

    assert set(annual.source_configs) == {"IMF", "BIS", "OECD"}
    assert set(quarterly.source_configs) == {"IMF_QUARTERLY", "BIS", "OECD"}
    assert quarterly.source_configs["BIS"].concepts_for("Q") == [
        "CB_POLICY_RATE",
        "CREDIT_TO_GDP",
        "CREDIT_GAP",
        "DEBT_SERVICE_RATIO",
        "DSR_HOUSEHOLDS",
        "DSR_CORPORATES",
        "HOUSE_PRICE_REAL",
        "HOUSE_PRICE_NOMINAL",
        "REER",
        "NEER",
    ]


def test_source_registry_merges_methodology_rules():
    quarterly_aggregation = aggregation_rules("Q")
    quarterly_lags = release_lags("Q")

    assert quarterly_aggregation["NGDP"] == "sum"
    assert quarterly_aggregation["CB_POLICY_RATE"] == "last"
    assert quarterly_aggregation["REER"] == "mean"
    assert quarterly_lags["GGR"] == 2
    assert quarterly_lags["GOV_BOND_YIELD_LT"] == 0
    assert quarterly_lags["REAL_SHORT_RATE"] == 1


def test_source_registry_rejects_unknown_combinations():
    with pytest.raises(KeyError):
        source_config("IMF", "Q")
    with pytest.raises(ValueError):
        source_configs("M")


def test_source_descriptor_rejects_invalid_methodology():
    with pytest.raises(ValueError, match="Unsupported aggregation"):
        EconomicSourceConfig(
            source_name="TEST",
            native_frequency="Q",
            output_concepts=("X",),
            supported_frequencies=("Q",),
            frequency_concepts={"Q": ("X",)},
            aggregation_rules={"X": "median"},
        )
    with pytest.raises(ValueError, match="non-negative integers"):
        EconomicSourceConfig(
            source_name="TEST",
            native_frequency="Q",
            output_concepts=("X",),
            supported_frequencies=("Q",),
            frequency_concepts={"Q": ("X",)},
            release_lags={"X": -1},
        )
    with pytest.raises(ValueError, match="absent from output_concepts"):
        EconomicSourceConfig(
            source_name="TEST",
            native_frequency="Q",
            output_concepts=("X",),
            supported_frequencies=("Q",),
            frequency_concepts={"Q": ("MISSING",)},
        )


def test_combined_source_registry_rejects_key_and_rule_conflicts():
    first = EconomicSourceConfig(
        source_name="FIRST",
        native_frequency="Q",
        output_concepts=("X",),
        supported_frequencies=("Q",),
        frequency_concepts={"Q": ("X",)},
        aggregation_rules={"X": "mean"},
    )
    second = EconomicSourceConfig(
        source_name="SECOND",
        native_frequency="Q",
        output_concepts=("X",),
        supported_frequencies=("Q",),
        frequency_concepts={"Q": ("X",)},
        aggregation_rules={"X": "sum"},
    )
    with pytest.raises(ValueError, match="does not match"):
        validate_source_registry({("WRONG", "Q"): first})
    with pytest.raises(ValueError, match="Conflicting aggregation"):
        validate_source_registry({("FIRST", "Q"): first, ("SECOND", "Q"): second})


def test_indicator_registry_rejects_invalid_specs_and_missing_source_coverage():
    with pytest.raises(ValueError, match="Unsupported annual aggregation"):
        IndicatorSpec(
            code="X",
            label="X",
            description="X",
            source="TEST",
            dataset="TEST",
            native_frequency="Q",
            available_frequencies=("Q",),
            annual_aggregation="median",
        )

    source = EconomicSourceConfig(
        source_name="TEST",
        native_frequency="Q",
        output_concepts=("X",),
        supported_frequencies=("Q",),
        frequency_concepts={"Q": ("X",)},
    )
    with pytest.raises(ValueError, match="missing from the indicator registry"):
        IndicatorRegistry(()).validate_source_coverage({("TEST", "Q"): source})
