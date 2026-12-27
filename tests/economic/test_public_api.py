"""Tests for stable, research, and experimental economic API boundaries."""

import pytest

import macropy as economic
from macropy.analysis.economic.experimental import MarkovRegimeDetector
from macropy.analysis.modelling.research import PMGModel, VECMForecast


def test_root_all_contains_only_stable_workflows():
    assert set(economic.__all__) == set(economic.STABLE_API)
    assert "AnnualFetcher" in economic.__all__
    assert "EconomicOutlook" in economic.__all__
    assert "PMGModel" not in economic.__all__
    assert "MarkovRegimeDetector" not in economic.__all__
    assert "AnnualDataRequest" in economic.__all__
    assert "QuarterlyDataRequest" in economic.__all__
    assert "EconomicDataResult" in economic.__all__
    assert "INDICATOR_REGISTRY" in economic.__all__
    assert "source_catalog" in economic.__all__
    assert "DataQualityContract" in economic.__all__
    assert "QUARTERLY_MONITOR_CONTRACT" in economic.__all__


def test_specialist_namespaces_are_explicit():
    assert PMGModel.__module__.endswith("supervised.pmg")
    assert VECMForecast.__module__.endswith("forecasting.vecm")
    assert MarkovRegimeDetector.__module__.endswith("analysis.markov")


@pytest.mark.parametrize("name", ["ImfAnnualFetcher", "PanelReg", "PMGModel"])
def test_specialist_objects_are_not_accidental_root_attributes(name):
    with pytest.raises(AttributeError):
        getattr(economic, name)


def test_analysis_defaults_are_not_provider_configuration():
    from macropy.config.analysis import config_analysis as analysis_config
    from macropy.config.data.fetchers.imf import config_imf_annual as provider_config

    assert analysis_config.REGIME_THRESHOLDS["growth_threshold"] == 0.0
    assert analysis_config.VAR_DEFAULT_INDICATORS == ["NGDP_RPCH", "PCPIPCH", "LUR"]
    assert not hasattr(provider_config, "REGIME_THRESHOLDS")
    assert not hasattr(provider_config, "VAR_DEFAULT_INDICATORS")
    assert not hasattr(provider_config, "IMF_DIMENSION_NAMES")
    assert not hasattr(provider_config, "IMF_INDICATORS")


def test_groups_and_panel_schema_are_provider_neutral():
    from macropy.config.data import config_groups as groups_config
    from macropy.config.data.fetchers.imf import config_imf_annual as provider_config
    from macropy.config.analysis import config_schema as schema_config

    assert groups_config.COUNTRY_GROUPS["G7"][0] == "US"
    assert groups_config.GROUP_ALIASES["EM"] == "EMERGING"
    assert groups_config.COUNTRY_NAMES["DE"] == "Germany"
    assert schema_config.PANEL_SCHEMA["area_col"] == "REF_AREA"
    assert schema_config.PANEL_SCHEMA["time_col"] == "TIME_PERIOD"
    assert not hasattr(provider_config, "COUNTRY_GROUPS")
    assert not hasattr(provider_config, "GROUP_ALIASES")
    assert not hasattr(provider_config, "COUNTRY_NAMES")
    assert not hasattr(provider_config, "PANEL_SCHEMA")


def test_dataset_specific_bis_fetchers_are_not_data_api():
    import macropy.data as data

    assert "BisFetcher" in data.__all__
    assert "BisPolicyRateFetcher" not in data.__all__
    assert "BisCreditFetcher" not in data.__all__
