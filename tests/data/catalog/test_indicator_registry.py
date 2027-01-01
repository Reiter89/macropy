"""Indicator registry ownership and provider coverage."""

from macropy.config.data.config_metadata import INDICATOR_REGISTRY
from macropy.data.catalog.registry import series_for


def test_imf_and_oecd_gdp_variants_keep_distinct_ownership() -> None:
    imf_gdp = INDICATOR_REGISTRY.select(
        concepts=["NGDP_R"], frequency="Q", source="IMF"
    )[0]
    oecd_gdp = INDICATOR_REGISTRY.select(
        concepts=["OECD_QNA_GDP_REAL_SA_XDC"], frequency="Q", source="OECD"
    )[0]

    assert imf_gdp.source == "IMF"
    assert imf_gdp.series_role == "canonical"
    assert oecd_gdp.source == "OECD"
    assert oecd_gdp.series_role == "alternate"
    assert not oecd_gdp.is_default_quarterly


def test_oecd_quarterly_registry_covers_configured_provider_series() -> None:
    configured = {spec.code for spec in series_for("oecd", "Q")}
    registered = {
        spec.code for spec in INDICATOR_REGISTRY.select(frequency="Q", source="OECD")
    }

    assert configured <= registered
    assert "GOV_BOND_YIELD_LT" in registered
