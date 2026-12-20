"""
Economic configuration modules.

This package contains configuration for the economic analysis modules.
Primary data source: IMF (annual, via SDMX 3.0) — see config_economic_imf_annual.py.
External enrichment: BIS indicators and OECD rates — see config_economic_bis.py
and config_economic_oecd.py.
Multi-source orchestration: AnnualFetcher and QuarterlyFetcher in macropy.data.
"""

from macropy.config.config_economic_analysis import (
    ANNUAL_ANALYSIS_INDICATORS,
    CLOCK_INDICATORS,
    LEADING_INDICATORS,
    RECESSION_THRESHOLD,
    REGIME_THRESHOLDS,
    VAR_DEFAULT_INDICATORS,
)
from macropy.config.config_economic_bis import (
    BIS_BASE_URL,
    BIS_SOURCE_CONFIG,
    CREDIT_CONCEPT,
    CREDIT_FLOW,
    POLICY_RATE_CONCEPT,
    POLICY_RATE_FLOW,
)
from macropy.config.config_economic_groups import (
    COUNTRY_GROUPS,
    COUNTRY_NAMES,
    GROUP_ALIASES,
)

# --- IMF economic data ---
from macropy.config.config_economic_imf_annual import (
    IMF_ALL_INDICATORS,
    IMF_BATCH_SIZE,
    IMF_DEFAULT_INDICATORS,
    IMF_FORECAST_LAG,
    IMF_INDICATOR_CATEGORIES,
    IMF_INDICATOR_CATEGORY,
    IMF_SOURCE_CONFIG,
)
from macropy.config.config_economic_imf_quarterly import IMF_QUARTERLY_SOURCE_CONFIG
from macropy.config.config_economic_oecd import OECD_SOURCE_CONFIG
from macropy.config.config_economic_profiles import FEATURE_PROFILES, feature_profile
from macropy.config.config_economic_schema import (
    AREA_COL,
    CONCEPT_COL,
    DECIMAL_PLACES,
    MIN_PERIODS_FOR_TREND,
    PANEL_SCHEMA,
    TIME_COL,
    VALUE_COL,
)
from macropy.config.config_economic_sources import (
    ECONOMIC_SOURCE_REGISTRY,
    aggregation_rules,
    release_lags,
    source_config,
    source_configs,
    validate_source_registry,
)

# --- BIS fetcher constants ---
from macropy.config.source_metadata import EconomicSourceConfig

__all__ = [
    # BIS fetcher constants
    "EconomicSourceConfig",
    "BIS_BASE_URL",
    "BIS_SOURCE_CONFIG",
    "POLICY_RATE_FLOW",
    "POLICY_RATE_CONCEPT",
    "CREDIT_FLOW",
    "CREDIT_CONCEPT",
    "OECD_SOURCE_CONFIG",
    "IMF_QUARTERLY_SOURCE_CONFIG",
    "ECONOMIC_SOURCE_REGISTRY",
    "aggregation_rules",
    "release_lags",
    "source_config",
    "source_configs",
    "validate_source_registry",
    # IMF
    "AREA_COL",
    "TIME_COL",
    "CONCEPT_COL",
    "VALUE_COL",
    "DECIMAL_PLACES",
    "MIN_PERIODS_FOR_TREND",
    "PANEL_SCHEMA",
    "IMF_ALL_INDICATORS",
    "IMF_BATCH_SIZE",
    "IMF_DEFAULT_INDICATORS",
    "IMF_FORECAST_LAG",
    "ANNUAL_ANALYSIS_INDICATORS",
    "VAR_DEFAULT_INDICATORS",
    "CLOCK_INDICATORS",
    "REGIME_THRESHOLDS",
    "LEADING_INDICATORS",
    "RECESSION_THRESHOLD",
    "FEATURE_PROFILES",
    "feature_profile",
    "IMF_INDICATOR_CATEGORIES",
    "IMF_INDICATOR_CATEGORY",
    "COUNTRY_GROUPS",
    "GROUP_ALIASES",
    "COUNTRY_NAMES",
    "IMF_SOURCE_CONFIG",
]
