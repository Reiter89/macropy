"""Stable economic workflow API.

Low-level providers, transformations, models, research estimators, and table
presentation are available from their explicit subpackages. Objects exported
here are imported lazily to keep the operational entry point lightweight.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AnnualFetcher": ("macropy.data", "AnnualFetcher"),
    "QuarterlyFetcher": ("macropy.data", "QuarterlyFetcher"),
    "AnnualDataRequest": ("macropy.data", "AnnualDataRequest"),
    "QuarterlyDataRequest": ("macropy.data", "QuarterlyDataRequest"),
    "EconomicDataResult": ("macropy.data", "EconomicDataResult"),
    "SourceStatus": ("macropy.data", "SourceStatus"),
    "DataQualityContract": ("macropy.data", "DataQualityContract"),
    "DataQualityReport": ("macropy.data", "DataQualityReport"),
    "IndicatorQualityRequirement": (
        "macropy.data",
        "IndicatorQualityRequirement",
    ),
    "QUARTERLY_MONITOR_CONTRACT": (
        "macropy.data",
        "QUARTERLY_MONITOR_CONTRACT",
    ),
    "PanelBuilder": ("macropy.data", "PanelBuilder"),
    "PanelStore": ("macropy.data", "PanelStore"),
    "AnnualDataset": ("macropy.data", "AnnualDataset"),
    "RegimeDetector": ("macropy.analysis", "RegimeDetector"),
    "EconomicClock": ("macropy.analysis", "EconomicClock"),
    "DebtDynamics": ("macropy.analysis", "DebtDynamics"),
    "EconomicOutlook": ("macropy.analysis", "EconomicOutlook"),
    "CycleSuggestionEngine": ("macropy.analysis.suggestion", "CycleSuggestionEngine"),
    "MacroDecision": ("macropy.analysis.economic.decision", "MacroDecision"),
    "build_macro_decision": (
        "macropy.analysis.economic.decision",
        "build_macro_decision",
    ),
    "SyntheticFCI": ("macropy.analysis.suggestion", "SyntheticFCI"),
    "resolve_areas": ("macropy.config.data.config_group_helpers", "resolve_areas"),
    "resolve_labeled_areas": ("macropy.config.data.config_group_helpers", "resolve_labeled_areas"),
    "list_groups": ("macropy.config.data.config_group_helpers", "list_groups"),
    "list_indicators": ("macropy.config.data.config_group_helpers", "list_indicators"),
    "country_catalog": ("macropy.config.data.config_group_helpers", "country_catalog"),
    "area_catalog": ("macropy.config.data.config_group_helpers", "area_catalog"),
    "indicator_catalog": ("macropy.config.data.config_group_helpers", "indicator_catalog"),
    "source_catalog": ("macropy.config.data.config_group_helpers", "source_catalog"),
    "IndicatorRegistry": ("macropy.config.data.config_metadata", "IndicatorRegistry"),
    "IndicatorSpec": ("macropy.config.data.config_metadata", "IndicatorSpec"),
    "INDICATOR_REGISTRY": ("macropy.config.data.config_metadata", "INDICATOR_REGISTRY"),
}

STABLE_API = tuple(_EXPORTS)
__all__ = list(STABLE_API)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(
            f"module {__name__!r} has no stable attribute {name!r}; "
            "import specialist objects from macropy.data, macropy.analysis, "
            "macropy.plots, or macropy.presentation."
        )
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
