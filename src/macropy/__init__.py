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
    "CycleSuggestionEngine": ("macropy.suggestion", "CycleSuggestionEngine"),
    "MacroDecision": ("macropy.decision", "MacroDecision"),
    "build_macro_decision": ("macropy.decision", "build_macro_decision"),
    "SyntheticFCI": ("macropy.suggestion", "SyntheticFCI"),
    "resolve_areas": ("macropy.groups", "resolve_areas"),
    "resolve_labeled_areas": ("macropy.groups", "resolve_labeled_areas"),
    "list_groups": ("macropy.groups", "list_groups"),
    "list_indicators": ("macropy.groups", "list_indicators"),
    "country_catalog": ("macropy.groups", "country_catalog"),
    "indicator_catalog": ("macropy.groups", "indicator_catalog"),
    "source_catalog": ("macropy.groups", "source_catalog"),
    "IndicatorRegistry": ("macropy.metadata", "IndicatorRegistry"),
    "IndicatorSpec": ("macropy.metadata", "IndicatorSpec"),
    "INDICATOR_REGISTRY": ("macropy.metadata", "INDICATOR_REGISTRY"),
}

STABLE_API = tuple(_EXPORTS)
__all__ = list(STABLE_API)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(
            f"module {__name__!r} has no stable attribute {name!r}; "
            "import specialist objects from economic.data, analysis, "
            "evaluation, modelling, presentation, or suggestion."
        )
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
