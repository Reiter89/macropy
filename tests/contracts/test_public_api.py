"""Stable macro workflow exports."""

import macropy


def test_stable_exports():
    expected = {
        "INDICATOR_REGISTRY",
        "resolve_areas",
        "AnnualFetcher",
        "DebtDynamics",
        "list_indicators",
        "SourceStatus",
        "QuarterlyFetcher",
        "SyntheticFCI",
        "PanelStore",
        "DataQualityContract",
        "source_catalog",
        "DataQualityReport",
        "IndicatorQualityRequirement",
        "PanelBuilder",
        "EconomicDataResult",
        "RegimeDetector",
        "QuarterlyDataRequest",
        "AnnualDataset",
        "IndicatorRegistry",
        "IndicatorSpec",
        "indicator_catalog",
        "MacroDecision",
        "build_macro_decision",
        "EconomicClock",
        "QUARTERLY_MONITOR_CONTRACT",
        "resolve_labeled_areas",
        "AnnualDataRequest",
        "list_groups",
        "EconomicOutlook",
        "country_catalog",
        "area_catalog",
        "CycleSuggestionEngine",
    }
    assert set(macropy.__all__) == expected
    assert all(hasattr(macropy, name) for name in expected)
