"""Macro-cycle suggestion subpackage.

Public API
----------
``CycleSuggestionEngine``
    Main entry point. Takes an enriched AnnualFetcher panel and returns a
    list of ``SuggestionOutput`` objects (one per country-year).

``SyntheticFCI``
    Standalone FCI computation from 7 macro components.

Result dataclasses (all frozen/immutable)
-----------------------------------------
``SuggestionOutput``, ``CyclePosition``, ``CycleSignalSet``,
``AssetClassAllocation``, ``SectorRanking``, ``IndustryRanking``,
``GeographicAllocation``

Phase constants
---------------
``EconomicPhase``, ``RateEnvironment``, ``FinancialCyclePhase``

Example
-------
::

    from macropy.analysis.suggestion import CycleSuggestionEngine

    engine = CycleSuggestionEngine(areas=["US", "DE", "JP"], years=[2022, 2023])
    results = engine.run(annual_fetcher.enriched)
    df = engine.to_dataframe(results)
"""

from macropy.analysis.suggestion.asset_class_suggestor import AssetClassSuggestor
from macropy.analysis.suggestion.cycle_signals import CycleSignalExtractor
from macropy.analysis.suggestion.cycle_suggestion_engine import (
    FORECAST_TO_ALLOCATION_PHASE,
    CycleSuggestionEngine,
    allocation_phase,
)
from macropy.analysis.suggestion.geography_suggestor import GeographySuggestor
from macropy.analysis.suggestion.phase_adapter import PhaseAdapter
from macropy.analysis.suggestion.sector_suggestor import (
    IndustrySuggestor,
    SectorSuggestor,
)
from macropy.analysis.suggestion.suggestion_result import (
    AssetClassAllocation,
    CyclePosition,
    CycleSignalSet,
    EconomicPhase,
    ETFSuggestionReport,
    FinancialCyclePhase,
    GeographicAllocation,
    IndustryRanking,
    MacroAllocationReport,
    RateEnvironment,
    SectorRanking,
    SuggestionOutput,
)
from macropy.analysis.suggestion.synthetic_fci import SyntheticFCI

__all__ = [
    "CycleSuggestionEngine",
    "FORECAST_TO_ALLOCATION_PHASE",
    "allocation_phase",
    "SyntheticFCI",
    "SuggestionOutput",
    "CyclePosition",
    "CycleSignalSet",
    "AssetClassAllocation",
    "SectorRanking",
    "IndustryRanking",
    "GeographicAllocation",
    "EconomicPhase",
    "RateEnvironment",
    "FinancialCyclePhase",
    "ETFSuggestionReport",
    "MacroAllocationReport",
    "PhaseAdapter",
    "CycleSignalExtractor",
    "AssetClassSuggestor",
    "SectorSuggestor",
    "IndustrySuggestor",
    "GeographySuggestor",
]
