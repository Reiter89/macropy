"""Data subpackage — fetch, cache, and store macroeconomic panel data.

Public API
----------
- ``ImfAnnualFetcher``              — IMF SDMX 3.0 fetch → wide DataFrame (with is_forecast)
- ``OecdFetcher``         — OECD DF_FINMARK interest rates (gov bond yield, money market rate)
                                + configured DataMapper real-yield supplement
- ``BisFetcher``              — BIS datasource fetcher that merges configured BIS concepts
- ``AnnualFetcher``           — Unified IMF + BIS + OECD orchestrator for the
                                full annual macro panel
- ``BaseFetcher``             — Abstract base class for custom fetchers
- ``SourceRegistry``          — Registry for pipeline wiring
- ``PanelBuilder``            — wide/long DataFrame → MultiIndex panel
- ``LocalCache``              — save/load the panel as Parquet
- ``PanelStore``              — wraps the canonical MultiIndex panel with a slicing API
- ``AnnualDataset``              — high-level facade: config dict → store in one call
- ``BisPolicyRateFetcher``       — end-of-year central bank policy rate from BIS WS_CBPOL
- ``BisCreditFetcher``        — total credit-to-GDP from BIS WS_CREDIT_GAP
"""

from macropy.data.aggregation import aggregate_observations
from macropy.data.availability import apply_release_lags, availability_report
from macropy.data.base_fetcher import BaseFetcher, SourceRegistry
from macropy.data.builder import PanelBuilder
from macropy.data.cache import LocalCache
from macropy.data.contracts import (
    AnnualDataRequest,
    EconomicDataResult,
    QuarterlyDataRequest,
    SourceStatus,
)
from macropy.data.coverage import country_indicator_catalog
from macropy.data.dataset_annual import AnnualDataset
from macropy.data.fetcher_annual import AnnualFetcher
from macropy.data.fetcher_bis import BisFetcher
from macropy.data.fetcher_imf_annual import ImfAnnualFetcher
from macropy.data.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetcher_oecd import OecdFetcher
from macropy.data.fetcher_quarterly import QuarterlyFetcher
from macropy.data.freshness import quarterly_freshness_report
from macropy.data.panel import PanelStore
from macropy.data.periods import (
    normalise_frequency,
    normalise_period,
    normalise_periods,
)
from macropy.data.quality import (
    QUARTERLY_MONITOR_CONTRACT,
    DataQualityContract,
    DataQualityReport,
    IndicatorQualityRequirement,
    evaluate_data_quality,
)

__all__ = [
    "ImfAnnualFetcher",
    "ImfQuarterlyFetcher",
    "OecdFetcher",
    "AnnualFetcher",
    "QuarterlyFetcher",
    "country_indicator_catalog",
    "BaseFetcher",
    "SourceRegistry",
    "PanelBuilder",
    "LocalCache",
    "PanelStore",
    "AnnualDataset",
    "BisFetcher",
    "normalise_frequency",
    "normalise_period",
    "normalise_periods",
    "aggregate_observations",
    "quarterly_freshness_report",
    "apply_release_lags",
    "availability_report",
    "AnnualDataRequest",
    "QuarterlyDataRequest",
    "EconomicDataResult",
    "SourceStatus",
    "DataQualityContract",
    "DataQualityReport",
    "IndicatorQualityRequirement",
    "QUARTERLY_MONITOR_CONTRACT",
    "evaluate_data_quality",
]
