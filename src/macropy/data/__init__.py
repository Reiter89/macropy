"""Data subpackage — fetch, cache, and store macroeconomic panel data.

Public API
----------
- ``ImfAnnualFetcher``              — IMF SDMX 3.0 fetch → wide DataFrame (with is_forecast)
- ``OecdAnnualFetcher``       — OECD annual rates + DataMapper real-yield supplement
- ``OecdQuarterlyFetcher``   — OECD quarterly indicators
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

from macropy.data.core.aggregation import aggregate_observations
from macropy.data.core.availability import apply_release_lags, availability_report
from macropy.data.core.base_fetcher import BaseFetcher, SourceRegistry
from macropy.data.core.builder import PanelBuilder
from macropy.data.core.contracts import (
    AnnualDataRequest,
    EconomicDataResult,
    QuarterlyDataRequest,
    SourceStatus,
)
from macropy.data.core.coverage import country_indicator_catalog
from macropy.data.core.freshness import quarterly_freshness_report
from macropy.data.core.panel import PanelStore
from macropy.data.core.periods import (
    normalise_frequency,
    normalise_period,
    normalise_periods,
)
from macropy.data.core.quality import (
    QUARTERLY_MONITOR_CONTRACT,
    DataQualityContract,
    DataQualityReport,
    IndicatorQualityRequirement,
    evaluate_data_quality,
)
from macropy.data.fetchers.bis.fetcher_bis import BisFetcher
from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_annual import OecdAnnualFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher
from macropy.data.orchestration.dataset_annual import AnnualDataset
from macropy.data.orchestration.fetcher_annual import AnnualFetcher
from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher
from macropy.data.storage.cache import LocalCache

__all__ = [
    "ImfAnnualFetcher",
    "ImfQuarterlyFetcher",
    "OecdAnnualFetcher",
    "OecdQuarterlyFetcher",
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
