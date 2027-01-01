"""AnnualFetcher — annual IMF, BIS, and OECD orchestration.

``AnnualFetcher`` owns the complete annual data-fetch workflow:

1. **IMF** — annual macro panel, via
   :class:`~macropy.data.AnnualDataset`.  Indicators and country
   list are pulled from ``config_imf_annual.py`` defaults.

2. **BIS central bank policy rate** — end-of-year policy rate from BIS WS_CBPOL,
   via :class:`~macropy.data.BisPolicyRateFetcher`.

3. **BIS private credit-to-GDP** — total private non-financial credit / GDP
   from BIS WS_CREDIT_GAP, via :class:`~macropy.data.BisCreditFetcher`.

4. **BIS credit-to-GDP gap** — Basel III gap (actual ratio minus HP-filtered trend)
   from BIS WS_CREDIT_GAP, via :class:`~macropy.data.BisCreditFetcher`.

5. **BIS debt service ratio** — private sector DSR from BIS WS_DSR,
   via :class:`~macropy.data.BisDebtServiceFetcher`.

6. **BIS residential property prices** — real price index from BIS WS_SPP,
   via :class:`~macropy.data.BisPropertyPriceFetcher`.

7. **BIS real effective exchange rate** — REER broad basket from BIS WS_EER,
   via :class:`~macropy.data.BisEerFetcher`.

8. **OECD DF_FINMARK interest rates** — long-term government bond yield
   (``IRLT`` → ``GOV_BOND_YIELD_LT``) and money market rate (``IR3TIB`` →
   ``MONEY_MARKET_RATE``) from the OECD DF_FINMARK SDMX dataset, via
   :class:`~macropy.data.OecdAnnualFetcher`.  Non-OECD countries
   receive real yields from the configured DataMapper supplement
   (``rltir`` → ``REAL_YIELD_LT``).
   These series unlock ``YIELD_CURVE_SLOPE``, ``REAL_YIELD_LT``, and
   ``REAL_SHORT_RATE`` via :meth:`DerivedIndicators.add_yield_signals`.

All external data sources are left-joined onto the IMF panel.  BIS and OECD
columns are lagged by one year via
:class:`~macropy.analysis.transformation.DerivedIndicators` so they are
immediately usable as leading indicators in CLI and RecessionProbability.

Usage
-----
>>> from macropy import AnnualFetcher
>>>
>>> mf = AnnualFetcher({
...     "groups":  ["EU_CORE", "WORLD"],
...     "start":   "1980",
... })
>>> store   = mf.store           # PanelStore (IMF + BIS enriched)
>>> enriched = mf.enriched       # DerivedIndicators panel (lags, z-score, HP)
>>> bis      = mf.bis_panel      # BIS-only tidy DataFrame (may be empty)
>>>
>>> # Convenience: all BIS concepts fetched, no IMF, useful for testing
>>> bis_only = mf.fetch_bis(ref_areas=["US", "DE"], start_period="1990")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Any, Dict, List, Optional

import pandas as pd

from macropy.config.data.config_sources import source_configs
from macropy.data.core.base_fetcher import BaseFetcher
from macropy.data.core.contracts import (
    AnnualDataRequest,
    EconomicDataResult,
    SourceStatus,
)
from macropy.data.fetchers.bis.fetcher_bis import BisFetcher
from macropy.data.fetchers.imf.fetcher_imf_annual import ImfAnnualFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_annual import OecdAnnualFetcher
from macropy.data.orchestration.enricher import PanelEnricher
from macropy.data.storage.cache import LocalCache

__all__ = ["AnnualFetcher"]

_ANNUAL_SOURCES = source_configs("A")
_BIS_CONCEPTS = _ANNUAL_SOURCES["BIS"].concepts_for("A")
_OECD_CONCEPTS = _ANNUAL_SOURCES["OECD"].concepts_for("A")

logger = setup_logger(__name__)

DEFAULT_MASTER_CONFIG: Dict[str, Any] = {
    "groups": ["G7"],
    "indicators": "default",
    "start": "1980",
}


class AnnualFetcher:
    """Single entry-point that fetches IMF data and enriches it with BIS indicators.

    Parameters
    ----------
    config : dict
        Same config dict accepted by :class:`~macropy.data.AnnualDataset`:

        - ``groups``  — country groups / aliases / ISO-2 codes
        - ``indicators`` — ``"default"`` (default), ``"all"``, or list
        - ``start`` — first year, e.g. ``"1980"``
        - ``end`` — last year, or ``None``
        - ``cache_name`` — optional cache key forwarded to AnnualDataset

    timeout : int
        HTTP timeout in seconds for BIS fetchers.  Default 60.
    retry : int
        Retry count for BIS fetchers on transient errors.  Default 2.
    skip_bis : bool
        Set to ``True`` to skip the BIS enrichment step (IMF only).
        Useful for fast offline / test runs.  Default ``False``.
    skip_oecd : bool
        Set to ``True`` to skip the OECD interest-rate fetch (Step 8).
        The yield-curve columns (``YIELD_CURVE_SLOPE``, ``REAL_YIELD_LT``,
        ``REAL_SHORT_RATE``) will be absent from the enriched panel.
        Default ``False``.
    """

    def __init__(
        self,
        config: AnnualDataRequest | Dict[str, Any] | None = None,
        timeout: int = 60,
        retry: int = 2,
        skip_bis: bool = False,
        skip_oecd: bool = False,
        auto_run: bool = True,
        cache: Optional[LocalCache] = None,
    ) -> None:
        self._request = AnnualDataRequest.from_value(config)
        self._config = {**DEFAULT_MASTER_CONFIG, **self._request.to_config()}
        self._timeout = timeout
        self._retry = retry
        self._skip_bis = skip_bis
        self._skip_oecd = skip_oecd
        self._cache = cache or LocalCache()
        self._use_source_cache = bool(
            self._config.get(
                "use_source_cache", self._config.get("source_cache", False)
            )
        )

        self._imf_fetcher = ImfAnnualFetcher()
        self._bis_fetcher = BisFetcher(timeout=timeout, retry=retry)
        self._oecd_fetcher = OecdAnnualFetcher(timeout=timeout, retry=retry)
        self._fetchers: Dict[str, BaseFetcher] = {
            self._imf_fetcher.source_name: self._imf_fetcher,
            self._bis_fetcher.source_name: self._bis_fetcher,
            self._oecd_fetcher.source_name: self._oecd_fetcher,
        }
        self._source_configs = dict(_ANNUAL_SOURCES)
        self._has_run = False
        if auto_run:
            self.run()

    def run(self) -> "AnnualFetcher":
        """Fetch all configured sources and build the enriched panel."""
        if self._has_run:
            return self

        # -- Step 1: IMF via AnnualDataset --------------------------------
        # Lazy import to avoid circular dependency (dataset ? builder ? ...)
        from macropy.data.orchestration.dataset_annual import AnnualDataset

        self._ds = AnnualDataset(
            self._config, fetcher=self._imf_fetcher, cache=self._cache
        )
        self._store = self._ds.store  # PanelStore

        # Collect all areas present in the IMF panel as the BIS fetch scope
        self._imf_areas: List[str] = list(self._store.countries)

        # -- Step 2: BIS enrichment ------------------------------------
        logger.info(
            "AnnualFetcher: IMF done (%d countries). Running BIS enrichment.",
            len(self._imf_areas),
        )

        start = str(self._config.get("start", "1980"))
        end: Optional[str] = self._config.get("end") or None

        if self._skip_bis:
            logger.info("AnnualFetcher: BIS enrichment skipped (skip_bis=True).")
            self._bis_panel: pd.DataFrame = pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD"] + _BIS_CONCEPTS
            )
        else:
            self._bis_panel = self._fetch_source_panel(
                self._bis_fetcher,
                concepts=_BIS_CONCEPTS,
                ref_areas=self._imf_areas,
                start_period=start,
                end_period=end,
            )

        # -- Step 8: OECD DF_FINMARK interest rates -------------------
        if self._skip_bis or self._skip_oecd:
            logger.info(
                "AnnualFetcher: OECD rates fetch skipped (skip_oecd=True or skip_bis=True)."
            )
            self._oecd_panel: pd.DataFrame = pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD"] + _OECD_CONCEPTS
            )
        else:
            self._oecd_panel = self._fetch_source_panel(
                self._oecd_fetcher,
                concepts=_OECD_CONCEPTS,
                ref_areas=self._imf_areas,
                start_period=start,
                end_period=end,
            )

        # -- Step 3 / finalise: Join all sources + add derived cols ----
        self._enriched = self._build_enriched()
        self._ds.register_source_panels(
            self._source_panels(), full_panel=self._enriched
        )
        self._has_run = True
        return self

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def store(self):
        """``PanelStore`` with the raw IMF panel (no BIS enrichment)."""
        self._ensure_run()
        return self._store

    @property
    def dataset(self):
        """The underlying ``AnnualDataset`` instance."""
        self._ensure_run()
        return self._ds

    @property
    def bis_panel(self) -> pd.DataFrame:
        """Tidy BIS DataFrame with columns ``REF_AREA``, ``TIME_PERIOD``,
        ``CB_POLICY_RATE``, ``CREDIT_TO_GDP``, ``CREDIT_GAP``,
        ``DEBT_SERVICE_RATIO``, ``HOUSE_PRICE_REAL``, ``REER``."""
        self._ensure_run()
        return self._bis_panel

    @property
    def oecd_panel(self) -> pd.DataFrame:
        """Tidy OECD interest rate DataFrame with columns ``REF_AREA``,
        ``TIME_PERIOD``, ``GOV_BOND_YIELD_LT``, ``MONEY_MARKET_RATE``."""
        self._ensure_run()
        return self._oecd_panel

    @property
    def enriched(self) -> pd.DataFrame:
        """IMF actuals enriched with BIS indicators and their 1-year lags,
        plus standard derived features (lags, rolling mean, z-score, HP).
        Use this as the panel for CLI, RecessionProbability, etc."""
        self._ensure_run()
        return self._enriched

    @property
    def available_bis_concepts(self) -> List[str]:
        """BIS concepts that could be returned by ``fetch_bis``."""
        return list(_BIS_CONCEPTS)

    @property
    def sub_fetchers(self) -> Dict[str, BaseFetcher]:
        """BIS dataset fetchers keyed by source name."""
        return self._bis_fetcher.sub_fetchers

    @property
    def source_fetchers(self) -> Dict[str, BaseFetcher]:
        """Datasource-level fetchers used by the master workflow."""
        return dict(self._fetchers)

    @property
    def source_panels(self) -> Dict[str, pd.DataFrame]:
        """Datasource-level panels produced by the master workflow."""
        self._ensure_run()
        return self._source_panels()

    @property
    def source_configs(self):
        """Frequency-aware source capability descriptors for this workflow."""
        return dict(self._source_configs)

    @property
    def request(self) -> AnnualDataRequest:
        """Validated request used to construct this workflow."""
        return self._request

    @property
    def result(self) -> EconomicDataResult:
        """Common annual data and diagnostic contract."""
        self._ensure_run()
        panels = self._source_panels()
        areas = tuple(self._ds.countries)
        statuses = (
            SourceStatus.from_panel(
                "IMF",
                panels["IMF"],
                dataset=_ANNUAL_SOURCES["IMF"].dataset_id or "",
                requested_concepts=self._ds.indicators,
                requested_countries=areas,
            ),
            SourceStatus.from_panel(
                "BIS",
                panels["BIS"],
                dataset=_ANNUAL_SOURCES["BIS"].dataset_id or "",
                state="skipped" if self._skip_bis else None,
                message="Disabled by skip_bis." if self._skip_bis else "",
                requested_concepts=_BIS_CONCEPTS,
                requested_countries=areas,
            ),
            SourceStatus.from_panel(
                "OECD",
                panels["OECD"],
                dataset=_ANNUAL_SOURCES["OECD"].dataset_id or "",
                state="skipped" if self._skip_bis or self._skip_oecd else None,
                message=(
                    "Disabled by source selection."
                    if self._skip_bis or self._skip_oecd
                    else ""
                ),
                requested_concepts=_OECD_CONCEPTS,
                requested_countries=areas,
            ),
        )
        return EconomicDataResult(
            frequency="A",
            panel=self._store.panel,
            enriched=self._enriched,
            source_panels=panels,
            source_status=statuses,
            request=self._request,
            actuals=self._store.actuals,
            projections=self._store.projections,
            provenance=pd.DataFrame([status.__dict__ for status in statuses]),
        )

    def _source_panels(self) -> Dict[str, pd.DataFrame]:
        return {
            "IMF": self._store.actuals,
            "BIS": self._bis_panel,
            "OECD": self._oecd_panel,
        }

    # Convenience pass-through to the underlying store
    @property
    def actuals(self) -> pd.DataFrame:
        """Raw IMF actuals panel (passes through to ``store.actuals``)."""
        self._ensure_run()
        return self._store.actuals

    def actuals_group(self, group: str) -> pd.DataFrame:
        """Pass-through to ``store.actuals_group``."""
        self._ensure_run()
        return self._store.actuals_group(group)

    def describe(self) -> None:
        """Print a human-readable summary of all loaded data sources."""
        self._ensure_run()
        self._ds.describe()

    def _ensure_run(self) -> None:
        if not self._has_run:
            raise RuntimeError("AnnualFetcher has not run yet. Call run() first.")

    # ------------------------------------------------------------------
    # BIS fetch (public — useful standalone)
    # ------------------------------------------------------------------

    def fetch_bis(
        self,
        ref_areas: Optional[List[str]] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch all BIS external indicators without IMF.

        Useful for testing or standalone BIS access.  The returned DataFrame
        has columns ``REF_AREA``, ``TIME_PERIOD``, ``CB_POLICY_RATE``,
        ``CREDIT_TO_GDP``, ``CREDIT_GAP``, ``DEBT_SERVICE_RATIO``,
        ``HOUSE_PRICE_REAL``, ``REER``.

        Parameters
        ----------
        ref_areas:
            ISO-2 codes.  Defaults to all IMF countries fetched in ``__init__``.
        start_period / end_period:
            Year strings.  Defaults to the config ``start``/``end``.
        """
        if ref_areas is None:
            self._ensure_run()
        areas = ref_areas or self._imf_areas
        start = start_period or str(self._config.get("start", "1980"))
        end = end_period or (self._config.get("end") or None)
        return self._bis_fetcher.fetch(
            concepts=_BIS_CONCEPTS,
            ref_areas=areas,
            start_period=start,
            end_period=end,
        )

    def _fetch_source_panel(
        self,
        fetcher: BaseFetcher,
        concepts: List[str],
        ref_areas: List[str],
        start_period: str,
        end_period: Optional[str],
    ) -> pd.DataFrame:
        """Fetch one datasource panel, optionally using the source cache."""
        refresh_cache = bool(self._config.get("refresh_source_cache", False))
        if not self._use_source_cache:
            if getattr(self._cache, "read_only", False):
                raise RuntimeError(
                    "Read-only provider storage requires use_source_cache=True."
                )
            return fetcher.fetch(
                concepts=concepts,
                ref_areas=ref_areas,
                start_period=start_period,
                end_period=end_period,
            )

        cache = self._cache
        if not refresh_cache and cache.exists_source(
            source_name=fetcher.source_name,
            ref_areas=ref_areas,
            concepts=concepts,
            start_period=start_period,
            end_period=end_period,
            frequency="A",
        ):
            logger.info(
                "AnnualFetcher: loaded %s source panel from cache.", fetcher.source_name
            )
            return cache.load_source(
                source_name=fetcher.source_name,
                ref_areas=ref_areas,
                concepts=concepts,
                start_period=start_period,
                end_period=end_period,
                frequency="A",
            )

        if getattr(cache, "read_only", False):
            raise FileNotFoundError(
                f"{fetcher.source_name} annual series are missing from the "
                "indicator database. Update provider data in the Data tab first."
            )

        panel = fetcher.fetch(
            concepts=concepts,
            ref_areas=ref_areas,
            start_period=start_period,
            end_period=end_period,
        )
        if not panel.empty:
            cache.save_source(
                panel,
                source_name=fetcher.source_name,
                ref_areas=ref_areas,
                concepts=concepts,
                start_period=start_period,
                end_period=end_period,
                frequency="A",
            )
        return panel

    # ------------------------------------------------------------------
    # Enrichment
    # ------------------------------------------------------------------

    def _build_enriched(self) -> pd.DataFrame:
        """Build the enriched panel: IMF actuals + BIS + derived features."""
        return PanelEnricher(self._store.actuals).build(
            self._source_panels(),
            self._source_configs,
        )
