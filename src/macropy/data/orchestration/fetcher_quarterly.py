"""Orchestration for the native quarterly macroeconomic panel."""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Any, Dict

import pandas as pd

from macropy.analysis.transformation.quarterly import QuarterlyDerivedIndicators
from macropy.config.analysis.config_profiles import feature_profile
from macropy.config.data.config_group_helpers import resolve_areas
from macropy.config.data.config_sources import (
    release_lags,
    source_configs,
)
from macropy.config.data.fetchers.imf.config_imf_quarterly import (
    IMF_QUARTERLY_DEFAULT_CONCEPTS,
    IMF_QUARTERLY_SERIES,
)
from macropy.data.core.availability import apply_release_lags, availability_report
from macropy.data.core.builder import PanelBuilder
from macropy.data.core.contracts import (
    EconomicDataResult,
    QuarterlyDataRequest,
    SourceStatus,
)
from macropy.data.core.freshness import quarterly_freshness_report
from macropy.data.core.panel import PanelStore
from macropy.data.core.quality import (
    QUARTERLY_MONITOR_CONTRACT,
    DataQualityContract,
    DataQualityReport,
    IndicatorQualityRequirement,
    evaluate_data_quality,
)
from macropy.data.fetchers.bis.fetcher_bis import BisFetcher
from macropy.data.fetchers.imf.fetcher_imf_quarterly import ImfQuarterlyFetcher
from macropy.data.fetchers.oecd.fetcher_oecd_quarterly import OecdQuarterlyFetcher
from macropy.data.storage.cache import LocalCache

__all__ = ["QuarterlyFetcher"]

_QUARTERLY_SOURCES = source_configs("Q")
_BIS_CONCEPTS = _QUARTERLY_SOURCES["BIS"].concepts_for("Q")
_OECD_CONCEPTS = _QUARTERLY_SOURCES["OECD"].concepts_for("Q")
_QUARTERLY_RELEASE_LAGS = release_lags("Q")

logger = setup_logger(__name__)

DEFAULT_QUARTERLY_CONFIG: Dict[str, Any] = {
    "groups": ["G7"],
    "indicators": "default",
    "start": "2000Q1",
    "end": None,
    "max_staleness_quarters": 2,
    "stale_policy": "warn",
}


class QuarterlyFetcher:
    """Build a quarterly IMF and OECD panel, with BIS opt-in."""

    def __init__(
        self,
        config: QuarterlyDataRequest | Dict[str, Any] | None = None,
        *,
        timeout: int = 120,
        retry: int = 2,
        skip_bis: bool = True,
        skip_oecd: bool = False,
        auto_run: bool = True,
        cache: LocalCache | None = None,
    ) -> None:
        """Create a quarterly workflow; BIS is skipped unless explicitly enabled."""
        self._request = QuarterlyDataRequest.from_value(config)
        self._config = {**DEFAULT_QUARTERLY_CONFIG, **self._request.to_config()}
        self._skip_bis = skip_bis
        self._skip_oecd = skip_oecd
        self._cache = cache or LocalCache()
        self._source_configs = dict(_QUARTERLY_SOURCES)
        self._imf_fetcher = ImfQuarterlyFetcher(timeout=timeout)
        self._bis_fetcher = BisFetcher(timeout=timeout, retry=retry)
        self._oecd_fetcher = OecdQuarterlyFetcher(timeout=timeout, retry=retry)
        self._has_run = False
        if auto_run:
            self.run()

    def run(self) -> "QuarterlyFetcher":
        """Fetch configured sources and build the quarterly panel."""
        if self._has_run:
            return self
        groups = self._config["groups"]
        if isinstance(groups, str):
            areas = resolve_areas(groups)
        else:
            areas = list(
                dict.fromkeys(area for group in groups for area in resolve_areas(group))
            )
        self._areas = tuple(areas)
        concepts = self._resolve_concepts(self._config.get("indicators", "default"))
        start = self._config.get("start")
        end = self._config.get("end")

        self._imf_panel = self._fetch_source_panel(
            self._imf_fetcher,
            concepts,
            areas,
            start_period=start,
            end_period=end,
            frequency="Q",
        )
        if self._skip_bis:
            self._bis_panel = pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD", *_BIS_CONCEPTS]
            )
        else:
            self._bis_panel = self._fetch_source_panel(
                self._bis_fetcher,
                _BIS_CONCEPTS,
                areas,
                start_period=str(start)[:4] if start else None,
                end_period=str(end)[:4] if end else None,
                frequency="Q",
            )

        if self._skip_oecd:
            self._oecd_panel = pd.DataFrame(
                columns=["REF_AREA", "TIME_PERIOD", *_OECD_CONCEPTS]
            )
        else:
            self._oecd_panel = self._fetch_source_panel(
                self._oecd_fetcher,
                _OECD_CONCEPTS,
                areas,
                start_period=start,
                end_period=end,
                frequency="Q",
            )

        frames = [
            frame
            for frame in (self._imf_panel, self._bis_panel, self._oecd_panel)
            if not frame.empty
        ]
        if not frames:
            raise ValueError(
                "No quarterly observations were returned by the configured sources."
            )
        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(frame, on=["REF_AREA", "TIME_PERIOD"], how="outer")
        self._panel = PanelBuilder(frequency="Q").build(merged)
        self._store = PanelStore(self._panel, frequency="Q")
        self._enriched = QuarterlyDerivedIndicators(self._panel).add_standard_signals(
            lag_concepts=[
                concept
                for concept in ("CB_POLICY_RATE", "CREDIT_GAP", "REER")
                if concept in self._panel
            ]
        )
        reports = [
            quarterly_freshness_report(
                self._imf_panel,
                concepts=concepts,
                max_staleness_quarters=int(self._config["max_staleness_quarters"]),
                source="IMF_QUARTERLY",
            )
        ]
        if not self._bis_panel.empty:
            reports.append(
                quarterly_freshness_report(
                    self._bis_panel,
                    concepts=_BIS_CONCEPTS,
                    max_staleness_quarters=int(self._config["max_staleness_quarters"]),
                    source="BIS",
                )
            )
        if not self._oecd_panel.empty:
            reports.append(
                quarterly_freshness_report(
                    self._oecd_panel,
                    concepts=_OECD_CONCEPTS,
                    max_staleness_quarters=int(self._config["max_staleness_quarters"]),
                    source="OECD",
                )
            )
        self._freshness = pd.concat(reports, ignore_index=True)
        self._apply_stale_policy()
        self._has_run = True
        logger.info(
            "QuarterlyFetcher: built %d country-quarter rows.", len(self._panel)
        )
        return self

    @staticmethod
    def _resolve_concepts(selection: Any) -> list[str]:
        if selection == "default":
            return list(IMF_QUARTERLY_DEFAULT_CONCEPTS)
        if selection == "all":
            return list(IMF_QUARTERLY_SERIES)
        concepts = list(selection)
        unknown = [item for item in concepts if item not in IMF_QUARTERLY_SERIES]
        if unknown:
            raise ValueError(f"Unknown quarterly IMF concepts: {unknown}")
        return concepts

    def _fetch_source_panel(
        self,
        fetcher: Any,
        concepts: list[str],
        areas: list[str],
        *,
        start_period: str | None,
        end_period: str | None,
        frequency: str,
    ) -> pd.DataFrame:
        """Use the configured persistent source cache when requested."""
        use_cache = bool(self._config.get("use_source_cache", False))
        cache_args = {
            "source_name": fetcher.source_name,
            "ref_areas": areas,
            "concepts": concepts,
            "start_period": start_period,
            "end_period": end_period,
            "frequency": "Q",
        }
        refresh_cache = bool(self._config.get("refresh_source_cache", False))
        if use_cache and not refresh_cache and self._cache.exists_source(**cache_args):
            logger.info("QuarterlyFetcher: loaded %s from cache.", fetcher.source_name)
            return self._cache.load_source(**cache_args)
        if getattr(self._cache, "read_only", False):
            raise FileNotFoundError(
                f"{fetcher.source_name} quarterly series are missing from the "
                "indicator database. Update provider data in the Data tab first."
            )
        panel = fetcher.fetch(
            concepts,
            areas,
            start_period=start_period,
            end_period=end_period,
            frequency=frequency,
        )
        if use_cache and not panel.empty:
            self._cache.save_source(panel, **cache_args)
        return panel

    @property
    def panel(self) -> pd.DataFrame:
        self._ensure_run()
        return self._panel

    @property
    def store(self) -> PanelStore:
        self._ensure_run()
        return self._store

    @property
    def enriched(self) -> pd.DataFrame:
        """Quarterly panel with frequency-correct growth, inflation, and lags."""
        self._ensure_run()
        return self._enriched

    @property
    def imf_panel(self) -> pd.DataFrame:
        self._ensure_run()
        return self._imf_panel

    @property
    def bis_panel(self) -> pd.DataFrame:
        self._ensure_run()
        return self._bis_panel

    @property
    def oecd_panel(self) -> pd.DataFrame:
        self._ensure_run()
        return self._oecd_panel

    @property
    def source_panels(self) -> Dict[str, pd.DataFrame]:
        self._ensure_run()
        return {
            "IMF_QUARTERLY": self._imf_panel,
            "BIS": self._bis_panel,
            "OECD": self._oecd_panel,
        }

    @property
    def source_configs(self):
        """Frequency-aware source capability descriptors for this workflow."""
        return dict(self._source_configs)

    @property
    def request(self) -> QuarterlyDataRequest:
        """Validated request used to construct this workflow."""
        return self._request

    @property
    def result(self) -> EconomicDataResult:
        """Common quarterly data and diagnostic contract."""
        self._ensure_run()
        panels = self.source_panels
        areas = self._areas
        imf_concepts = tuple(
            self._resolve_concepts(self._config.get("indicators", "default"))
        )
        freshness_by_source = {
            name: self._freshness.loc[self._freshness["source"] == name]
            for name in self._freshness["source"].dropna().unique()
        }
        imf_datasets = ",".join(
            sorted({IMF_QUARTERLY_SERIES[concept]["flow"] for concept in imf_concepts})
        )
        statuses = (
            SourceStatus.from_panel(
                "IMF_QUARTERLY",
                panels["IMF_QUARTERLY"],
                dataset=str(imf_datasets or ""),
                retrieved_at=self._imf_fetcher.retrieved_at,
                requested_concepts=imf_concepts,
                requested_countries=areas,
                freshness=freshness_by_source.get("IMF_QUARTERLY"),
            ),
            SourceStatus.from_panel(
                "BIS",
                panels["BIS"],
                dataset=_QUARTERLY_SOURCES["BIS"].dataset_id or "",
                state="skipped" if self._skip_bis else None,
                message="Disabled by skip_bis." if self._skip_bis else "",
                requested_concepts=_BIS_CONCEPTS,
                requested_countries=areas,
                freshness=freshness_by_source.get("BIS"),
            ),
            SourceStatus.from_panel(
                "OECD",
                panels["OECD"],
                dataset=_QUARTERLY_SOURCES["OECD"].dataset_id or "",
                state="skipped" if self._skip_oecd else None,
                message="Disabled by skip_oecd." if self._skip_oecd else "",
                requested_concepts=_OECD_CONCEPTS,
                requested_countries=areas,
                freshness=freshness_by_source.get("OECD"),
            ),
        )
        return EconomicDataResult(
            frequency="Q",
            panel=self._panel,
            enriched=self._enriched,
            source_panels=panels,
            source_status=statuses,
            request=self._request,
            actuals=self._panel,
            freshness=self._freshness.copy(),
            provenance=pd.DataFrame([status.__dict__ for status in statuses]),
        )

    @property
    def freshness(self) -> pd.DataFrame:
        """Country-series coverage and staleness diagnostics."""
        self._ensure_run()
        return self._freshness.copy()

    def model_readiness(
        self,
        required_concepts: list[str],
        *,
        min_complete_quarters: int = 20,
    ) -> pd.DataFrame:
        """Report whether each country has enough complete rows for a model."""
        self._ensure_run()
        if not required_concepts:
            raise ValueError("required_concepts must not be empty.")
        contract = DataQualityContract(
            name="quarterly_model",
            frequency="Q",
            indicators=tuple(
                IndicatorQualityRequirement(concept, min_observations=1)
                for concept in required_concepts
            ),
            min_complete_periods=min_complete_quarters,
        )
        countries = evaluate_data_quality(self._enriched, contract).countries.rename(
            columns={
                "complete_periods": "complete_quarters",
                "minimum_complete_periods": "minimum_quarters",
            }
        )
        return countries.drop(columns=["contract", "failed_concepts"])

    def quality_report(
        self,
        contract: DataQualityContract = QUARTERLY_MONITOR_CONTRACT,
    ) -> DataQualityReport:
        """Evaluate completeness, coverage, and recency for a use case."""
        self._ensure_run()
        return evaluate_data_quality(self._enriched, contract)

    def require_concepts(
        self,
        required_concepts: list[str],
        *,
        min_complete_quarters: int = 20,
    ) -> pd.DataFrame:
        """Return readiness diagnostics or raise when any country is unready."""
        report = self.model_readiness(
            required_concepts, min_complete_quarters=min_complete_quarters
        )
        unready = report.loc[~report["is_ready"]]
        if not unready.empty:
            details = unready[
                ["REF_AREA", "missing_concepts", "complete_quarters"]
            ].to_dict(orient="records")
            raise ValueError(f"Quarterly model inputs are not ready: {details}")
        return report

    def profile_readiness(
        self,
        profile: str,
        *,
        min_complete_quarters: int = 20,
    ) -> pd.DataFrame:
        """Return model-readiness diagnostics for a named analytical profile.

        Profiles select columns from the unified panel only; they never alter
        which IMF, BIS, or OECD source panels were fetched.
        """
        return self.model_readiness(
            list(feature_profile(profile)),
            min_complete_quarters=min_complete_quarters,
        )

    @property
    def provenance(self) -> pd.DataFrame:
        """Successful IMF query metadata, including adjustment choices."""
        self._ensure_run()
        return pd.DataFrame(self._imf_fetcher.query_provenance)

    @property
    def release_lags(self) -> Dict[str, int]:
        """Default publication lags in quarters for known concepts."""
        return dict(_QUARTERLY_RELEASE_LAGS)

    def as_of(self, period: object, *, enriched: bool = True) -> pd.DataFrame:
        """Return a point-in-time panel with not-yet-released values masked."""
        self._ensure_run()
        panel = self._enriched if enriched else self._panel
        return apply_release_lags(panel, period, _QUARTERLY_RELEASE_LAGS, default_lag=1)

    def availability(self, period: object, *, enriched: bool = True) -> pd.DataFrame:
        """Summarize point-in-time masking for an historical cutoff."""
        self._ensure_run()
        panel = self._enriched if enriched else self._panel
        return availability_report(
            panel, period, _QUARTERLY_RELEASE_LAGS, default_lag=1
        )

    def _apply_stale_policy(self) -> None:
        policy = str(self._config.get("stale_policy", "warn")).lower()
        if policy not in {"ignore", "warn", "raise"}:
            raise ValueError("stale_policy must be 'ignore', 'warn', or 'raise'.")
        stale = self._freshness.loc[self._freshness["is_stale"]]
        if stale.empty or policy == "ignore":
            return
        sample = stale[["source", "REF_AREA", "CONCEPT", "latest_period"]].head(10)
        message = f"Stale quarterly series detected: {sample.to_dict(orient='records')}"
        if policy == "raise":
            raise ValueError(message)
        logger.warning(message)

    def _ensure_run(self) -> None:
        if not self._has_run:
            raise RuntimeError("QuarterlyFetcher has not run yet. Call run() first.")
