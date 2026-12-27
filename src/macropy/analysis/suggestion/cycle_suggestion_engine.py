"""Main entry-point for the macro-cycle suggestion system.

``CycleSuggestionEngine`` is the high-level dispatcher that:

1. Optionally computes the Synthetic FCI (adds ``fci`` column to panel).
2. Iterates over (country, year) pairs in the enriched panel.
3. Extracts ``CycleSignalSet`` for each observation.
4. Classifies ``CyclePosition`` via ``PhaseAdapter``.
5. Calls the four suggestion engines (asset class, sector, industry, geography).
6. Returns a list of ``SuggestionOutput`` dataclasses.

Quick usage
-----------
::

    from macropy.analysis.suggestion import CycleSuggestionEngine

    engine = CycleSuggestionEngine()
    results = engine.run(annual_fetcher.enriched)

    # Results is a list of SuggestionOutput — one per (country, year).
    # Filter to the most recent year for a country:
    us_2023 = next(
        r for r in results
        if r.ref_area == "US" and r.time_period == 2023
    )
    print(us_2023.summary())
    print(us_2023.sectors.ranked())

Batch DataFrame output
----------------------
::

    df = engine.to_dataframe(results)
    # Returns a flat DataFrame with columns for phase, confidence, sector tilts, etc.
"""

from __future__ import annotations

import logging
from dataclasses import replace as _dc_replace
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from macropy.analysis.suggestion.asset_class_suggestor import AssetClassSuggestor
from macropy.analysis.suggestion.cycle_phases import (
    BLEND_PHASES,
)
from macropy.analysis.suggestion.cycle_phases import (
    FORECAST_TO_ALLOCATION_PHASE as _FORECAST_TO_ALLOCATION_PHASE,
)
from macropy.analysis.suggestion.cycle_phases import (
    allocation_phase,
    blend,
)
from macropy.analysis.suggestion.cycle_signals import CycleSignalExtractor
from macropy.analysis.suggestion.forecast_support import (
    _build_notes,
    _country_sector_suggestions_from_forecast,
    _forecast_readiness,
    _quality_by_country,
    _region_sector_suggestions_from_forecast,
    _region_suggestions_from_forecast,
    _sector_suggestions_from_forecast,
    _with_historical_calibration,
)
from macropy.analysis.suggestion.geography_suggestor import GeographySuggestor
from macropy.analysis.suggestion.phase_adapter import PhaseAdapter
from macropy.analysis.suggestion.sector_suggestor import (
    IndustrySuggestor,
    SectorSuggestor,
)
from macropy.analysis.suggestion.suggestion_result import (
    AssetClassAllocation,
    ETFSuggestionReport,
    GeographicAllocation,
    IndustryRanking,
    MacroAllocationReport,
    SectorRanking,
    SuggestionOutput,
)
from macropy.analysis.suggestion.synthetic_fci import SyntheticFCI
from macropy.config.analysis.config_regions import (
    ETF_REGION_MEMBERS,
)

logger = logging.getLogger(__name__)

# Public re-export retained for the established suggestion API.
FORECAST_TO_ALLOCATION_PHASE = _FORECAST_TO_ALLOCATION_PHASE


class CycleSuggestionEngine:
    """Orchestrate the full macro-cycle suggestion pipeline.

    Parameters
    ----------
    compute_fci:
        Whether to compute the Synthetic FCI before processing.
        Set ``False`` if ``fci`` is already present in the panel.
    fci_method:
        ``"equal"`` or ``"pca"`` — passed to ``SyntheticFCI``.
    min_fci_components:
        Minimum non-NaN FCI components for a valid FCI value.
    commodity_threshold_pct:
        YoY % change threshold for commodity trend classification.
    us_reer_cycle:
        Optional scalar override for the US REER HP-cycle value, used as
        a global USD trend signal.  If ``None``, each country uses its own
        REER signal.
    areas:
        Optional list of ISO-2 country codes to restrict the run.
        If ``None``, all countries in the panel are processed.
    years:
        Optional list of years (int) to restrict the run.
        If ``None``, all years are processed.
    """

    def __init__(
        self,
        compute_fci: bool = True,
        fci_method: str = "equal",
        min_fci_components: int = 3,
        commodity_threshold_pct: float = 5.0,
        us_reer_cycle: Optional[float] = None,
        areas: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
    ) -> None:
        self._compute_fci = compute_fci
        self._fci_method = fci_method
        self._min_fci = min_fci_components
        self._comm_thresh = commodity_threshold_pct
        self._us_reer_cycle = us_reer_cycle
        self._areas = areas
        self._years = years

        # Sub-engines
        self._fci_engine = SyntheticFCI(
            method=fci_method, min_components=min_fci_components
        )
        self._extractor = CycleSignalExtractor(
            commodity_threshold_pct=commodity_threshold_pct
        )
        self._adapter = PhaseAdapter()
        self._ac_engine = AssetClassSuggestor()
        self._sec_engine = SectorSuggestor()
        self._ind_engine = IndustrySuggestor()
        self._geo_engine = GeographySuggestor(us_reer_cycle=us_reer_cycle)

    # ------------------------------------------------------------------
    # Main public API
    # ------------------------------------------------------------------

    def run(
        self,
        panel: pd.DataFrame,
        phase_probs_panel: Optional[pd.DataFrame] = None,
    ) -> List[SuggestionOutput]:
        """Run the full pipeline over an enriched macro panel.

        Parameters
        ----------
        panel:
            MultiIndex (REF_AREA, TIME_PERIOD) DataFrame — typically
            ``AnnualFetcher.enriched``.
        phase_probs_panel:
            Optional DataFrame of phase probabilities, indexed by
            ``(REF_AREA, TIME_PERIOD)``, with columns
            ``{phase}_prob`` for each phase (output of
            :meth:`~macropy.analysis.PhaseForecast.classify_probs`).
            When a row is found for a given (country, year), the engine
            uses probability-weighted allocation blending instead of a
            single-phase lookup.

        Returns
        -------
        list of SuggestionOutput
            One entry per (country, year) observation in *panel*.
        """
        # Step 1: Add FCI if requested
        if self._compute_fci and "fci" not in panel.columns:
            logger.info("CycleSuggestionEngine: computing Synthetic FCI …")
            panel = self._fci_engine.fit_transform(panel)

        # Step 2: Determine which (area, year) pairs to process
        idx = panel.index
        pairs: List[Tuple[str, int]] = list(
            {(a, t) for a, t in zip(idx.get_level_values(0), idx.get_level_values(1))}
        )

        if self._areas is not None:
            pairs = [(a, t) for a, t in pairs if a in self._areas]
        if self._years is not None:
            pairs = [(a, t) for a, t in pairs if t in self._years]

        pairs.sort(key=lambda x: (x[0], x[1]))
        logger.info(
            "CycleSuggestionEngine: processing %d (country, year) pairs.", len(pairs)
        )

        # Step 3: Iterate and generate outputs
        results: List[SuggestionOutput] = []
        for ref_area, time_period in pairs:
            try:
                pp_row: Optional[pd.Series] = None
                if phase_probs_panel is not None:
                    try:
                        pp_row = phase_probs_panel.loc[(ref_area, time_period)]
                    except KeyError:
                        pass
                if pp_row is not None:
                    out = self._process_one_weighted(
                        panel, ref_area, time_period, pp_row
                    )
                else:
                    out = self._process_one(panel, ref_area, time_period)
                results.append(out)
            except Exception as exc:
                logger.warning(
                    "CycleSuggestionEngine: skipped (%s, %d) — %s",
                    ref_area,
                    time_period,
                    exc,
                )

        logger.info(
            "CycleSuggestionEngine: generated %d SuggestionOutput objects.",
            len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Single-observation processing
    # ------------------------------------------------------------------

    def _process_one(
        self, panel: pd.DataFrame, ref_area: str, time_period: int
    ) -> SuggestionOutput:
        """Process a single (country, year) observation."""
        row = panel.loc[(ref_area, time_period)]

        # Extract signals
        signals = self._extractor.extract(
            row, ref_area=ref_area, time_period=time_period
        )

        # Classify cycle position
        position = self._adapter.adapt(signals)

        # Generate allocation recommendations
        asset_class = self._ac_engine.suggest(position, signals)
        sectors = self._sec_engine.suggest(position, signals)
        industries = self._ind_engine.suggest(position, sectors)
        geography = self._geo_engine.suggest(position, signals)

        # Build justification notes
        notes = _build_notes(position, signals)

        return SuggestionOutput(
            ref_area=ref_area,
            time_period=time_period,
            cycle_position=position,
            signals=signals,
            asset_class=asset_class,
            sectors=sectors,
            industries=industries,
            geography=geography,
            notes=notes,
        )

    def _process_one_weighted(
        self,
        panel: pd.DataFrame,
        ref_area: str,
        time_period: int,
        phase_probs_row: pd.Series,
    ) -> SuggestionOutput:
        """Process one (country, year) with phase-probability-weighted allocations.

        Parameters
        ----------
        phase_probs_row:
            A row from ``PhaseForecast.classify_probs()`` output.  Expected
            columns: ``{phase}_prob`` for each phase in ``BLEND_PHASES``.
        """
        row = panel.loc[(ref_area, time_period)]
        signals = self._extractor.extract(
            row, ref_area=ref_area, time_period=time_period
        )
        position = self._adapter.adapt(signals)

        # Extract and normalise phase probabilities (exclude "unknown").
        phase_probs: Dict[str, float] = {
            phase: float(phase_probs_row.get(f"{phase}_prob", 0.0))
            for phase in BLEND_PHASES
        }
        phase_probs = {p: w for p, w in phase_probs.items() if w > 1e-6}

        if not phase_probs:
            logger.debug(
                "_process_one_weighted: no non-zero phase probs for (%s, %d) — "
                "falling back to deterministic.",
                ref_area,
                time_period,
            )
            return self._process_one(panel, ref_area, time_period)

        # Compute per-phase allocations.
        phase_ac: Dict[str, Dict[str, float]] = {}
        phase_sec: Dict[str, Dict[str, float]] = {}
        phase_ind: Dict[str, Dict[str, float]] = {}
        phase_geo: Dict[str, Dict[str, float]] = {}

        for phase in phase_probs:
            pos_p = _dc_replace(position, economic_phase=allocation_phase(phase))
            ac = self._ac_engine.suggest(pos_p, signals)
            sec = self._sec_engine.suggest(pos_p, signals)
            ind = self._ind_engine.suggest(pos_p, sec)
            geo = self._geo_engine.suggest(pos_p, signals)
            phase_ac[phase] = ac.as_dict()
            phase_sec[phase] = sec.as_dict()
            phase_ind[phase] = ind.as_dict()
            phase_geo[phase] = geo.as_dict()

        blended_ac, unc_ac = blend(phase_ac, phase_probs)
        blended_sec, unc_sec = blend(phase_sec, phase_probs)
        blended_ind, _ = blend(phase_ind, phase_probs)
        blended_geo, unc_geo = blend(phase_geo, phase_probs)

        allocation_uncertainty = round((unc_ac + unc_sec + unc_geo) / 3.0, 4)
        notes = _build_notes(position, signals)

        return SuggestionOutput(
            ref_area=ref_area,
            time_period=time_period,
            cycle_position=position,
            signals=signals,
            asset_class=AssetClassAllocation(**blended_ac),
            sectors=SectorRanking(**blended_sec),
            industries=IndustryRanking(**blended_ind),
            geography=GeographicAllocation(**blended_geo),
            notes=notes,
            allocation_uncertainty=allocation_uncertainty,
            phase_prob_dist={p: round(w, 4) for p, w in phase_probs.items()},
        )

    # ------------------------------------------------------------------
    # Convenience: flat DataFrame output
    # ------------------------------------------------------------------

    def to_dataframe(self, results: List[SuggestionOutput]) -> pd.DataFrame:
        """Convert a list of ``SuggestionOutput`` to a flat DataFrame.

        Returns a wide DataFrame with one row per (country, year) and columns
        for all cycle, signal, and tilt fields.
        """
        rows = []
        for r in results:
            row: Dict = {
                "REF_AREA": r.ref_area,
                "TIME_PERIOD": r.time_period,
                # Cycle position
                "economic_phase": r.cycle_position.economic_phase,
                "financial_phase": r.cycle_position.financial_phase,
                "rate_environment": r.cycle_position.rate_environment,
                "confidence": r.cycle_position.confidence,
                "growth_zscore": r.cycle_position.growth_zscore,
                "inflation_zscore": r.cycle_position.inflation_zscore,
                # Key signals
                "yield_curve_slope": r.signals.yield_curve_slope,
                "real_yield_lt": r.signals.real_yield_lt,
                "real_short_rate": r.signals.real_short_rate,
                "credit_gap": r.signals.credit_gap,
                "fci": r.signals.fci,
                "fci_uncertainty": r.signals.fci_uncertainty,
                "energy_trend": r.signals.energy_trend,
                "metals_trend": r.signals.metals_trend,
                "food_trend": r.signals.food_trend,
                "coverage_tier": r.signals.coverage_tier,
                "allocation_uncertainty": r.allocation_uncertainty,
            }
            # Asset class tilts
            for k, v in r.asset_class.as_dict().items():
                row[f"ac__{k}"] = v
            # Sector tilts
            for k, v in r.sectors.as_dict().items():
                row[f"sec__{k}"] = v
            # Geography tilts
            for k, v in r.geography.as_dict().items():
                row[f"geo__{k}"] = v
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.set_index(["REF_AREA", "TIME_PERIOD"])
        return df

    # ------------------------------------------------------------------
    # Single-country / single-year convenience
    # ------------------------------------------------------------------

    def run_one(
        self,
        panel: pd.DataFrame,
        ref_area: str,
        time_period: int,
        phase_probs_row: Optional[pd.Series] = None,
    ) -> SuggestionOutput:
        """Run the pipeline for a single (country, year) observation.

        Parameters
        ----------
        panel:
            Enriched MultiIndex panel (FCI will be added if missing and
            ``compute_fci=True``).
        ref_area:
            ISO-2 country code.
        time_period:
            Year integer.
        phase_probs_row:
            Optional Series with ``{phase}_prob`` columns from
            :meth:`~macropy.analysis.PhaseForecast.classify_probs`.
            When provided, uses probability-weighted allocation blending.

        Returns
        -------
        SuggestionOutput
        """
        if self._compute_fci and "fci" not in panel.columns:
            panel = self._fci_engine.fit_transform(panel)
        if phase_probs_row is not None:
            return self._process_one_weighted(
                panel, ref_area, time_period, phase_probs_row
            )
        return self._process_one(panel, ref_area, time_period)

    def predict_cycle(
        self,
        panel: pd.DataFrame,
        countries: Optional[List[str]] = None,
        horizon: int = 5,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Forecast and classify business-cycle phases *horizon* years ahead.

        Chains ``VARForecast`` (or ``BVARForecast``) →
        :meth:`~macropy.analysis.PhaseForecast.classify_probs` →
        :meth:`run` with probability-weighted allocation blending and returns
        a single tidy DataFrame covering the forecast horizon.

        Parameters
        ----------
        panel:
            Enriched actuals panel — typically ``AnnualFetcher.enriched``.
            Must have a ``(REF_AREA, TIME_PERIOD)`` MultiIndex.
        countries:
            Optional ISO-2 country codes to restrict the forecast.
            Defaults to all countries in *panel*.
        horizon:
            Number of years ahead to forecast.  Default 5.
        method:
            ``"var"`` (default) or ``"bvar"``.
        n_mc_samples:
            Monte-Carlo draws for
            :meth:`~macropy.analysis.PhaseForecast.classify_probs`.
            Default 500.
        seed:
            Random seed.  Default 42.

        Returns
        -------
        pandas.DataFrame
            Index: ``(REF_AREA, TIME_PERIOD)`` — forecast horizon only.
            Columns: ``phase_label``, ``allocation_phase``, ``phase_prob``,
            ``expansion_prob``, ``overheating_prob``, ``stagflation_prob``,
            ``recession_prob``, ``recovery_prob``,
            ``confidence``, ``fci``, ``allocation_uncertainty``, plus
            ``sector_*`` and ``region_*`` tilt columns.
        """
        # Lazy imports avoid circular dependencies at module level.
        from macropy.analysis.economic.phase_forecast import PhaseForecast
        from macropy.analysis.economic.regime import RegimeDetector
        from macropy.analysis.modelling.forecasting.bvar import BVARForecast
        from macropy.analysis.modelling.forecasting.var import VARForecast

        if method not in ("var", "bvar"):
            raise ValueError(f"method must be 'var' or 'bvar', got {method!r}")

        # ---- Step 1: Filter actuals. ----
        all_areas: List[str] = list(panel.index.get_level_values(0).unique())
        ref_areas: List[str] = countries if countries is not None else all_areas
        actuals = panel[panel.index.get_level_values(0).isin(ref_areas)]

        # ---- Step 2: Fit forecaster. ----
        logger.info(
            "predict_cycle: fitting %s for %d countries, horizon=%d.",
            method.upper(),
            len(ref_areas),
            horizon,
        )
        Forecaster = VARForecast if method == "var" else BVARForecast
        forecast_panel = Forecaster(
            actuals, horizon=horizon, ref_areas=ref_areas
        ).fit_predict()

        # ---- Step 3: Phase probabilities via Monte-Carlo CI sampling. ----
        detector = RegimeDetector(actuals)
        pf = PhaseForecast(
            actuals_panel=actuals,
            forecast_panel=forecast_panel,
            detector=detector,
        )
        phase_probs = pf.classify_probs(n_samples=n_mc_samples, seed=seed)
        point_fc = pf.point_forecast  # populated after classify_probs()

        # ---- Step 4: Extend panel with point forecast rows. ----
        if point_fc is not None:
            combined = pd.concat([actuals, point_fc]).sort_index()
            combined = combined[~combined.index.duplicated(keep="first")]
        else:
            combined = actuals

        if self._compute_fci and "fci" not in combined.columns:
            combined = self._fci_engine.fit_transform(combined)

        # ---- Step 5: Per-(country, year) suggestion with weighted blending. ----
        forecast_years = list(forecast_panel.index.get_level_values(1).unique())
        pairs: List[Tuple[str, int]] = sorted(
            (a, t)
            for a in ref_areas
            for t in forecast_years
            if (a, t) in combined.index
        )

        rows_out: List[Dict] = []
        for ref_area, time_period in pairs:
            pp_row: Optional[pd.Series] = None
            try:
                pp_row = phase_probs.loc[(ref_area, time_period)]
            except KeyError:
                pass
            try:
                if pp_row is not None:
                    out = self._process_one_weighted(
                        combined, ref_area, time_period, pp_row
                    )
                else:
                    out = self._process_one(combined, ref_area, time_period)
            except Exception as exc:
                logger.warning(
                    "predict_cycle: skipped (%s, %d) — %s",
                    ref_area,
                    time_period,
                    exc,
                )
                continue

            row: Dict = {
                "REF_AREA": ref_area,
                "TIME_PERIOD": time_period,
                "phase_label": out.cycle_position.economic_phase,
                "allocation_phase": out.cycle_position.economic_phase,
                "phase_prob": float("nan"),
                "expansion_prob": float("nan"),
                "overheating_prob": float("nan"),
                "stagflation_prob": float("nan"),
                "recession_prob": float("nan"),
                "recovery_prob": float("nan"),
                "confidence": out.cycle_position.confidence,
                "fci": out.signals.fci,
                "allocation_uncertainty": out.allocation_uncertainty,
                "rate_environment": out.cycle_position.rate_environment,
                "notes": tuple(out.notes),
            }
            if pp_row is not None:
                for col in (
                    "phase_label",
                    "phase_prob",
                    "expansion_prob",
                    "overheating_prob",
                    "stagflation_prob",
                    "recession_prob",
                    "recovery_prob",
                ):
                    if col in pp_row.index:
                        row[col] = pp_row[col]
            row["allocation_phase"] = allocation_phase(str(row["phase_label"]))
            row.update(
                {f"sector_{name}": tilt for name, tilt in out.sectors.as_dict().items()}
            )
            row.update(
                {
                    f"region_{name}": tilt
                    for name, tilt in out.geography.as_dict().items()
                }
            )
            rows_out.append(row)

        result = pd.DataFrame(rows_out)
        if not result.empty:
            result = result.set_index(["REF_AREA", "TIME_PERIOD"])
        logger.info("predict_cycle: returned %d rows.", len(result))
        return result

    def predict_country_sector_suggestions(
        self,
        panel: pd.DataFrame,
        countries: Optional[List[str]] = None,
        horizon: int = 1,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Return next-phase sector suggestions for every requested country.

        A row is returned for every available country, forecast period, and
        GICS sector. Missing corroborating signals lower confidence and are
        reported in ``confidence_reasons``; they do not suppress a view.
        """
        forecast = self.predict_cycle(
            panel,
            countries=countries,
            horizon=horizon,
            method=method,
            n_mc_samples=n_mc_samples,
            seed=seed,
        )
        if forecast.empty:
            return pd.DataFrame()

        return _country_sector_suggestions_from_forecast(forecast)

    def predict_macro_allocation(
        self,
        panel: pd.DataFrame,
        countries: Optional[Sequence[str]] = None,
        regions: Optional[Sequence[str]] = None,
        horizon: int = 1,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
        gdp_column: str = "NGDPD",
        quality_report: object | None = None,
        backtest_result: object | None = None,
    ) -> MacroAllocationReport:
        """Build country, region, sector, and combined macro allocation views."""
        requested_regions = tuple(regions or ETF_REGION_MEMBERS)
        unknown = [
            region for region in requested_regions if region not in ETF_REGION_MEMBERS
        ]
        if unknown:
            raise ValueError(f"Unknown ETF regions: {unknown}")
        available = set(panel.index.get_level_values("REF_AREA"))
        requested_countries = set(countries or ())
        requested_countries.update(
            country
            for region in requested_regions
            for country in ETF_REGION_MEMBERS[region]
        )
        selected = sorted(requested_countries.intersection(available))
        forecast = self.predict_cycle(
            panel,
            countries=selected or None,
            horizon=horizon,
            method=method,
            n_mc_samples=n_mc_samples,
            seed=seed,
        )
        if forecast.empty:
            empty = pd.DataFrame()
            return MacroAllocationReport(empty, empty, empty, empty, empty, empty)
        forecast = _with_historical_calibration(forecast, backtest_result, horizon)
        readiness = _forecast_readiness(panel, selected, method, horizon, forecast)
        quality = _quality_by_country(quality_report)
        regional = _region_suggestions_from_forecast(
            panel, forecast, requested_regions, selected, gdp_column, quality
        )
        return MacroAllocationReport(
            forecast=forecast,
            readiness=readiness,
            country_sectors=_country_sector_suggestions_from_forecast(
                forecast, quality
            ),
            sectors=_sector_suggestions_from_forecast(
                panel, forecast, selected, gdp_column, quality
            ),
            regions=regional,
            region_sectors=_region_sector_suggestions_from_forecast(
                panel,
                forecast,
                regional,
                requested_regions,
                selected,
                gdp_column,
                quality,
            ),
        )

    def predict_etf_suggestions(
        self,
        panel: pd.DataFrame,
        countries: Optional[Sequence[str]] = None,
        regions: Optional[Sequence[str]] = None,
        horizon: int = 1,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
        gdp_column: str = "NGDPD",
        quality_report: object | None = None,
        backtest_result: object | None = None,
    ) -> ETFSuggestionReport:
        """Return the legacy ETF-oriented subset of :meth:`predict_macro_allocation`."""
        report = self.predict_macro_allocation(
            panel,
            countries=countries,
            regions=regions,
            horizon=horizon,
            method=method,
            n_mc_samples=n_mc_samples,
            seed=seed,
            gdp_column=gdp_column,
            quality_report=quality_report,
            backtest_result=backtest_result,
        )
        return ETFSuggestionReport(
            forecast=report.forecast,
            country_sectors=report.country_sectors,
            regions=report.regions,
            region_sectors=report.region_sectors,
        )

    def predict_sector_suggestions(
        self,
        panel: pd.DataFrame,
        countries: Optional[Sequence[str]] = None,
        horizon: int = 1,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
        gdp_column: str = "NGDPD",
    ) -> pd.DataFrame:
        """Return a sector-only view aggregated across selected countries.

        The view is independent of geographic allocation: it reports the
        macro-driven sector preference for the selected country universe and
        keeps country disagreement visible in confidence and explanations.
        """
        available = set(panel.index.get_level_values("REF_AREA"))
        selected = sorted(set(countries or available).intersection(available))
        if not selected:
            return pd.DataFrame()
        forecast = self.predict_cycle(
            panel,
            countries=selected,
            horizon=horizon,
            method=method,
            n_mc_samples=n_mc_samples,
            seed=seed,
        )
        if forecast.empty:
            return pd.DataFrame()
        return _sector_suggestions_from_forecast(panel, forecast, selected, gdp_column)

    def predict_region_suggestions(
        self,
        panel: pd.DataFrame,
        regions: Optional[Sequence[str]] = None,
        horizon: int = 1,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
        gdp_column: str = "NGDPD",
    ) -> pd.DataFrame:
        """Aggregate country forecasts into region-only ETF suggestions.

        Available constituent countries are weighted by their latest nominal
        GDP when *gdp_column* is present and usable; otherwise each country
        receives equal weight. The method always returns an available region
        and documents missing members through confidence and reasons.
        """
        requested = tuple(regions or ETF_REGION_MEMBERS)
        unknown = [region for region in requested if region not in ETF_REGION_MEMBERS]
        if unknown:
            raise ValueError(f"Unknown ETF regions: {unknown}")
        available = set(panel.index.get_level_values("REF_AREA"))
        countries = sorted(
            {
                country
                for region in requested
                for country in ETF_REGION_MEMBERS[region]
                if country in available
            }
        )
        if not countries:
            return pd.DataFrame()
        forecast = self.predict_cycle(
            panel,
            countries=countries,
            horizon=horizon,
            method=method,
            n_mc_samples=n_mc_samples,
            seed=seed,
        )
        if forecast.empty:
            return pd.DataFrame()
        return _region_suggestions_from_forecast(
            panel, forecast, requested, countries, gdp_column
        )

    def predict_region_sector_suggestions(
        self,
        panel: pd.DataFrame,
        regions: Optional[Sequence[str]] = None,
        horizon: int = 1,
        method: str = "var",
        n_mc_samples: int = 500,
        seed: int = 42,
        gdp_column: str = "NGDPD",
    ) -> pd.DataFrame:
        """Return ETF sector views inside each requested investment region.

        ``regional_tilt`` expresses the broad regional ETF view, while
        ``sector_tilt`` is the GDP-weighted sector preference within the
        region. ``combined_view`` explicitly identifies agreement, a
        single-axis preference, or conflicting signals.
        """
        requested = tuple(regions or ETF_REGION_MEMBERS)
        unknown = [region for region in requested if region not in ETF_REGION_MEMBERS]
        if unknown:
            raise ValueError(f"Unknown ETF regions: {unknown}")
        available = set(panel.index.get_level_values("REF_AREA"))
        countries = sorted(
            {
                country
                for region in requested
                for country in ETF_REGION_MEMBERS[region]
                if country in available
            }
        )
        if not countries:
            return pd.DataFrame()
        forecast = self.predict_cycle(
            panel,
            countries=countries,
            horizon=horizon,
            method=method,
            n_mc_samples=n_mc_samples,
            seed=seed,
        )
        if forecast.empty:
            return pd.DataFrame()
        regional = _region_suggestions_from_forecast(
            panel, forecast, requested, countries, gdp_column
        )
        if regional.empty:
            return pd.DataFrame()
        return _region_sector_suggestions_from_forecast(
            panel, forecast, regional, requested, countries, gdp_column
        )
