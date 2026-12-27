"""CycleDating — Harding-Pagan (2002) business-cycle turning-point detector.

Identifies peaks (local maxima) and troughs (local minima) in a macro series
using a simplified Bry-Boschan / Harding-Pagan algorithm:

1. Find candidate turning points as local extrema within a *window* of ±k years.
2. Enforce alternation (peak → trough → peak …).
3. Enforce minimum phase duration (e.g. at least 2 years in each phase).
4. Enforce minimum full-cycle duration (e.g. at least 5 years).

A **concordance index** (Harding-Pagan 2002) measures the fraction of time
two countries are simultaneously in the same phase; a value of 1 means perfect
synchronisation, 0.5 means random co-movement.

Public API
----------
CycleDating(panel, indicator, window, min_phase, min_cycle)
    .detect_peaks_troughs()   → DataFrame of dated turning points per country
    .concordance_index(a, b)  → float ∈ [0, 1]
    .synchronisation_matrix(countries) → square DataFrame of pairwise concordance
    .expansion_indicator()    → binary MultiIndex Series (1 = expansion)

Example
-------
>>> from macropy.analysis.economic.cycle_dating import CycleDating
>>>
>>> cd = CycleDating(panel, indicator="NGDP_R")
>>> turns = cd.detect_peaks_troughs()
>>> conc = cd.concordance_index("US", "DE")
>>> matrix = cd.synchronisation_matrix(["US", "DE", "FR", "JP"])
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from macropy.analysis.economic.frequency import infer_panel_frequency, period_distance
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["CycleDating", "CommonCycleModel"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


class CycleDating:
    """Harding-Pagan turning-point detector for a MultiIndex panel.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    indicator:
        Column to date cycles on.  For GDP-level-based dating use ``"NGDP_R"``;
        for growth-rate-based detection use ``"NGDP_RPCH"`` (less standard).
    window:
        Half-window (in years) for local extremum search.  Default 2 means
        a point must be the highest/lowest within ±2 years to qualify.
    min_phase:
        Minimum duration (years) for each expansion or recession phase.
        Default 2 years (Harding-Pagan recommendation).
    min_cycle:
        Minimum full-cycle duration (trough to trough or peak to peak).
        Default 5 years.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        indicator: str = "NGDP_R",
        window: int = 2,
        min_phase: int = 2,
        min_cycle: int = 5,
    ) -> None:
        self._validate(panel, indicator)
        self._frequency = infer_panel_frequency(panel)
        self._panel = panel
        self._indicator = indicator
        self._window = window
        self._min_phase = min_phase
        self._min_cycle = min_cycle
        self._turns_cache: Optional[pd.DataFrame] = None
        self._expansion_cache: Optional[pd.Series] = None

    @property
    def frequency(self) -> str:
        """Inferred panel frequency (``A`` or ``Q``)."""
        return self._frequency

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_peaks_troughs(self) -> pd.DataFrame:
        """Identify turning points for each country.

        Returns
        -------
        pandas.DataFrame
            Columns: ``REF_AREA``, ``TIME_PERIOD``, ``type`` (``"peak"`` or
            ``"trough"``), ``value`` (indicator value at the turning point).
            Sorted by ``(REF_AREA, TIME_PERIOD)``.
        """
        if self._turns_cache is not None:
            return self._turns_cache

        rows = []
        countries = self._panel.index.get_level_values(0).unique()
        for country in countries:
            try:
                ts = self._panel.loc[country][self._indicator].dropna().sort_index()
            except KeyError:
                continue
            if len(ts) < 2 * self._window + 1:
                logger.debug(
                    "CycleDating: skipping %s — too few observations (%d).",
                    country,
                    len(ts),
                )
                continue
            turns = self._date_series(ts)
            for year, tp_type in turns:
                rows.append(
                    {
                        _AREA: country,
                        _TIME: year,
                        "type": tp_type,
                        "value": round(float(ts.loc[year]), 4),
                    }
                )

        result = pd.DataFrame(rows, columns=[_AREA, _TIME, "type", "value"])
        result = result.sort_values([_AREA, _TIME]).reset_index(drop=True)
        self._turns_cache = result
        logger.info(
            "CycleDating: identified %d turning points across %d countries.",
            len(result),
            result[_AREA].nunique(),
        )
        return result

    def expansion_indicator(self) -> pd.Series:
        """Binary indicator: 1 = expansion, 0 = recession for each (country, year).

        A year is classified as *expansion* if it falls between a trough and
        the next peak; *recession* if it falls between a peak and the next
        trough.  The initial phase (before the first turning point) is labelled
        as expansion if the first turning point is a peak (i.e., we were
        expanding up to the first peak), or recession otherwise.

        Returns
        -------
        pandas.Series
            MultiIndex ``(REF_AREA, TIME_PERIOD)``, values 0 or 1 (``Int8``).
        """
        if self._expansion_cache is not None:
            return self._expansion_cache

        turns = self.detect_peaks_troughs()
        records: List[tuple] = []

        countries = self._panel.index.get_level_values(0).unique()
        for country in countries:
            try:
                ts = self._panel.loc[country][self._indicator].dropna().sort_index()
            except KeyError:
                continue
            if ts.empty:
                continue

            cturn = turns[turns[_AREA] == country].sort_values(_TIME)
            years = sorted(ts.index.tolist())

            if cturn.empty:
                # No turning points: classify entire series as expansion
                for yr in years:
                    records.append((country, yr, 1))
                continue

            # Build a step function: expansion = 1 between trough→peak phases
            turn_list: List[Tuple[int, str]] = list(
                zip(cturn[_TIME].tolist(), cturn["type"].tolist())
            )
            # Initial phase: if first turning point is a peak, initial = expansion;
            # if first turning point is a trough, initial = recession.
            first_type = turn_list[0][1]
            current_state = 1 if first_type == "peak" else 0

            turn_iter = iter(turn_list)
            next_turn = next(turn_iter, None)

            for yr in years:
                if next_turn is not None and yr >= next_turn[0]:
                    # At the turning point itself, flip the state
                    current_state = 0 if next_turn[1] == "peak" else 1
                    next_turn = next(turn_iter, None)
                records.append((country, yr, current_state))

        if not records:
            idx = pd.MultiIndex.from_tuples([], names=[_AREA, _TIME])
            result = pd.Series(pd.array([], dtype="Int8"), index=idx, name="expansion")
            self._expansion_cache = result
            return result

        idx = pd.MultiIndex.from_tuples(
            [(r[0], r[1]) for r in records], names=[_AREA, _TIME]
        )
        result = pd.Series(
            pd.array([r[2] for r in records], dtype="Int8"),
            index=idx,
            name="expansion",
        )
        self._expansion_cache = result
        return result

    def concordance_index(self, country_a: str, country_b: str) -> float:
        """Harding-Pagan concordance index between two countries.

        Concordance = fraction of years both countries are in the same phase
        (both expanding or both contracting).

        Formula (Harding & Pagan 2002):
            I_{AB} = (1/T) Σ_t [ S_At S_Bt + (1-S_At)(1-S_Bt) ]

        where S_t = 1 in expansion, 0 in recession.

        Parameters
        ----------
        country_a, country_b:
            REF_AREA codes.

        Returns
        -------
        float
            Concordance index ∈ [0, 1].  0.5 = no synchronisation.

        Raises
        ------
        KeyError
            If either country is not in the panel.
        """
        exp = self.expansion_indicator()

        countries = set(exp.index.get_level_values(0))
        if country_a not in countries:
            raise KeyError(f"Country '{country_a}' not in panel.")
        if country_b not in countries:
            raise KeyError(f"Country '{country_b}' not in panel.")

        sa = exp.xs(country_a, level=0).sort_index().astype(float)
        sb = exp.xs(country_b, level=0).sort_index().astype(float)

        # Align on common years
        common = sa.index.intersection(sb.index)
        if len(common) == 0:
            return np.nan
        sa = sa.loc[common]
        sb = sb.loc[common]

        concordant = (sa * sb) + ((1 - sa) * (1 - sb))
        return float(concordant.mean())

    def synchronisation_matrix(
        self,
        countries: Optional[Union[List[str], str]] = None,
    ) -> pd.DataFrame:
        """Pairwise concordance index matrix.

        Parameters
        ----------
        countries:
            List of REF_AREA codes.  When ``None`` uses all countries in the
            panel.

        Returns
        -------
        pandas.DataFrame
            Square symmetric DataFrame of pairwise concordance indices.
            Diagonal = 1.0.
        """
        if countries is None:
            countries = sorted(self._panel.index.get_level_values(0).unique().tolist())
        elif isinstance(countries, str):
            from macropy.config.data.config_group_helpers import resolve_areas

            countries = resolve_areas(countries)

        n = len(countries)
        mat = np.ones((n, n))
        for i, ca in enumerate(countries):
            for j, cb in enumerate(countries):
                if i == j:
                    mat[i, j] = 1.0
                elif j > i:
                    val = self.concordance_index(ca, cb)
                    mat[i, j] = val
                    mat[j, i] = val

        return pd.DataFrame(mat, index=countries, columns=countries).round(4)

    # ------------------------------------------------------------------
    # Common-cycle forward model
    # ------------------------------------------------------------------

    def common_cycle_model(
        self,
        method: str = "pca",
        horizon: int = 1,
    ) -> "CommonCycleModel":
        """Fit and return a :class:`CommonCycleModel` on this detector's
        expansion indicator series.

        Parameters
        ----------
        method:
            ``"pca"`` (default) or ``"equal"``.
        horizon:
            Forecast horizon in years.  Default 1.

        Returns
        -------
        CommonCycleModel
            Fitted model ready for :meth:`~CommonCycleModel.forecast_expansion_probs`
            and :meth:`~CommonCycleModel.region_expansion_probs`.
        """
        expansion = self.expansion_indicator()
        return CommonCycleModel(method=method, horizon=horizon).fit(expansion)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _date_series(self, ts: pd.Series) -> List[Tuple[int, str]]:
        """Apply simplified Bry-Boschan to a single country's time series."""
        years = ts.index.tolist()
        values = ts.values.astype(float)
        n = len(values)
        w = self._window

        # Step 1: find candidate peaks and troughs
        candidates: List[Tuple[int, str]] = []
        for i in range(w, n - w):
            window_vals = values[max(0, i - w) : i + w + 1]
            v = values[i]
            if v == max(window_vals) and np.sum(window_vals == v) == 1:
                candidates.append((years[i], "peak"))
            elif v == min(window_vals) and np.sum(window_vals == v) == 1:
                candidates.append((years[i], "trough"))

        # Step 2: enforce alternation (remove consecutive same-type turning points,
        # keeping the most extreme one within each run)
        alternated = self._enforce_alternation(candidates, ts)

        # Step 3: enforce minimum phase duration
        filtered = self._enforce_min_phase(alternated, ts)

        # Step 4: enforce minimum cycle duration
        final = self._enforce_min_cycle(filtered, ts)

        return final

    def _enforce_alternation(
        self,
        candidates: List[Tuple[int, str]],
        ts: pd.Series,
    ) -> List[Tuple[int, str]]:
        """Ensure peaks and troughs strictly alternate; keep the most extreme."""
        if not candidates:
            return []

        result: List[Tuple[int, str]] = [candidates[0]]
        for yr, tp_type in candidates[1:]:
            last_yr, last_type = result[-1]
            if tp_type == last_type:
                # Same type — keep the more extreme one
                if tp_type == "peak":
                    if ts[yr] >= ts[last_yr]:
                        result[-1] = (yr, tp_type)
                else:
                    if ts[yr] <= ts[last_yr]:
                        result[-1] = (yr, tp_type)
            else:
                result.append((yr, tp_type))
        return result

    def _enforce_min_phase(
        self,
        turns: List[Tuple[int, str]],
        ts: pd.Series,
    ) -> List[Tuple[int, str]]:
        """Remove turning points that produce phases shorter than min_phase."""
        if len(turns) < 2:
            return turns
        changed = True
        while changed:
            changed = False
            to_remove: set = set()
            for i in range(len(turns) - 1):
                yr_a, _ = turns[i]
                yr_b, _ = turns[i + 1]
                if period_distance(yr_a, yr_b) < self._min_phase:
                    # Remove both turning points involved (merge phases)
                    to_remove.add(i)
                    to_remove.add(i + 1)
                    changed = True
                    break
            turns = [t for i, t in enumerate(turns) if i not in to_remove]
        return turns

    def _enforce_min_cycle(
        self,
        turns: List[Tuple[int, str]],
        ts: pd.Series,
    ) -> List[Tuple[int, str]]:
        """Remove turning points that produce cycles shorter than min_cycle."""
        if len(turns) < 2:
            return turns
        # Find peak-to-peak and trough-to-trough durations
        changed = True
        while changed:
            changed = False
            peaks = [(i, yr) for i, (yr, tp) in enumerate(turns) if tp == "peak"]
            troughs = [(i, yr) for i, (yr, tp) in enumerate(turns) if tp == "trough"]
            for lst in [peaks, troughs]:
                for k in range(len(lst) - 1):
                    idx_a, yr_a = lst[k]
                    idx_b, yr_b = lst[k + 1]
                    if period_distance(yr_a, yr_b) < self._min_cycle:
                        # Remove the less extreme of the two turning points
                        tp_type = turns[idx_a][1]
                        val_a = float(ts.loc[yr_a])
                        val_b = float(ts.loc[yr_b])
                        if tp_type == "peak":
                            remove_idx = idx_a if val_a <= val_b else idx_b
                        else:
                            remove_idx = idx_a if val_a >= val_b else idx_b
                        turns = [t for i, t in enumerate(turns) if i != remove_idx]
                        changed = True
                        break
                if changed:
                    break
        return turns

    def _validate(self, panel: pd.DataFrame, indicator: str) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "CycleDating expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if indicator not in panel.columns:
            raise ValueError(
                f"Indicator '{indicator}' not in panel columns: {list(panel.columns)}"
            )


# ---------------------------------------------------------------------------
# CommonCycleModel
# ---------------------------------------------------------------------------


class CommonCycleModel:
    """Forward-looking common business-cycle model.

    Extracts a latent common factor from cross-country binary expansion
    indicator series (from :meth:`CycleDating.expansion_indicator`), fits an
    AR(1) on the common factor to project it forward, and converts the
    projected factor into per-country expansion probabilities.  Results are
    used for:

    - Forward-looking pairwise convergence via :meth:`synchronisation_forecast`.
    - Regional phase-alignment scores via :meth:`region_expansion_probs`,
      suitable for passing to
      :class:`~macropy.analysis.suggestion.GeographySuggestor` as
      ``sync_scores``.

    Parameters
    ----------
    method:
        ``"pca"`` (default) — first principal component of the expansion panel.
        ``"equal"`` — equal-weight world expansion rate.
    horizon:
        Forecast horizon in years.  Default 1.
    min_country_obs:
        Minimum non-NaN time-periods required for a country to be included.
        Default 5.

    Example
    -------
    ::

        cd  = CycleDating(panel, indicator="NGDP_R")
        ccm = cd.common_cycle_model(method="pca", horizon=1)
        geo = GeographySuggestor(sync_scores=ccm.region_expansion_probs())
    """

    # ISO-2 country code → GeographicAllocation region field name
    _REGION_MAP: Dict[str, str] = {
        "US": "north_america",
        "CA": "north_america",
        "DE": "europe_devel",
        "FR": "europe_devel",
        "GB": "europe_devel",
        "IT": "europe_devel",
        "ES": "europe_devel",
        "NL": "europe_devel",
        "BE": "europe_devel",
        "AT": "europe_devel",
        "CH": "europe_devel",
        "SE": "europe_devel",
        "NO": "europe_devel",
        "DK": "europe_devel",
        "FI": "europe_devel",
        "PT": "europe_devel",
        "IE": "europe_devel",
        "JP": "japan",
        "AU": "asia_pacific_devel",
        "NZ": "asia_pacific_devel",
        "HK": "asia_pacific_devel",
        "SG": "asia_pacific_devel",
        "CN": "em_asia",
        "KR": "em_asia",
        "TW": "em_asia",
        "IN": "em_asia",
        "ID": "em_asia",
        "MY": "em_asia",
        "TH": "em_asia",
        "PH": "em_asia",
        "VN": "em_asia",
        "BD": "em_asia",
        "BR": "em_latam",
        "MX": "em_latam",
        "AR": "em_latam",
        "CL": "em_latam",
        "CO": "em_latam",
        "PE": "em_latam",
        "ZA": "em_emea",
        "TR": "em_emea",
        "PL": "em_emea",
        "CZ": "em_emea",
        "HU": "em_emea",
        "RO": "em_emea",
        "EG": "em_emea",
        "NG": "em_emea",
        "MA": "em_emea",
    }

    def __init__(
        self,
        method: str = "pca",
        horizon: int = 1,
        min_country_obs: int = 5,
    ) -> None:
        if method not in ("pca", "equal"):
            raise ValueError(f"method must be 'pca' or 'equal', got {method!r}")
        self._method = method
        self._horizon = horizon
        self._min_obs = min_country_obs
        self._factor: Optional[pd.Series] = None
        self._loadings: Optional[pd.Series] = None
        self._base_rates: Optional[pd.Series] = None
        self._ar_phi: float = 0.0
        self._ar_mu: float = 0.5
        self._countries: List[str] = []

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, expansion: pd.Series) -> "CommonCycleModel":
        """Fit the common-cycle model on the binary expansion indicator.

        Parameters
        ----------
        expansion:
            Binary MultiIndex ``(REF_AREA, TIME_PERIOD)`` Series — 1 = expansion,
            0 = recession — as returned by
            :meth:`CycleDating.expansion_indicator`.

        Returns
        -------
        CommonCycleModel
            Self, for chaining.
        """
        exp_df = expansion.reset_index()
        exp_df.columns = pd.Index(["REF_AREA", "TIME_PERIOD", "expansion"])
        panel = (
            exp_df.pivot(index="TIME_PERIOD", columns="REF_AREA", values="expansion")
            .sort_index()
            .astype(float)
        )
        # Drop countries without sufficient coverage.
        panel = panel.loc[:, panel.notna().sum() >= self._min_obs]
        if panel.empty or panel.shape[1] == 0:
            raise ValueError(
                "CommonCycleModel.fit: no countries survived the coverage filter. "
                "Reduce min_country_obs or provide more data."
            )

        self._countries = list(panel.columns)
        self._base_rates = panel.mean(skipna=True)

        if self._method == "pca":
            factor, loadings = self._fit_pca(panel)
        else:
            factor, loadings = self._fit_equal(panel)

        self._factor = factor
        self._loadings = loadings
        self._ar_phi, self._ar_mu = self._fit_ar1(factor)

        logger.info(
            "CommonCycleModel fitted: %d countries, method=%s, AR(1) φ=%.3f, μ=%.3f.",
            len(self._countries),
            self._method,
            self._ar_phi,
            self._ar_mu,
        )
        return self

    # ------------------------------------------------------------------
    # Forecasting & synchronisation
    # ------------------------------------------------------------------

    def forecast_expansion_probs(self, horizon: Optional[int] = None) -> pd.Series:
        """Per-country probability of being in expansion at t + *horizon*.

        The common factor is projected forward h steps via the fitted AR(1),
        then each country's probability is adjusted from its historical base
        rate by the factor contribution.

        Returns
        -------
        pandas.Series
            Country code → ``P(expansion)`` ∈ [0.05, 0.95].
            Name: ``"p_expansion"``.
        """
        self._require_fit("forecast_expansion_probs")
        h = horizon if horizon is not None else self._horizon
        z_T = float(self._factor.iloc[-1])  # type: ignore[union-attr]
        phi_h = self._ar_phi**h
        z_fwd = phi_h * z_T + self._ar_mu * (1.0 - phi_h)

        probs: Dict[str, float] = {}
        for country in self._countries:
            baseline = float(self._base_rates.get(country, 0.5))  # type: ignore[union-attr]
            loading = float(self._loadings.get(country, 0.0))  # type: ignore[union-attr]
            if self._method == "pca":
                factor_std = float(self._factor.std()) or 1.0  # type: ignore[union-attr]
                adj = loading * (z_fwd / factor_std) * 0.3
            else:
                adj = loading * (z_fwd - 0.5) * 0.5
            probs[country] = float(np.clip(baseline + adj, 0.05, 0.95))

        return pd.Series(probs, name="p_expansion")

    def convergence_score(
        self,
        country_a: str,
        country_b: str,
        horizon: Optional[int] = None,
    ) -> float:
        """Predicted phase convergence between two countries: 1 − |P_a − P_b|.

        Returns
        -------
        float
            Score ∈ [0, 1].  1 = perfectly aligned, 0 = maximally divergent.
            ``NaN`` if either country is not in the model.
        """
        probs = self.forecast_expansion_probs(horizon)
        pa = probs.get(country_a, np.nan)
        pb = probs.get(country_b, np.nan)
        if np.isnan(pa) or np.isnan(pb):
            return float(np.nan)
        return float(1.0 - abs(pa - pb))

    def synchronisation_forecast(
        self,
        countries: Optional[List[str]] = None,
        horizon: Optional[int] = None,
    ) -> pd.DataFrame:
        """Forward-looking synchronisation matrix.

        Analogous to :meth:`CycleDating.synchronisation_matrix` but
        forward-looking rather than historical.

        Returns
        -------
        pandas.DataFrame
            Square symmetric DataFrame of predicted convergence scores [0, 1].
            Diagonal = 1.0.
        """
        self._require_fit("synchronisation_forecast")
        if countries is None:
            countries = self._countries
        probs = self.forecast_expansion_probs(horizon)
        n = len(countries)
        mat: np.ndarray = np.full((n, n), np.nan)
        for i, ca in enumerate(countries):
            mat[i, i] = 1.0
            for j in range(i + 1, n):
                cb = countries[j]
                pa = probs.get(ca, np.nan)
                pb = probs.get(cb, np.nan)
                val = (
                    float(1.0 - abs(pa - pb))
                    if (not np.isnan(pa) and not np.isnan(pb))
                    else np.nan
                )
                mat[i, j] = val
                mat[j, i] = val
        return pd.DataFrame(mat, index=countries, columns=countries).round(4)

    def region_expansion_probs(self, horizon: Optional[int] = None) -> Dict[str, float]:
        """Aggregate per-country expansion probabilities to MSCI-style regions.

        The result maps region names (matching
        :class:`~macropy.analysis.suggestion.GeographicAllocation` fields)
        to mean ``P(expansion)`` and can be passed directly to
        :class:`~macropy.analysis.suggestion.GeographySuggestor` as
        ``sync_scores``.

        Returns
        -------
        dict
            ``{region_name: mean_P_expansion}`` for regions with at least one
            mapped country in the model.
        """
        probs = self.forecast_expansion_probs(horizon)
        region_probs: Dict[str, List[float]] = {}
        for country, prob in probs.items():
            region = self._REGION_MAP.get(str(country))
            if region:
                region_probs.setdefault(region, []).append(prob)
        return {region: float(np.mean(vals)) for region, vals in region_probs.items()}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit_pca(self, panel: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """First PC of the expansion panel."""
        from sklearn.decomposition import PCA  # sklearn is a hard dependency

        filled = panel.fillna(panel.mean())
        pca = PCA(n_components=1, random_state=42)
        scores = pca.fit_transform(filled.values)[:, 0]
        loadings = pd.Series(pca.components_[0], index=panel.columns)
        # Sign convention: positive factor = global expansion tendency.
        if loadings.mean() < 0:
            scores = -scores
            loadings = -loadings
        return pd.Series(scores, index=panel.index, name="common_factor"), loadings

    def _fit_equal(self, panel: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """Equal-weight world expansion rate as the common factor."""
        factor = panel.mean(axis=1, skipna=True)
        factor.name = "common_factor"
        loadings = pd.Series(1.0, index=panel.columns)
        return factor, loadings

    @staticmethod
    def _fit_ar1(factor: pd.Series) -> Tuple[float, float]:
        """Fit AR(1) via OLS; return (φ, μ)."""
        f = factor.dropna().values.astype(float)
        if len(f) < 3:
            mu = float(np.nanmean(f)) if len(f) else 0.5
            return 0.0, mu
        y, x = f[1:], f[:-1]
        xc = np.column_stack([x, np.ones(len(x))])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(xc, y, rcond=None)
            phi = float(np.clip(coeffs[0], -0.99, 0.99))
            mu = float(coeffs[1])
        except Exception:
            phi, mu = 0.5, float(np.mean(y))
        return phi, mu

    def _require_fit(self, name: str) -> None:
        if self._factor is None:
            raise RuntimeError(f"Call fit() before accessing {name}.")
