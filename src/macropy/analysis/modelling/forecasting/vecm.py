"""VECMForecast — per-country VECM with Johansen cointegration test.

Fits a Vector Error Correction Model (VECM) for each country that has at least
*min_obs* observations.  Uses ``statsmodels.tsa.vector_ar.vecm``.

VECM is the appropriate forecasting model when a set of macro variables shares
one or more common stochastic trends (i.e., they are cointegrated).  Unlike
VAR in levels (which ignores the long-run equilibrium) or VAR in differences
(which discards level information), VECM correctly handles both short-run
dynamics and long-run equilibrium error correction.

Typical cointegrated macro systems:
    - Real GDP and consumption (balanced growth)
    - Prices and money supply (quantity theory)
    - Nominal GDP and government debt (fiscal sustainability)

Example
-------
>>> from macropy.analysis.modelling.forecasting.vecm import VECMForecast
>>>
>>> vf = VECMForecast(
...     panel,
...     indicators=["NGDP_R", "PCPI"],
...     horizon=5,
... )
>>> fc = vf.fit_predict()
>>> jtest = vf.johansen_test("US")
>>> cv = vf.cointegrating_vectors("US")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from macropy.analysis.modelling.forecasting.periods import future_periods
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["VECMForecast"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

# Maps I(1) level series → growth-rate column that can stand in for it when the
# level is not directly available from the data source (DataMapper does not
# publish `NGDP_R` or `PCPI`; only their year-on-year percentage changes).
_LEVEL_FROM_GROWTH: Dict[str, str] = {
    "NGDP_R": "NGDP_RPCH",
    "PCPI": "PCPIPCH",
}


class VECMForecast:
    """Per-country VECM forecasting with Johansen cointegration test.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    indicators:
        List of column names to include in the VECM system.  All must be
        I(1) for the VECM to be valid.  When ``None`` defaults to
        ``["NGDP_R", "PCPI"]``.
    k_ar_diff:
        Number of lags in first differences (VAR order − 1).  Default 1.
    rank:
        Cointegration rank.  When ``None`` it is selected automatically by
        the Johansen trace test (5 % significance level) for each country.
    horizon:
        Forecast horizon in periods (years).  Default 5.
    ref_areas:
        Countries to include.  ``None`` uses all in the panel.
    min_obs:
        Minimum number of time-series observations per country.  Default 20.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        indicators: Optional[Sequence[str]] = None,
        k_ar_diff: int = 1,
        rank: Optional[int] = None,
        horizon: int = 5,
        ref_areas: Optional[Sequence[str]] = None,
        min_obs: int = 20,
    ) -> None:
        self._default_indicators = ["NGDP_R", "PCPI"]
        panel = self._augment_with_levels(panel)
        self._validate(panel, indicators)
        self._panel = panel
        self._indicators = (
            list(indicators)
            if indicators
            else [c for c in self._default_indicators if c in panel.columns]
        )
        self._k_ar_diff = k_ar_diff
        self._rank = rank
        self._horizon = horizon
        self._ref_areas = list(ref_areas) if ref_areas else None
        self._min_obs = min_obs
        self._fitted_models: Dict[str, Any] = {}
        self._fitted_ranks: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def indicators(self) -> List[str]:
        """List of CONCEPT codes used in the VECM system."""
        return list(self._indicators)

    @property
    def fitted_countries(self) -> List[str]:
        """Countries for which a VECM was successfully estimated."""
        return sorted(self._fitted_models.keys())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_predict(self) -> pd.DataFrame:
        """Fit a VECM per country and produce forecasts.

        Returns
        -------
        pandas.DataFrame
            MultiIndex ``(REF_AREA, TIME_PERIOD)`` with one column per
            indicator containing the point forecast.  Additional
            ``{indicator}_lower`` and ``{indicator}_upper`` columns hold
            the 95 % confidence interval (where available).

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        RuntimeError
            If no country could be successfully estimated.
        """
        try:
            from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen
        except ImportError:
            raise ImportError(
                "VECMForecast requires statsmodels. "
                "Install with: pip install statsmodels"
            )

        countries = self._get_countries()
        rows = []
        for country in countries:
            try:
                last_period = self._panel.loc[country].index.max()
                data = self._get_data(country)
                if data is None:
                    continue
                forecast_index = future_periods(last_period, self._horizon)
                rank = (
                    self._rank
                    if self._rank is not None
                    else self._select_rank(data, coint_johansen)
                )
                rank = max(1, min(rank, len(self._indicators) - 1))
                self._fitted_ranks[country] = rank
                mod = VECM(
                    data, k_ar_diff=self._k_ar_diff, coint_rank=rank, deterministic="ci"
                )
                fitted = mod.fit()
                self._fitted_models[country] = fitted
                # Produce forecasts
                fc = fitted.predict(steps=self._horizon)
                # fc shape: (horizon, n_vars)
                for t in range(self._horizon):
                    row = {_AREA: country, _TIME: forecast_index[t]}
                    for j, ind in enumerate(self._indicators):
                        row[ind] = round(float(fc[t, j]), 4)
                    rows.append(row)
            except Exception as exc:
                logger.debug("VECMForecast: failed for %s: %s", country, exc)
                continue

        if not rows:
            raise RuntimeError(
                "VECMForecast: no country could be estimated. "
                "Check that the indicators are available and the series are long enough."
            )

        logger.info(
            "VECMForecast: produced forecasts for %d/%d countries.",
            len(self._fitted_models),
            len(countries),
        )
        return pd.DataFrame(rows).set_index([_AREA, _TIME]).sort_index()

    def johansen_test(self, country: str) -> pd.DataFrame:
        """Johansen cointegration test results for a specific country.

        Parameters
        ----------
        country:
            REF_AREA code.

        Returns
        -------
        pandas.DataFrame
            Columns: ``trace_stat``, ``crit_5pct``, ``p_value``
            (where available), ``rank_selected``.  One row per potential rank.

        Raises
        ------
        KeyError
            If *country* has not been estimated (call ``fit_predict()`` first).
        ValueError
            If ``statsmodels`` is not installed.
        """
        try:
            from statsmodels.tsa.vector_ar.vecm import coint_johansen
        except ImportError:
            raise ValueError(
                "johansen_test requires statsmodels. Install with: pip install statsmodels"
            )
        data = self._get_data(country)
        if data is None:
            raise KeyError(f"Country '{country}' not found or has insufficient data.")
        result = coint_johansen(data.values, det_order=0, k_ar_diff=self._k_ar_diff)
        n_vars = len(self._indicators)
        rank_selected = self._fitted_ranks.get(country, None)
        rows = []
        for r in range(n_vars):
            rows.append(
                {
                    "rank_hypothesis": r,
                    "trace_stat": round(float(result.lr1[r]), 4),
                    "crit_5pct": round(float(result.cvt[r, 1]), 4),
                    "reject_H0": bool(result.lr1[r] > result.cvt[r, 1]),
                    "rank_selected": rank_selected,
                }
            )
        return pd.DataFrame(rows).set_index("rank_hypothesis")

    def cointegrating_vectors(self, country: str) -> pd.DataFrame:
        """Estimated cointegrating vectors for a fitted country.

        Parameters
        ----------
        country:
            REF_AREA code (must appear in ``fitted_countries``).

        Returns
        -------
        pandas.DataFrame
            Shape: ``(n_indicators, rank)``.  Each column is one cointegrating
            vector normalised so that the first element = 1.

        Raises
        ------
        KeyError
            If *country* is not in ``fitted_countries``.
        """
        if country not in self._fitted_models:
            raise KeyError(
                f"Country '{country}' not in fitted models. "
                f"Call fit_predict() first. Fitted: {self.fitted_countries}"
            )
        fitted = self._fitted_models[country]
        beta = fitted.beta  # shape: (n_vars, rank)
        df = pd.DataFrame(
            beta,
            index=self._indicators,
            columns=[f"cv{k+1}" for k in range(beta.shape[1])],
        )
        return df.round(6)

    def summary(self) -> pd.DataFrame:
        """Cointegration rank and log-likelihood for each fitted country.

        Returns
        -------
        pandas.DataFrame
            Index: REF_AREA.  Columns: ``rank``, ``log_likelihood``, ``n_obs``.

        Raises
        ------
        RuntimeError
            If ``fit_predict()`` has not been called yet.
        """
        if not self._fitted_models:
            raise RuntimeError("Call fit_predict() before summary().")
        rows = []
        for country, fitted in self._fitted_models.items():
            rows.append(
                {
                    _AREA: country,
                    "rank": self._fitted_ranks.get(country, np.nan),
                    "log_likelihood": round(float(fitted.llf), 4),
                    "n_obs": int(fitted.nobs),
                }
            )
        return pd.DataFrame(rows).set_index(_AREA).sort_index()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _augment_with_levels(panel: pd.DataFrame) -> pd.DataFrame:
        """Construct I(1) level index columns from growth-rate columns.

        For each mapping in ``_LEVEL_FROM_GROWTH``, if the level column is
        absent but the growth-rate column is present, a cumulative-product
        index (base = 100 at the first non-NaN observation) is computed
        per country and appended as a new column.  This makes the level
        series available for VECM even when the data source only provides
        growth rates.
        """
        missing_levels = [
            lv
            for lv, gr in _LEVEL_FROM_GROWTH.items()
            if lv not in panel.columns and gr in panel.columns
        ]
        if not missing_levels:
            return panel

        panel = panel.copy()
        area_level = panel.index.names[0]
        time_level = panel.index.names[1]

        for level_col in missing_levels:
            growth_col = _LEVEL_FROM_GROWTH[level_col]
            parts: List[pd.Series] = []
            for country in panel.index.get_level_values(0).unique():
                gr_ts = panel.loc[country][growth_col].dropna().sort_index()
                if gr_ts.empty:
                    continue
                idx_vals = 100.0 * (1.0 + gr_ts / 100.0).cumprod()
                idx_vals.name = level_col
                idx_vals.index = pd.MultiIndex.from_arrays(
                    [[country] * len(idx_vals), idx_vals.index],
                    names=[area_level, time_level],
                )
                parts.append(idx_vals)
            if parts:
                level_series = pd.concat(parts)
                panel[level_col] = level_series
        return panel

    def _get_countries(self) -> List[str]:
        all_countries = sorted(self._panel.index.get_level_values(0).unique().tolist())
        if self._ref_areas is not None:
            return [c for c in self._ref_areas if c in all_countries]
        return all_countries

    def _get_data(self, country: str) -> Optional[pd.DataFrame]:
        try:
            ts = self._panel.loc[country][self._indicators].sort_index().dropna()
        except KeyError:
            return None
        if len(ts) < self._min_obs:
            logger.debug(
                "VECMForecast: skipping %s — %d obs < min_obs=%d.",
                country,
                len(ts),
                self._min_obs,
            )
            return None
        # Preserve quarterly PeriodIndex values. Convert annual integer years
        # only for statsmodels' internal date handling.
        period_idx = (
            ts.index
            if isinstance(ts.index, pd.PeriodIndex)
            else pd.PeriodIndex(ts.index.astype(int), freq="A")
        )
        return ts.set_axis(period_idx)

    def _select_rank(self, data: pd.DataFrame, coint_johansen) -> int:
        """Select cointegration rank via Johansen trace test at 5 %."""
        try:
            result = coint_johansen(data.values, det_order=0, k_ar_diff=self._k_ar_diff)
            rank = 0
            for r in range(len(self._indicators)):
                if result.lr1[r] > result.cvt[r, 1]:
                    rank = r + 1
                else:
                    break
            return max(1, rank)
        except Exception:
            return 1

    def _validate(
        self, panel: pd.DataFrame, indicators: Optional[Sequence[str]]
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "VECMForecast expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if indicators:
            missing = [c for c in indicators if c not in panel.columns]
            if missing:
                raise ValueError(f"Indicators not found in panel: {missing}")
            if len(indicators) < 2:
                raise ValueError(
                    "VECMForecast requires at least 2 indicators for a cointegrated system."
                )
