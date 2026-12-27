"""VARForecast — multivariate Vector Autoregression with impulse response functions.

Requires ``statsmodels``.  Imports cleanly without it; raises ``ImportError``
at ``fit_predict()`` time with a clear install instruction.

For each country (or a single pooled group) a ``VAR(p)`` model is fitted on
the selected indicators.  The lag order ``p`` is selected automatically by the
chosen information criterion when ``maxlags=None``.  Multi-step forecasts
include confidence bands and can be used to replace or augment the
``ARIMAForecast`` output when multivariate dynamics matter.

Impulse Response Functions (IRF)
---------------------------------
``irf(country, periods, orth=True)`` returns the cumulative response of every
indicator to a one-standard-deviation shock in each indicator.  Orthogonalised
IRFs (Cholesky factorisation) are returned by default.

Output format
-------------
``fit_predict()`` returns a MultiIndex DataFrame ``(REF_AREA, TIME_PERIOD)``
with one column per indicator + ``_lower`` / ``_upper`` CI suffix columns.
This matches the ``LocalCache`` and ``FeatureMatrixPreparer`` input format.

Example
-------
>>> from macropy.analysis.modelling.forecasting.var import VARForecast
>>>
>>> vf = VARForecast(
...     store.actuals,
...     indicators=["NGDP_RPCH", "PCPIPCH", "LUR"],
...     horizon=5,
...     ic="aic",
... )
>>> forecasts = vf.fit_predict()          # MultiIndex (REF_AREA, TIME_PERIOD)
>>> irf_results = vf.irf("US", periods=10)
>>> irf_results["NGDP_RPCH"].plot()       # response of GDP growth to all shocks
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, List, Literal, Optional

import pandas as pd

from macropy.analysis.modelling.forecasting.periods import future_periods
from macropy.config.analysis.config_analysis import VAR_DEFAULT_INDICATORS
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["VARForecast", "IRFResult"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

ICType = Literal["aic", "bic", "hqic", "fpe"]


class IRFResult:
    """Thin wrapper around a statsmodels ``IRAnalysis`` result.

    Parameters
    ----------
    irf_analysis:
        The raw ``IRAnalysis`` object from statsmodels.
    indicator_names:
        Ordered list of indicator names (VAR variable order).
    """

    def __init__(self, irf_analysis, indicator_names: List[str]) -> None:
        self._irf = irf_analysis
        self._names = indicator_names

    def responses(self, orth: bool = True) -> pd.DataFrame:
        """All impulse responses as a long DataFrame.

        Parameters
        ----------
        orth:
            When ``True`` (default) return orthogonalised (Cholesky) IRFs.

        Returns
        -------
        pandas.DataFrame
            Index: ``period`` (0 = impact period).
            Columns: MultiIndex ``(impulse, response)`` where both levels are
            indicator names.
        """
        arr = self._irf.orth_irfs if orth else self._irf.irfs
        periods, n_resp, n_imp = arr.shape
        cols = pd.MultiIndex.from_product(
            [self._names, self._names], names=["impulse", "response"]
        )
        data = arr.reshape(periods, n_resp * n_imp)
        return pd.DataFrame(data, columns=cols, index=range(periods))

    def response(self, impulse: str, response: str, orth: bool = True) -> pd.Series:
        """Single impulse→response pair over time.

        Parameters
        ----------
        impulse:
            Indicator that receives the shock.
        response:
            Indicator whose reaction is measured.
        orth:
            Orthogonalised IRF (default True).

        Returns
        -------
        pandas.Series
            Index: period (0-based).  Name: ``{impulse} → {response}``.
        """
        arr = self._irf.orth_irfs if orth else self._irf.irfs
        i_idx = self._names.index(impulse)
        r_idx = self._names.index(response)
        return pd.Series(arr[:, r_idx, i_idx], name=f"{impulse} → {response}")

    def cum_responses(self, orth: bool = True) -> pd.DataFrame:
        """Cumulative impulse responses (cumsum over periods)."""
        return self.responses(orth=orth).cumsum()

    @property
    def raw(self):
        """The underlying statsmodels IRAnalysis object."""
        return self._irf


class VARForecast:
    """Per-country VAR(p) forecaster with optional IRF computation.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    indicators:
        The columns to include in the VAR system.  Must have ≥ 2 elements.
        When ``None`` (default) uses :data:`~macropy.config.VAR_DEFAULT_INDICATORS`
        intersected with the columns actually present in *panel*.
    maxlags:
        Maximum lag order to consider when selecting ``p``.  When ``None``
        (default), statsmodels auto-selects using *ic*.
    horizon:
        Number of panel periods ahead to forecast (years for annual panels,
        quarters for quarterly panels).
    ref_areas:
        Subset of countries to fit.  Defaults to all countries in *panel*.
    ic:
        Information criterion for automatic lag selection — ``"aic"``,
        ``"bic"``, ``"hqic"``, or ``"fpe"``.  Default ``"aic"``.
    min_obs:
        Minimum non-NaN observations (rows) required to fit a VAR for a
        country.  Countries below this threshold are skipped.
    alpha:
        Confidence level for forecast intervals (default 0.05 → 95 % CI).

    Raises
    ------
    ValueError
        If fewer than 2 *indicators* are supplied or any are missing from the
        panel.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        indicators: Optional[List[str]] = None,
        maxlags: Optional[int] = None,
        horizon: int = 5,
        ref_areas: Optional[List[str]] = None,
        ic: ICType = "aic",
        min_obs: int = 15,
        alpha: float = 0.05,
    ) -> None:
        # Resolve default indicators: use VAR_DEFAULT_INDICATORS intersected with
        # columns present in the panel to avoid KeyErrors at fit time.
        if indicators is None:
            indicators = [c for c in VAR_DEFAULT_INDICATORS if c in panel.columns]
        self._validate(panel, indicators)
        self._panel = panel
        self._indicators = list(indicators)
        self._maxlags = maxlags
        self._horizon = horizon
        self._ref_areas = ref_areas
        self._ic = ic
        self._min_obs = min_obs
        self._alpha = alpha
        self._fitted: Dict[str, object] = {}  # country → VARResultsWrapper
        self._selected_lags: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def indicators(self) -> List[str]:
        """VAR indicator variables."""
        return list(self._indicators)

    @property
    def fitted_countries(self) -> List[str]:
        """Countries for which a VAR was successfully fitted."""
        return list(self._fitted.keys())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_predict(self) -> pd.DataFrame:
        """Fit one VAR per country and return combined forecast DataFrame.

        Returns
        -------
        pandas.DataFrame
            MultiIndex ``(REF_AREA, TIME_PERIOD)`` with columns:
            ``{indicator}``, ``{indicator}_lower``, ``{indicator}_upper``
            for each indicator in the VAR system.
            Countries with insufficient data are omitted.

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        """
        try:
            from statsmodels.tsa.vector_ar.var_model import VAR
        except ImportError:
            raise ImportError(
                "VARForecast requires statsmodels. "
                "Install with: pip install statsmodels"
            )

        countries = (
            self._ref_areas or self._panel.index.get_level_values(0).unique().tolist()
        )
        rows: List[pd.DataFrame] = []

        for country in countries:
            try:
                ts = self._panel.loc[country][self._indicators].dropna().sort_index()
            except KeyError:
                continue

            if len(ts) < self._min_obs:
                logger.debug(
                    "VARForecast: skipping %s (only %d obs, need %d).",
                    country,
                    len(ts),
                    self._min_obs,
                )
                continue

            try:
                model = VAR(ts.values.astype(float))
                maxlags = self._maxlags or max(1, len(ts) // 5)
                result = model.fit(maxlags=maxlags, ic=self._ic, trend="c")
                # IC selection can choose 0 lags — force at least 1.
                if result.k_ar < 1:
                    result = model.fit(maxlags=1, ic=None, trend="c")
                self._fitted[country] = result
                self._selected_lags[country] = result.k_ar

                fc = result.forecast_interval(
                    ts.values[-result.k_ar :],
                    steps=self._horizon,
                    alpha=self._alpha,
                )
                fc_mean, fc_lower, fc_upper = fc

                forecast_index = future_periods(ts.index.max(), self._horizon)

                df_fc = pd.DataFrame(
                    fc_mean, index=forecast_index, columns=self._indicators
                )
                df_lower = pd.DataFrame(
                    fc_lower,
                    index=forecast_index,
                    columns=[f"{c}_lower" for c in self._indicators],
                )
                df_upper = pd.DataFrame(
                    fc_upper,
                    index=forecast_index,
                    columns=[f"{c}_upper" for c in self._indicators],
                )
                df_fc = pd.concat([df_fc, df_lower, df_upper], axis=1)
                df_fc.index.name = _TIME
                df_fc[_AREA] = country
                df_fc = df_fc.set_index(_AREA, append=True).swaplevel()
                rows.append(df_fc)

            except Exception as exc:
                logger.warning("VARForecast: %s failed (%s).", country, exc)

        if not rows:
            return pd.DataFrame()

        result_df = pd.concat(rows).sort_index()
        logger.info(
            "VARForecast: fitted %d countries, horizon=%d.", len(rows), self._horizon
        )
        return result_df

    def irf(
        self,
        country: str,
        periods: int = 10,
        orth: bool = True,
    ) -> IRFResult:
        """Compute impulse response functions for a fitted country.

        Parameters
        ----------
        country:
            REF_AREA code.  Must have been fitted by :meth:`fit_predict`.
        periods:
            Number of periods (years) for the IRF horizon.
        orth:
            Compute orthogonalised IRFs via Cholesky decomposition (default
            True).  Set False for reduced-form IRFs.

        Returns
        -------
        IRFResult
            Wrapper with ``response()``, ``cum_responses()``, and ``responses()``
            convenience methods.

        Raises
        ------
        KeyError
            If *country* was not fitted.
        """
        if country not in self._fitted:
            raise KeyError(
                f"No fitted VAR for '{country}'. " "Run fit_predict() first."
            )
        result = self._fitted[country]
        irf_analysis = result.irf(periods=periods)
        return IRFResult(irf_analysis, self._indicators)

    def summary(self) -> pd.DataFrame:
        """Per-country model diagnostics.

        Returns
        -------
        pandas.DataFrame
            Columns: ``selected_lags``, ``aic``, ``bic``, ``hqic``.
            Index: REF_AREA.
        """
        if not self._fitted:
            raise RuntimeError("Call fit_predict() before summary().")
        rows = {}
        for country, res in self._fitted.items():
            rows[country] = {
                "selected_lags": self._selected_lags.get(country, None),
                "aic": round(res.aic, 2),
                "bic": round(res.bic, 2),
                "hqic": round(res.hqic, 2),
            }
        return pd.DataFrame(rows).T

    def granger_causality(
        self,
        country: str,
        caused: str,
        causing: str,
        maxlag: Optional[int] = None,
    ) -> Dict[str, float]:
        """Test whether *causing* Granger-causes *caused* for a country.

        Parameters
        ----------
        country:
            REF_AREA code.  Must have been fitted.
        caused:
            The dependent indicator (Y in the test).
        causing:
            The candidate causal indicator (X in the test).
        maxlag:
            Lag order for the test.  Defaults to the model's selected lag.

        Returns
        -------
        dict
            Keys: ``f_stat``, ``p_value``, ``df_denom``, ``lag``.

        Raises
        ------
        KeyError
            If *country* was not fitted or indicator names are wrong.
        ImportError
            If statsmodels is not installed.
        """
        try:
            from statsmodels.tsa.stattools import grangercausalitytests
        except ImportError:
            raise ImportError("statsmodels is required for Granger causality tests.")

        if country not in self._fitted:
            raise KeyError(f"No fitted VAR for '{country}'.")
        for col in (caused, causing):
            if col not in self._indicators:
                raise KeyError(f"'{col}' not in indicators: {self._indicators}")

        ts = self._panel.loc[country][self._indicators].dropna().sort_index()
        data = ts[[caused, causing]].dropna()
        lag = maxlag or self._selected_lags.get(country, 1)
        test_result = grangercausalitytests(data.values, maxlag=lag, verbose=False)
        # Return results at the selected lag
        f_stat = test_result[lag][0]["ssr_ftest"][0]
        p_value = test_result[lag][0]["ssr_ftest"][1]
        df_denom = test_result[lag][0]["ssr_ftest"][3]
        return {
            "f_stat": round(float(f_stat), 4),
            "p_value": round(float(p_value), 4),
            "df_denom": int(df_denom),
            "lag": lag,
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self, panel: pd.DataFrame, indicators: List[str]) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "VARForecast expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if len(indicators) < 2:
            raise ValueError(
                f"VAR requires at least 2 indicators; got {len(indicators)}. "
                "Pass at least 2 indicator codes, or ensure the panel contains "
                "the VAR_DEFAULT_INDICATORS default columns."
            )
        missing = [c for c in indicators if c not in panel.columns]
        if missing:
            raise ValueError(
                f"Indicators not found in panel: {missing}. "
                f"Available: {list(panel.columns)}"
            )
