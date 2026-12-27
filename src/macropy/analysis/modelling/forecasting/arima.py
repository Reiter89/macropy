"""ARIMAForecast — per-country ARIMA/scenario projections.

Requires ``statsmodels``.  Imports cleanly without it; raises ``ImportError``
at ``fit()`` time with a clear install instruction.

For each country the class fits an ``ARIMA(p, d, q)`` model and generates an
n-step forecast with confidence intervals.  All forecasts are returned as a
single MultiIndex DataFrame aligned with the canonical panel format so they can
be fed directly into ``LocalCache`` or ``FeatureMatrixPreparer``.

Example
-------
>>> from macropy.analysis.modelling.forecasting.arima import ARIMAForecast
>>>
>>> store = ...  # PanelStore
>>> fc = ARIMAForecast(
...     store.full(),
...     indicator="NGDP_RPCH",
...     order=(1, 0, 1),
...     horizon=5,
... )
>>> forecasts = fc.fit_predict()    # MultiIndex DataFrame (REF_AREA, year)
>>> fc.summary()                    # per-country model fit diagnostics
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from macropy.analysis.modelling.forecasting.periods import future_periods
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["ARIMAForecast"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


class ARIMAForecast:
    """Per-country ARIMA forecaster.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    indicator:
        The column to forecast (e.g. ``"NGDP_RPCH"``).
    order:
        ARIMA ``(p, d, q)`` order.  Default ``(1, 0, 1)``.  Ignored when
        ``auto_order=True``.
    horizon:
        Number of panel periods ahead to forecast (years for annual panels,
        quarters for quarterly panels).
    ref_areas:
        Subset of countries to fit.  Defaults to all countries.
    min_obs:
        Minimum non-NaN observations required to fit a model for a country.
        Countries with fewer observations are skipped.
    auto_order:
        When ``True``, the ARIMA order ``(p, d, q)`` is selected separately
        for every country by an exhaustive grid search over
        ``p ∈ {0,1,2,3}``, ``d ∈ {0,1}``, ``q ∈ {0,1,2,3}`` using the
        information criterion specified by *order_ic*.  The fixed *order*
        parameter is then ignored.  Default ``False``.
    order_ic:
        Information criterion used for auto order selection — ``"aic"``
        (default) or ``"bic"``.

    Raises
    ------
    ValueError
        If *indicator* is not in the panel.
    """

    #: Search grid for auto order selection.
    _P_RANGE = (0, 1, 2, 3)
    _D_RANGE = (0, 1)
    _Q_RANGE = (0, 1, 2, 3)

    def __init__(
        self,
        panel: pd.DataFrame,
        indicator: str,
        order: Tuple[int, int, int] = (1, 0, 1),
        horizon: int = 5,
        ref_areas: Optional[list[str]] = None,
        min_obs: int = 10,
        auto_order: bool = False,
        order_ic: str = "aic",
    ) -> None:
        self._validate(panel, indicator)
        if order_ic not in ("aic", "bic"):
            raise ValueError(f"order_ic must be 'aic' or 'bic', got '{order_ic}'.")
        self._panel = panel
        self._indicator = indicator
        self._order = order
        self._horizon = horizon
        self._ref_areas = ref_areas
        self._min_obs = min_obs
        self._auto_order = auto_order
        self._order_ic = order_ic
        self._models: Dict[str, object] = {}
        self._results: Dict[str, object] = {}
        self._selected_orders: Dict[str, Tuple[int, int, int]] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def panel(self) -> pd.DataFrame:
        """The canonical MultiIndex panel passed at construction."""
        return self._panel

    @property
    def indicator(self) -> str:
        """The indicator column being forecast."""
        return self._indicator

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_predict(self) -> pd.DataFrame:
        """Fit one ARIMA per country and return combined forecast DataFrame.

        Returns
        -------
        pandas.DataFrame
            MultiIndex ``(REF_AREA, TIME_PERIOD)`` with columns:
            ``forecast``, ``lower_ci``, ``upper_ci``.
            Countries with insufficient data are omitted.

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        """
        try:
            from statsmodels.tsa.arima.model import ARIMA
        except ImportError:
            raise ImportError(
                "ARIMAForecast requires statsmodels. "
                "Install with: pip install statsmodels"
            )

        countries = (
            self._ref_areas or self._panel.index.get_level_values(0).unique().tolist()
        )
        rows: list[pd.DataFrame] = []

        for country in countries:
            try:
                ts = self._panel.loc[country][self._indicator].dropna().sort_index()
            except KeyError:
                continue

            if len(ts) < self._min_obs:
                logger.debug(
                    "ARIMAForecast: skipping %s (only %d obs, need %d).",
                    country,
                    len(ts),
                    self._min_obs,
                )
                continue

            try:
                order = (
                    self._select_order(ts.values.astype(float), ARIMA)
                    if self._auto_order
                    else self._order
                )
                self._selected_orders[country] = order
                model = ARIMA(ts.values.astype(float), order=order)
                result = model.fit()
                self._models[country] = model
                self._results[country] = result

                fc = result.get_forecast(steps=self._horizon)
                fc_mean = fc.predicted_mean
                fc_ci = fc.conf_int(alpha=0.05)

                forecast_periods = future_periods(ts.index.max(), self._horizon)

                df_fc = pd.DataFrame(
                    {
                        "forecast": fc_mean,
                        "lower_ci": fc_ci[:, 0],
                        "upper_ci": fc_ci[:, 1],
                    },
                    index=forecast_periods,
                )
                df_fc.index.name = _TIME

                # Build MultiIndex
                df_fc[_AREA] = country
                df_fc = df_fc.set_index(_AREA, append=True).swaplevel()
                rows.append(df_fc)

            except Exception as exc:  # noqa: BLE001
                logger.warning("ARIMAForecast: %s failed (%s).", country, exc)

        if not rows:
            pd.MultiIndex.from_arrays([[], []], names=[_AREA, _TIME])
            return pd.DataFrame(columns=["forecast", "lower_ci", "upper_ci"])

        result_df = pd.concat(rows).sort_index()
        logger.info(
            "ARIMAForecast: fitted %d countries, horizon=%d.", len(rows), self._horizon
        )
        return result_df

    def summary(self) -> pd.DataFrame:
        """Return per-country model diagnostics (AIC, BIC, log-likelihood).

        Returns
        -------
        pandas.DataFrame
            Columns: ``aic``, ``bic``, ``llf``.  Index: REF_AREA.
        """
        if not self._results:
            raise RuntimeError("Call fit_predict() before summary().")
        rows = {}
        for country, res in self._results.items():
            rows[country] = {
                "aic": round(res.aic, 2),
                "bic": round(res.bic, 2),
                "llf": round(res.llf, 2),
            }
        return pd.DataFrame(rows).T

    def scenario(
        self,
        country: str,
        shocks: Dict[int, float],
    ) -> pd.Series:
        """Apply additive shocks to a country's forecast.

        Parameters
        ----------
        country:
            REF_AREA code.
        shocks:
            Dict of ``{year: shock_value}`` — e.g. ``{2026: -1.5}`` adds
            −1.5 percentage points to the year-2026 forecast.

        Returns
        -------
        pandas.Series
            Adjusted forecast series for *country*.

        Raises
        ------
        KeyError
            If *country* was not fitted.
        """
        if country not in self._results:
            raise KeyError(
                f"No fitted model for '{country}'. "
                "Run fit_predict() first and ensure the country has enough data."
            )
        res = self._results[country]
        fc = res.get_forecast(steps=self._horizon)
        fc_mean = pd.Series(fc.predicted_mean)

        ts = self._panel.loc[country][self._indicator].dropna().sort_index()
        fc_mean.index = future_periods(ts.index.max(), self._horizon)

        for yr, shock in shocks.items():
            if yr in fc_mean.index:
                fc_mean[yr] += shock
        return fc_mean

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def selected_orders(self) -> Dict[str, Tuple[int, int, int]]:
        """Per-country ARIMA orders selected when ``auto_order=True``.

        Returns
        -------
        dict
            ``{country: (p, d, q)}`` for every fitted country.
            Empty when ``auto_order=False``.
        """
        return dict(self._selected_orders)

    def _select_order(
        self,
        ts_values: np.ndarray,
        arima_cls,
    ) -> Tuple[int, int, int]:
        """Grid-search ARIMA order by AIC or BIC.

        Iterates over ``p ∈ {0,1,2,3}``, ``d ∈ {0,1}``,
        ``q ∈ {0,1,2,3}`` and returns the combination that minimises the
        chosen information criterion.  Convergence failures are silently
        skipped so the grid always produces at least one valid candidate.

        Parameters
        ----------
        ts_values:
            1-D float array of the time series.
        arima_cls:
            The ``ARIMA`` class imported from statsmodels.

        Returns
        -------
        tuple (p, d, q)
        """
        best_ic = np.inf
        best_order: Tuple[int, int, int] = (1, 0, 1)
        for p in self._P_RANGE:
            for d in self._D_RANGE:
                for q in self._Q_RANGE:
                    if p == 0 and q == 0:
                        continue  # pure random walk / constant only — skip
                    try:
                        res = arima_cls(ts_values, order=(p, d, q)).fit(
                            disp=False,
                            method_kwargs={"warn_convergence": False},
                        )
                        ic_val = res.aic if self._order_ic == "aic" else res.bic
                        if ic_val < best_ic:
                            best_ic = ic_val
                            best_order = (p, d, q)
                    except (ArithmeticError, RuntimeError, TypeError, ValueError):
                        pass
        logger.debug(
            "ARIMAForecast auto-order: best %s=%s for order=%s.",
            self._order_ic,
            round(best_ic, 2),
            best_order,
        )
        return best_order

    def _validate(self, panel: pd.DataFrame, indicator: str) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "ARIMAForecast expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if indicator not in panel.columns:
            raise ValueError(
                f"Indicator '{indicator}' not found in panel. "
                f"Available: {list(panel.columns)}"
            )
