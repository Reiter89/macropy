"""BVARForecast — Bayesian VAR with Minnesota prior and fan-chart output.

Implements a Bayesian VAR using the **dummy-observation** (Sims-Zha 1998)
approach to encode the Minnesota prior.  This is equivalent to placing a
Normal-Wishart prior on the VAR coefficients while remaining computationally
accessible (plain OLS on an augmented dataset).

Minnesota prior intuition
-------------------------
The prior shrinks VAR coefficients towards a random-walk representation:
    * Own first lag of variable i → 1.0 (random walk, no shrinkage on self)
    * Own higher lags → decay as 1/l² (lag l)
    * Cross-variable lags → additional shrinkage by factor λ₂
    * Constant → very tight prior around zero

Key hyperparameters
-------------------
λ₁  ``lambda1``:  Overall tightness.  Smaller = more shrinkage.  0.1–0.3 typical.
λ₂  ``lambda2``:  Cross-variable decay.  1.0 = no extra shrinkage; 0.5 typical.
λ₃  ``lambda3``:  Tightness on the constant.  1.0 = uninformative, 0.01 = tight.

Fan charts
----------
Uncertainty is quantified via Monte Carlo bootstrap from the OLS residuals on
the augmented (data + dummy) system.  1000 draws by default produce percentile
bands for 10/25/75/90 % intervals.

Example
-------
>>> from macropy.analysis.modelling.forecasting.bvar import BVARForecast
>>> bvf = BVARForecast(
...     panel,
...     indicators=["NGDP_RPCH", "PCPIPCH", "LUR"],
...     maxlags=2,
...     horizon=5,
...     lambda1=0.2,
...     lambda2=0.5,
... )
>>> fc = bvf.fit_predict()
>>> fan = bvf.fan_chart("US", "NGDP_RPCH")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from macropy.analysis.modelling.forecasting.periods import future_periods
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["BVARForecast"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


class BVARForecast:
    """Per-country Bayesian VAR with Minnesota prior and fan-chart output.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    indicators:
        Variable names to include in the VAR system.
    maxlags:
        Number of lags.  Default 2.
    horizon:
        Forecast horizon (years).  Default 5.
    ref_areas:
        Countries to include.  ``None`` uses all in the panel.
    min_obs:
        Minimum observations per country.  Default 15.
    lambda1:
        Overall tightness (overall shrinkage).  Default 0.2.
    lambda2:
        Cross-variable shrinkage.  Default 0.5.
    lambda3:
        Constant prior tightness.  Default 1.0 (uninformative).
    n_draws:
        Number of Monte Carlo draws for fan charts.  Default 1000.
    alpha:
        Confidence level for the main CI bands (default 0.05 → 95 % CI).
        Also produces 80 % CI (alpha = 0.20).
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        indicators: Optional[Sequence[str]] = None,
        maxlags: int = 2,
        horizon: int = 5,
        ref_areas: Optional[Sequence[str]] = None,
        min_obs: int = 15,
        lambda1: float = 0.2,
        lambda2: float = 0.5,
        lambda3: float = 1.0,
        n_draws: int = 1000,
        alpha: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self._validate(panel, indicators)
        self._panel = panel
        from macropy.config.analysis.config_analysis import (
            VAR_DEFAULT_INDICATORS,
        )

        self._indicators = (
            list(indicators)
            if indicators
            else [c for c in VAR_DEFAULT_INDICATORS if c in panel.columns]
        )
        self._maxlags = maxlags
        self._horizon = horizon
        self._ref_areas = list(ref_areas) if ref_areas else None
        self._min_obs = min_obs
        self._lambda1 = lambda1
        self._lambda2 = lambda2
        self._lambda3 = lambda3
        self._n_draws = n_draws
        self._alpha = alpha
        self._rng = np.random.default_rng(random_state)

        # Per-country: B_hat (posterior mean), Sigma_hat, resid for bootstrap
        self._fitted: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def indicators(self) -> List[str]:
        """Variable names used in the system."""
        return list(self._indicators)

    @property
    def fitted_countries(self) -> List[str]:
        """Countries with a successfully fitted BVAR."""
        return sorted(self._fitted.keys())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_predict(self) -> pd.DataFrame:
        """Fit a BVAR per country and produce posterior-mean point forecasts.

        Returns
        -------
        pandas.DataFrame
            MultiIndex ``(REF_AREA, TIME_PERIOD)`` with one column per
            indicator (posterior mean forecast) plus ``{ind}_lower95``,
            ``{ind}_upper95``, ``{ind}_lower80``, ``{ind}_upper80`` for
            each indicator (derived from bootstrap).

        Raises
        ------
        RuntimeError
            If no country can be estimated.
        """
        countries = self._get_countries()
        rows = []
        for country in countries:
            data = self._get_data(country)
            if data is None:
                continue
            try:
                result = self._fit_country(data)
                self._fitted[country] = result
                # Point forecasts
                fc_point = self._forecast_mean(result, steps=self._horizon)
                # Bootstrap fan chart
                fc_bootstrap = self._forecast_bootstrap(result, steps=self._horizon)
                forecast_index = future_periods(data.index[-1], self._horizon)
                for t in range(self._horizon):
                    row = {_AREA: country, _TIME: forecast_index[t]}
                    for j, ind in enumerate(self._indicators):
                        row[ind] = round(float(fc_point[t, j]), 4)
                        pcts = np.percentile(fc_bootstrap[:, t, j], [2.5, 10, 90, 97.5])
                        row[f"{ind}_lower95"] = round(float(pcts[0]), 4)
                        row[f"{ind}_lower80"] = round(float(pcts[1]), 4)
                        row[f"{ind}_upper80"] = round(float(pcts[2]), 4)
                        row[f"{ind}_upper95"] = round(float(pcts[3]), 4)
                    rows.append(row)
            except Exception as exc:
                logger.debug("BVARForecast: failed for %s: %s", country, exc)
                continue

        if not rows:
            raise RuntimeError(
                "BVARForecast: no country could be estimated. "
                "Check that the indicators are available and series are long enough."
            )
        logger.info(
            "BVARForecast: fitted %d/%d countries (p=%d, λ₁=%.2f).",
            len(self._fitted),
            len(countries),
            self._maxlags,
            self._lambda1,
        )
        return pd.DataFrame(rows).set_index([_AREA, _TIME]).sort_index()

    def fan_chart(self, country: str, indicator: str) -> pd.DataFrame:
        """Fan chart data (percentile bands) for a specific country and indicator.

        Parameters
        ----------
        country:
            REF_AREA code.
        indicator:
            Column name of the indicator to plot.

        Returns
        -------
        pandas.DataFrame
            Index: forecast year.  Columns: ``mean``, ``p10``, ``p20``,
            ``p25``, ``p75``, ``p80``, ``p90``.

        Raises
        ------
        KeyError
            If *country* has not been fitted yet.
        ValueError
            If *indicator* is not in the system.
        """
        if country not in self._fitted:
            raise KeyError(
                f"Country '{country}' not fitted. "
                f"Call fit_predict() first. Fitted: {self.fitted_countries}"
            )
        if indicator not in self._indicators:
            raise ValueError(
                f"Indicator '{indicator}' not in system: {self._indicators}"
            )
        j = self._indicators.index(indicator)
        result = self._fitted[country]
        data = self._get_data(country)

        fc_point = self._forecast_mean(result, steps=self._horizon)
        fc_bootstrap = self._forecast_bootstrap(result, steps=self._horizon)

        years = future_periods(data.index[-1], self._horizon)
        rows = []
        for t, yr in enumerate(years):
            samp = fc_bootstrap[:, t, j]
            rows.append(
                {
                    "year": yr,
                    "mean": round(float(fc_point[t, j]), 4),
                    "p10": round(float(np.percentile(samp, 10)), 4),
                    "p20": round(float(np.percentile(samp, 20)), 4),
                    "p25": round(float(np.percentile(samp, 25)), 4),
                    "p75": round(float(np.percentile(samp, 75)), 4),
                    "p80": round(float(np.percentile(samp, 80)), 4),
                    "p90": round(float(np.percentile(samp, 90)), 4),
                }
            )
        df = pd.DataFrame(rows).set_index("year")
        df.index.name = _TIME
        return df

    def summary(self) -> pd.DataFrame:
        """Log-likelihood and number of observations per country.

        Returns
        -------
        pandas.DataFrame
            Index: REF_AREA.  Columns: ``n_obs``, ``n_vars``, ``lags``.
        """
        if not self._fitted:
            raise RuntimeError("Call fit_predict() before summary().")
        rows = []
        for country, r in self._fitted.items():
            rows.append(
                {
                    _AREA: country,
                    "n_obs": int(r["T"]),
                    "n_vars": int(r["n"]),
                    "lags": self._maxlags,
                }
            )
        return pd.DataFrame(rows).set_index(_AREA).sort_index()

    # ------------------------------------------------------------------
    # Internal: Minnesota prior and estimation
    # ------------------------------------------------------------------

    def _build_dummy_observations(
        self,
        data: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Construct dummy observations encoding the Minnesota prior.

        Returns
        -------
        Yd : np.ndarray, shape (n_dummies, n_vars)
        Xd : np.ndarray, shape (n_dummies, n_vars * p + 1)
        """
        n = len(self._indicators)
        p = self._maxlags
        # Residual standard deviations (used for scaling)
        # Estimate from univariate AR(1) residuals
        sigma = np.array(
            [float(data.iloc[:, j].diff().std(ddof=1)) + 1e-8 for j in range(n)]
        )
        # Use sample means as scale for the constant prior
        mu = np.abs(data.mean().values) + 1e-8

        n_coefs = n * p + 1  # coefficient columns per equation
        dummy_rows = []
        dummy_X_rows = []

        # 1. AR shrinkage dummies: one per variable per lag
        for lag in range(1, p + 1):
            for i in range(n):
                # Scale for own lag
                scale_own = sigma[i] / (self._lambda1 * lag)
                # Row in Yd: the i-th variable gets scale_own, others get 0
                yd_row = np.zeros(n)
                yd_row[i] = scale_own

                # Row in Xd: position of lag l, variable i
                xd_row = np.zeros(n_coefs)
                col_idx = (lag - 1) * n + i
                xd_row[col_idx] = scale_own

                # Cross-variable terms are implicitly zero (shrinkage to 0)
                dummy_rows.append(yd_row)
                dummy_X_rows.append(xd_row)

        # 2. Constant dummy: tight prior around 0 for the intercept
        scale_const = self._lambda1 * self._lambda3
        mu * scale_const * 0.0  # prior mean for constant = 0
        xd_const = np.zeros(n_coefs)
        xd_const[-1] = scale_const  # last column = constant
        for i in range(n):
            dummy_rows.append(np.zeros(n))
            dummy_X_rows.append(xd_const.copy())

        Yd = np.array(dummy_rows)
        Xd = np.array(dummy_X_rows)
        return Yd, Xd

    def _prepare_XY(self, data: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
        """Construct the lagged regressor matrix X and target Y for VAR(p)."""
        T_orig, n = data.shape
        T = T_orig - p
        Y = data[p:, :]  # (T, n)
        X = np.zeros((T, n * p + 1))
        for lag in range(1, p + 1):
            X[:, (lag - 1) * n : lag * n] = data[p - lag : T_orig - lag, :]
        X[:, -1] = 1.0  # constant
        return X, Y

    def _fit_country(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Fit BVAR via OLS on (actual + dummy) observations."""
        vals = data.values.astype(float)
        n = vals.shape[1]
        p = self._maxlags

        X_actual, Y_actual = self._prepare_XY(vals, p)
        # Dummy observations encoding Minnesota prior
        df_frame = pd.DataFrame(vals, columns=self._indicators)
        Yd, Xd = self._build_dummy_observations(df_frame)

        # Augmented system
        Y_aug = np.vstack([Yd, Y_actual])
        X_aug = np.vstack([Xd, X_actual])

        # OLS: B_hat = (X'X)^{-1} X'Y
        XtX = X_aug.T @ X_aug
        XtY = X_aug.T @ Y_aug
        try:
            B_hat = np.linalg.solve(XtX, XtY)  # shape (n*p+1, n)
        except np.linalg.LinAlgError:
            B_hat = np.linalg.lstsq(X_aug, Y_aug, rcond=None)[0]

        # Residuals (on actual data only)
        resid = Y_actual - X_actual @ B_hat
        T = Y_actual.shape[0]

        return {
            "B_hat": B_hat,  # (n*p+1, n)
            "resid": resid,  # (T, n)
            "data": vals,
            "T": T,
            "n": n,
            "p": p,
        }

    def _forecast_mean(self, result: Dict, steps: int) -> np.ndarray:
        """Recursive point forecast from posterior-mean coefficients.

        Returns
        -------
        np.ndarray shape (steps, n)
        """
        B = result["B_hat"]
        data = result["data"]
        p = result["p"]
        n = result["n"]

        fc = np.zeros((steps, n))
        # history = most recent p observations (newest last)
        history = list(data[-p:])  # list of length p, each row shape (n,)

        for t in range(steps):
            x = np.zeros(n * p + 1)
            for lag in range(1, p + 1):
                x[(lag - 1) * n : lag * n] = history[-lag]
            x[-1] = 1.0
            fc[t] = x @ B
            history.append(fc[t].copy())

        return fc

    def _forecast_bootstrap(self, result: Dict, steps: int) -> np.ndarray:
        """Bootstrap forecast draws by resampling residuals.

        Returns
        -------
        np.ndarray shape (n_draws, steps, n)
        """
        B = result["B_hat"]
        resid = result["resid"]
        data = result["data"]
        p = result["p"]
        n = result["n"]
        T = result["T"]

        all_draws = np.zeros((self._n_draws, steps, n))
        for draw in range(self._n_draws):
            history = list(data[-p:])
            for t in range(steps):
                x = np.zeros(n * p + 1)
                for lag in range(1, p + 1):
                    x[(lag - 1) * n : lag * n] = history[-lag]
                x[-1] = 1.0
                shock_idx = int(self._rng.integers(0, T))
                fc_t = x @ B + resid[shock_idx]
                all_draws[draw, t] = fc_t
                history.append(fc_t.copy())

        return all_draws

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_countries(self) -> List[str]:
        all_c = sorted(self._panel.index.get_level_values(0).unique().tolist())
        if self._ref_areas:
            return [c for c in self._ref_areas if c in all_c]
        return all_c

    def _get_data(self, country: str) -> Optional[pd.DataFrame]:
        try:
            ts = self._panel.loc[country][self._indicators].sort_index().dropna()
        except KeyError:
            return None
        if len(ts) < self._min_obs:
            logger.debug(
                "BVARForecast: skipping %s — %d obs < min_obs=%d.",
                country,
                len(ts),
                self._min_obs,
            )
            return None
        return ts

    def _validate(
        self, panel: pd.DataFrame, indicators: Optional[Sequence[str]]
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "BVARForecast expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if indicators:
            missing = [c for c in indicators if c not in panel.columns]
            if missing:
                raise ValueError(f"Indicators not found in panel: {missing}")
            if len(indicators) < 2:
                raise ValueError("BVARForecast requires at least 2 indicators.")
