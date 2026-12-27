"""GMMPanel — Arellano-Bond / Blundell-Bond dynamic panel GMM estimator.

Dynamic panel models include the lagged dependent variable as a regressor
(e.g. growth persistence, debt-growth nexus with lagged debt).  OLS and
standard fixed-effects estimators are biased in this setting (Nickell bias).
The Generalised Method of Moments (GMM) estimators of Arellano-Bond (1991)
and Blundell-Bond (1998) are the standard solution.

Arellano-Bond (AB) — Difference GMM
------------------------------------
First-differences the model to remove fixed effects, then instruments the
lagged differenced dependent variable with lags 2, 3, … of the level.

Blundell-Bond (BB) — System GMM
--------------------------------
Augments AB with a second set of equations in levels, instrumenting with
lagged first-differences.  BB is more efficient when the series is highly
persistent (close to unit-root behaviour), which is common for GDP levels.

Both estimators include the Sargan/Hansen over-identification test and the
Arellano-Bond AR(1)/AR(2) serial-correlation test for residual diagnostics.

This implementation uses ``linearmodels.panel`` when available and falls back
to a numpy-based two-step AB estimator for the difference-GMM case.

Example
-------
>>> from macropy.analysis.modelling.supervised.gmm import GMMPanel
>>>
>>> # Growth regression with lagged growth and investment as controls
>>> gp = GMMPanel(
...     panel,
...     dependent="NGDP_RPCH",
...     regressors=["BCA_NGDPD"],          # current-account balance / GDP
...     lags=2,                             # lags of dependent variable used
...     estimator="system",                 # "difference" or "system"
... )
>>> result = gp.fit()
>>> print(result.summary())
>>> result.ar_test()          # AR(1)/AR(2) test
>>> result.sargan_test()      # Sargan/Hansen J-test
"""

from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger as setup_logger
from typing import List, Literal

import numpy as np
import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["GMMPanel", "GMMResult"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

EstimatorType = Literal["difference", "system"]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class GMMResult:
    """Container for GMM panel estimation results.

    Attributes
    ----------
    coefficients : pd.Series
        Estimated coefficients (index = regressor names).
    std_errors : pd.Series
        Robust standard errors.
    t_stats : pd.Series
        t-statistics.
    p_values : pd.Series
        Two-tailed p-values.
    n_obs : int
        Number of observations used.
    n_groups : int
        Number of cross-sectional units.
    estimator : str
        ``"difference"`` or ``"system"``.
    _raw_result : object
        The underlying ``linearmodels`` result object (if available).
    _meta : dict
        Additional metadata from the numpy fallback estimator.
    """

    coefficients: pd.Series
    std_errors: pd.Series
    t_stats: pd.Series
    p_values: pd.Series
    n_obs: int
    n_groups: int
    estimator: str
    _raw_result: object = None
    _meta: dict = None

    def summary(self) -> pd.DataFrame:
        """Return coefficient table as a DataFrame."""
        return pd.DataFrame(
            {
                "coef": self.coefficients,
                "std_err": self.std_errors,
                "t_stat": self.t_stats,
                "p_value": self.p_values,
            }
        )

    def ar_test(self) -> dict:
        """Arellano-Bond AR(1) and AR(2) test on first-differenced residuals.

        Returns
        -------
        dict
            Keys: ``ar1_stat``, ``ar1_pval``, ``ar2_stat``, ``ar2_pval``,
            ``conclusion``.  Under the null H₀: no serial correlation at
            order 2 (AR(2) should be insignificant for valid instruments).
        """
        if self._raw_result is not None and hasattr(self._raw_result, "artest"):
            try:
                ar1 = self._raw_result.artest(1)
                ar2 = self._raw_result.artest(2)
                return {
                    "ar1_stat": float(ar1.stat),
                    "ar1_pval": float(ar1.pval),
                    "ar2_stat": float(ar2.stat),
                    "ar2_pval": float(ar2.pval),
                    "conclusion": (
                        "AR(2) p-value suggests valid instruments"
                        if ar2.pval > 0.05
                        else "AR(2) p-value < 0.05: possible instrument invalidity"
                    ),
                }
            except Exception as exc:
                logger.warning(
                    "GMMResult.ar_test: linearmodels artest failed (%s).", exc
                )

        if self._meta and "ar_tests" in self._meta:
            return self._meta["ar_tests"]

        return {
            "conclusion": "AR test not available — fit with linearmodels for full diagnostics."
        }

    def sargan_test(self) -> dict:
        """Sargan/Hansen over-identification test.

        Returns
        -------
        dict
            Keys: ``statistic``, ``p_value``, ``df``, ``conclusion``.
            H₀: instruments are valid (over-identifying restrictions hold).
            A large p-value means we fail to reject validity.
        """
        if self._raw_result is not None and hasattr(self._raw_result, "sargan"):
            try:
                sar = self._raw_result.sargan
                return {
                    "statistic": float(sar.stat),
                    "p_value": float(sar.pval),
                    "df": int(sar.df),
                    "conclusion": (
                        "Fail to reject H₀: instruments appear valid"
                        if sar.pval > 0.05
                        else "Reject H₀: possible instrument invalidity (p < 0.05)"
                    ),
                }
            except Exception as exc:
                logger.warning(
                    "GMMResult.sargan_test: linearmodels sargan failed (%s).", exc
                )

        if self._meta and "sargan" in self._meta:
            return self._meta["sargan"]

        return {
            "conclusion": "Sargan test not available — fit with linearmodels for full diagnostics."
        }


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class GMMPanel:
    """Dynamic panel GMM estimator (Arellano-Bond / Blundell-Bond).

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    dependent:
        Name of the dependent variable column (e.g. ``"NGDP_RPCH"``).
    regressors:
        List of exogenous regressor column names.  The lagged dependent
        variable is always included internally.
    lags:
        Number of lags of the dependent variable to include.  Default 1.
    estimator:
        ``"difference"`` for Arellano-Bond (AB/D-GMM) or ``"system"`` for
        Blundell-Bond (BB/S-GMM).  Default ``"system"``.
    max_lags_instruments:
        Maximum number of instrument lags to use.  Limiting this avoids
        instrument proliferation in short panels.  Default 4.
    time_effects:
        Include time fixed effects (year dummies).  Default ``True``.
    min_obs:
        Minimum non-NaN time-series observations required per country.
        Default 15.

    Raises
    ------
    ValueError
        If *dependent* or any *regressors* column is not in the panel.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        dependent: str,
        regressors: List[str],
        lags: int = 1,
        estimator: EstimatorType = "system",
        max_lags_instruments: int = 4,
        time_effects: bool = True,
        min_obs: int = 15,
    ) -> None:
        valid_estimators = ("difference", "system")
        if estimator not in valid_estimators:
            raise ValueError(
                f"GMMPanel: estimator must be one of {valid_estimators}, got '{estimator}'."
            )
        self._validate(panel, dependent, regressors)
        self._panel = panel
        self._dependent = dependent
        self._regressors = regressors
        self._lags = lags
        self._estimator = estimator
        self._max_lags_instr = max_lags_instruments
        self._time_effects = time_effects
        self._min_obs = min_obs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> GMMResult:
        """Estimate the dynamic panel GMM model.

        Tries ``linearmodels`` first; falls back to a pure numpy
        Arellano-Bond difference GMM if unavailable.

        Returns
        -------
        GMMResult
        """
        try:
            return self._fit_linearmodels()
        except ImportError:
            logger.info(
                "GMMPanel: linearmodels not found; using numpy AB-GMM fallback."
            )
            return self._fit_numpy_ab()

    # ------------------------------------------------------------------
    # linearmodels implementation
    # ------------------------------------------------------------------

    def _fit_linearmodels(self) -> GMMResult:
        try:
            from linearmodels.panel import BetweenOLS  # noqa: F401 — probe only

            # Prefer IVSystemGMM / IVGMMAbsorbing for dynamic panels.
            # Use AbsorbingLS or IVGMM from linearmodels.iv as available.
            from linearmodels.panel.model import (  # type: ignore[attr-defined]
                AbsorbingLS,
            )

            _ = AbsorbingLS
        except ImportError:
            raise ImportError("linearmodels not available")

        # For the system GMM / AB estimator linearmodels uses the DynamicPanel
        # interface available in linearmodels >= 6.0:
        try:
            if self._estimator == "system":
                from linearmodels.panel.dynamic import (  # type: ignore[attr-defined]
                    DynamicPanel,
                )
            else:
                from linearmodels.panel.dynamic import (  # type: ignore[attr-defined]
                    DynamicPanel,
                )
        except ImportError:
            raise ImportError("linearmodels DynamicPanel (>= 6.0) not available")

        # Prepare long-format panel with proper MultiIndex
        cols = [self._dependent] + self._regressors
        data = self._panel[cols].copy()
        # Ensure it's sorted and has correct names
        data.index.names = [_AREA, _TIME]

        # Build instrument lag range
        lags_start = self._lags + 1
        lags_end = min(lags_start + self._max_lags_instr, 10)

        try:
            if self._estimator == "system":
                mod = DynamicPanel(
                    data,
                    self._dependent,
                    dep_lags=self._lags,
                    exog=self._regressors if self._regressors else None,
                    lags=list(range(lags_start, lags_end)),
                    system=True,
                    time_effects=self._time_effects,
                )
            else:
                mod = DynamicPanel(
                    data,
                    self._dependent,
                    dep_lags=self._lags,
                    exog=self._regressors if self._regressors else None,
                    lags=list(range(lags_start, lags_end)),
                    system=False,
                    time_effects=self._time_effects,
                )

            res = mod.fit(cov_type="robust")
        except Exception as exc:
            raise ImportError(f"linearmodels DynamicPanel fit failed: {exc}") from exc

        param_names = list(res.params.index)
        result = GMMResult(
            coefficients=pd.Series(res.params.values, index=param_names),
            std_errors=pd.Series(res.std_errors.values, index=param_names),
            t_stats=pd.Series(res.tstats.values, index=param_names),
            p_values=pd.Series(res.pvalues.values, index=param_names),
            n_obs=int(res.nobs),
            n_groups=int(data.index.get_level_values(0).nunique()),
            estimator=self._estimator,
            _raw_result=res,
        )
        logger.info(
            "GMMPanel (linearmodels): fitted %s-GMM, n_obs=%d.",
            self._estimator,
            result.n_obs,
        )
        return result

    # ------------------------------------------------------------------
    # NumPy / pure-Python fallback: Arellano-Bond two-step D-GMM
    # ------------------------------------------------------------------

    def _fit_numpy_ab(self) -> GMMResult:
        """Two-step Arellano-Bond difference GMM (pure numpy fallback).

        First-differences to remove fixed effects; instruments the lagged
        differenced dependent variable with levels at lags 2, 3, ….
        """
        groups = self._panel.index.get_level_values(0).unique()
        all_cols = [self._dependent] + self._regressors

        # Collect per-country differenced data and instruments
        delta_y_list: list[np.ndarray] = []
        delta_X_list: list[np.ndarray] = []
        Z_list: list[np.ndarray] = []  # instruments

        for country in groups:
            try:
                ts = self._panel.loc[country, all_cols].sort_index().dropna()
            except KeyError:
                continue
            if len(ts) < self._min_obs:
                continue

            y = ts[self._dependent].values.astype(float)
            X = (
                ts[self._regressors].values.astype(float)
                if self._regressors
                else np.empty((len(y), 0))
            )

            T = len(y)
            # AB model: Δy_t = α Δy_{t-1} + β Δx_t + ε_t
            # Valid for t = lags+1 .. T-1 (0-indexed) → T - lags - 1 rows
            dy = np.diff(y)  # length T-1; dy[k] = y[k+1] - y[k]

            start = self._lags  # first valid row in differenced space
            # delta_y: Δy at t = lags+1..T-1 → dy[start:], length T-1-lags
            delta_y = dy[start:]
            # delta of lagged y (Δy_{t-1}..Δy_{t-lags}): dy[start-1..T-2]
            # For multi-lag case build a matrix column per lag
            lag_diff_cols = np.column_stack(
                [dy[start - k : T - 1 - k] for k in range(1, self._lags + 1)]
            )  # shape (T-1-lags, lags)
            delta_X_part = (
                np.diff(X, axis=0)[start:]
                if X.shape[1] > 0
                else np.empty((len(delta_y), 0))
            )

            # Instrument matrix: levels y_{t-2}, ..., y_{t-L-1} for each row
            n_diff = len(delta_y)  # T-1-lags
            inst_rows: list[np.ndarray] = []
            for i in range(n_diff):
                t = start + 1 + i  # time index in original series (0-based)
                lag_instr = np.array(
                    [
                        y[t - k] if (t - k) >= 0 else np.nan
                        for k in range(2, 2 + self._max_lags_instr)
                    ]
                )
                inst_rows.append(lag_instr)
            Z_i = np.array(inst_rows)

            if len(delta_y) < 3 or Z_i.shape[0] != n_diff:
                continue

            delta_X_full = np.hstack([lag_diff_cols, delta_X_part])
            mask = ~(
                np.isnan(delta_y)
                | np.isnan(delta_X_full).any(axis=1)
                | np.isnan(Z_i).any(axis=1)
            )
            if mask.sum() < 3:
                continue

            delta_y_list.append(delta_y[mask])
            delta_X_list.append(delta_X_full[mask])
            Z_list.append(Z_i[mask])

        if not delta_y_list:
            raise RuntimeError(
                "GMMPanel (numpy fallback): no countries had sufficient data."
            )

        # Stack all countries
        dy = np.concatenate(delta_y_list)
        dX = np.vstack(delta_X_list)
        Z = np.vstack(Z_list)

        # Initial GMM weighting: W = (Z'Z)^{-1}
        ZZ = Z.T @ Z
        try:
            W = np.linalg.inv(ZZ)
        except np.linalg.LinAlgError:
            W = np.linalg.pinv(ZZ)

        # One-step GMM: β = (X'Z W Z'X)^{-1} X'Z W Z'y
        ZX = Z.T @ dX
        Zy = Z.T @ dy
        A = dX.T @ Z @ W @ ZX
        b = dX.T @ Z @ W @ Zy
        try:
            beta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, b, rcond=None)[0]

        # Two-step update: use residuals to form optimal W
        resid = dy - dX @ beta
        S = (Z * resid[:, None]).T @ (Z * resid[:, None]) / len(dy)
        try:
            W2 = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            W2 = np.linalg.pinv(S)

        A2 = dX.T @ Z @ W2 @ Z.T @ dX
        b2 = dX.T @ Z @ W2 @ Z.T @ dy
        try:
            beta2 = np.linalg.solve(A2, b2)
        except np.linalg.LinAlgError:
            beta2 = np.linalg.lstsq(A2, b2, rcond=None)[0]

        # Robust sandwich variance estimator
        resid2 = dy - dX @ beta2
        G = dX.T @ Z @ W2 @ Z.T @ dX
        meat = (
            dX.T
            @ Z
            @ W2
            @ (Z * resid2[:, None]).T
            @ (Z * resid2[:, None])
            @ W2
            @ Z.T
            @ dX
        )
        try:
            Ginv = np.linalg.inv(G)
        except np.linalg.LinAlgError:
            Ginv = np.linalg.pinv(G)
        var_beta = Ginv @ meat @ Ginv
        se = np.sqrt(np.diag(var_beta))

        # Sargan test: J = n * resid'Z(ZZ)^{-1}Z'resid / (resid'resid)
        n_instr = Z.shape[1]
        n_regs = dX.shape[1]
        try:
            Zr = Z.T @ resid2
            sargan_stat = float(
                len(dy) * Zr @ np.linalg.pinv(ZZ) @ Zr / (resid2 @ resid2)
            )
        except Exception:
            sargan_stat = np.nan
        sargan_df = max(n_instr - n_regs, 1)
        from scipy import stats as _stats

        sargan_pval = (
            float(1 - _stats.chi2.cdf(sargan_stat, sargan_df))
            if not np.isnan(sargan_stat)
            else np.nan
        )

        # AR tests on first-differenced residuals
        def _ar_test(resid_arr: np.ndarray, order: int) -> tuple[float, float]:
            r = resid_arr[order:]
            r_lag = resid_arr[:-order]
            n_r = len(r)
            if n_r < 5:
                return np.nan, np.nan
            cov = float(r @ r_lag) / n_r
            var_r = float(r @ r) / n_r
            var_l = float(r_lag @ r_lag) / n_r
            stat = cov / np.sqrt(var_r * var_l / n_r) if (var_r * var_l) > 0 else np.nan
            pval = (
                float(2 * (1 - _stats.norm.cdf(abs(stat))))
                if not np.isnan(stat)
                else np.nan
            )
            return stat, pval

        ar1_stat, ar1_pval = _ar_test(resid2, 1)
        ar2_stat, ar2_pval = _ar_test(resid2, 2)

        # Build coefficient names
        lag_names = [f"L{k}.{self._dependent}" for k in range(1, self._lags + 1)]
        coef_names = lag_names + self._regressors

        t_stats = beta2 / np.where(se > 0, se, np.nan)
        p_vals = np.array(
            [
                float(2 * (1 - _stats.norm.cdf(abs(t)))) if not np.isnan(t) else np.nan
                for t in t_stats
            ]
        )

        result = GMMResult(
            coefficients=pd.Series(beta2, index=coef_names),
            std_errors=pd.Series(se, index=coef_names),
            t_stats=pd.Series(t_stats, index=coef_names),
            p_values=pd.Series(p_vals, index=coef_names),
            n_obs=len(dy),
            n_groups=len(delta_y_list),
            estimator="difference",
            _raw_result=None,
            _meta={
                "ar_tests": {
                    "ar1_stat": ar1_stat,
                    "ar1_pval": ar1_pval,
                    "ar2_stat": ar2_stat,
                    "ar2_pval": ar2_pval,
                    "conclusion": (
                        "AR(2) p-value suggests valid instruments"
                        if (not np.isnan(ar2_pval) and ar2_pval > 0.05)
                        else "AR(2) p-value < 0.05 or not available"
                    ),
                },
                "sargan": {
                    "statistic": sargan_stat,
                    "p_value": sargan_pval,
                    "df": sargan_df,
                    "conclusion": (
                        "Fail to reject H₀: instruments appear valid"
                        if (not np.isnan(sargan_pval) and sargan_pval > 0.05)
                        else "Reject H₀ or test not available"
                    ),
                },
            },
        )
        logger.info(
            "GMMPanel (numpy): fitted difference-GMM, n_obs=%d, n_groups=%d.",
            result.n_obs,
            result.n_groups,
        )
        return result

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(
        self,
        panel: pd.DataFrame,
        dependent: str,
        regressors: List[str],
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "GMMPanel: panel must have a (REF_AREA, TIME_PERIOD) MultiIndex."
            )
        missing = [c for c in [dependent] + regressors if c not in panel.columns]
        if missing:
            raise ValueError(f"GMMPanel: columns not found in panel: {missing}")
