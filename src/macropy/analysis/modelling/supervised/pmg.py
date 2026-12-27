"""PMGModel — Pooled Mean Group / Mean Group panel estimator.

Implements the Pesaran, Shin & Smith (1999) PMG estimator for heterogeneous
panels with a long-run equilibrium relationship.  Also provides the simpler
Mean Group (MG) estimator and a Hausman poolability test.

Both estimators are based on per-country ARDL (AutoRegressive Distributed Lag)
models in error-correction form:

    Δy_it = φ_i (y_{i,t-1} − θ' x_{i,t-1})           [error correction]
           + Σ_j γ_{ij} Δy_{i,t-j}                    [short-run own lags]
           + Σ_j δ_{ij}' Δx_{i,t-j}                    [short-run X lags]
           + μ_i + ε_it

**PMG** constrains the long-run coefficients θ to be identical across countries
(pooled), while estimating short-run coefficients and the speed of adjustment
φ_i freely per country.  Estimation is via MLE (iterated GLS).

**MG** is simpler: fit separate ARDL per country, then average the resulting
long-run coefficients.  The MG estimator is consistent even when long-run
coefficients differ, but it is less efficient than PMG when long-run
homogeneity holds.

**Hausman test** tests H₀: long-run slope homogeneity (PMG is consistent).
Under H₁ (heterogeneity), only MG is consistent.

Implementation note
-------------------
This class uses ``statsmodels.tsa.ardl.ARDL`` for per-country estimation.
ARDL was added to statsmodels in version 0.13.

Example
-------
>>> from macropy.analysis.modelling.supervised.pmg import PMGModel
>>> pmg = PMGModel(
...     panel,
...     dependent="NGDP_RPCH",
...     regressors=["GGXWDG_NGDP", "BCA_NGDPD"],
...     lags=1,
... )
>>> result = pmg.fit()
>>> print(result.long_run_coefficients())
>>> print(result.short_run_coefficients())
>>> print(result.hausman_test())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from logging import getLogger as setup_logger
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["PMGModel", "PMGResult"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


@dataclass
class PMGResult:
    """Container for PMGModel / MG estimation results.

    Attributes
    ----------
    estimator:
        ``"pmg"`` (Pooled Mean Group) or ``"mg"`` (Mean Group).
    long_run:
        Per-variable long-run coefficients.  For PMG these are pooled
        (identical across countries); for MG these are cross-country means.
    long_run_se:
        Standard errors of the long-run coefficients.
    short_run_country:
        Per-country DataFrame of short-run and error-correction coefficients.
    n_countries:
        Number of countries successfully estimated.
    n_obs_total:
        Total observation count across countries.
    _mg_long_run_by_country:
        Per-country long-run coefficients (used internally for Hausman test).
    """

    estimator: str
    long_run: pd.Series
    long_run_se: pd.Series
    short_run_country: pd.DataFrame
    n_countries: int
    n_obs_total: int
    _mg_long_run_by_country: pd.DataFrame = field(default_factory=pd.DataFrame)

    def long_run_coefficients(self) -> pd.DataFrame:
        """Long-run coefficients with standard errors and t-statistics.

        Returns
        -------
        pandas.DataFrame
            Columns: ``coef``, ``std_err``, ``t_stat``.
        """
        df = pd.DataFrame(
            {
                "coef": self.long_run,
                "std_err": self.long_run_se,
            }
        )
        df["t_stat"] = df["coef"] / df["std_err"].replace(0, np.nan)
        return df.round(4)

    def short_run_coefficients(self) -> pd.DataFrame:
        """Per-country short-run coefficients.

        Returns
        -------
        pandas.DataFrame
            MultiIndex ``(REF_AREA, variable)`` with ``coef`` column.
        """
        return self.short_run_country

    def hausman_test(self) -> Dict[str, float]:
        """Hausman poolability test.

        Tests H₀: PMG (long-run homogeneity) is consistent.
        Under H₁ (heterogeneity), only MG is consistent.

        The test statistic is:
            H = n * (θ_mg − θ_pmg)' [Var(θ_mg) − Var(θ_pmg)]⁻¹ (θ_mg − θ_pmg)

        which is asymptotically χ²(k) under H₀.

        Returns
        -------
        dict
            Keys: ``statistic``, ``p_value``, ``df``, ``conclusion``.
        """
        if self._mg_long_run_by_country.empty:
            return {
                "statistic": np.nan,
                "p_value": np.nan,
                "df": np.nan,
                "conclusion": "N/A (MG not available)",
            }

        # MG long-run mean and variance
        theta_mg = self._mg_long_run_by_country.mean()
        var_mg = self._mg_long_run_by_country.var() / len(self._mg_long_run_by_country)
        theta_pmg = self.long_run

        # Align
        common_vars = theta_mg.index.intersection(theta_pmg.index)
        diff = theta_mg[common_vars] - theta_pmg[common_vars]
        var_diff = (var_mg[common_vars] - (self.long_run_se[common_vars] ** 2)).clip(
            lower=1e-12
        )

        k = len(common_vars)
        try:
            H = float(self.n_countries * (diff.values**2 / var_diff.values).sum())
        except Exception:
            return {
                "statistic": np.nan,
                "p_value": np.nan,
                "df": k,
                "conclusion": "N/A",
            }

        from scipy.stats import chi2 as _chi2  # type: ignore

        p_val = float(1 - _chi2.cdf(H, df=k))
        conclusion = (
            "Reject H₀ (heterogeneous LR)"
            if p_val < 0.05
            else "Fail to reject H₀ (PMG consistent)"
        )
        return {
            "statistic": round(H, 4),
            "p_value": round(p_val, 4),
            "df": k,
            "conclusion": conclusion,
        }


class PMGModel:
    """Pooled Mean Group / Mean Group estimator.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    dependent:
        Column name of the dependent variable.
    regressors:
        Column names of the regressors (included in long-run equilibrium).
    lags:
        Number of lags for the ARDL model (applied to both y and X).
        Default 1.
    estimator:
        ``"pmg"`` (default) or ``"mg"``.
    min_obs:
        Minimum time-series length required to fit a country's ARDL.
        Default 15.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        dependent: str,
        regressors: Sequence[str],
        lags: int = 1,
        estimator: str = "pmg",
        min_obs: int = 15,
    ) -> None:
        self._validate(panel, dependent, regressors, estimator)
        self._panel = panel
        self._dependent = dependent
        self._regressors = list(regressors)
        self._lags = lags
        self._estimator = estimator
        self._min_obs = min_obs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> PMGResult:
        """Fit the PMG or MG estimator.

        Returns
        -------
        PMGResult
            See :class:`PMGResult` for the full API.

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        RuntimeError
            If fewer than 2 countries can be estimated.
        """
        try:
            from statsmodels.tsa.ardl import ARDL  # noqa: F401
        except ImportError:
            raise ImportError(
                "PMGModel requires statsmodels >= 0.13.0. "
                "Install with: pip install 'statsmodels>=0.13'"
            )

        country_results = self._fit_per_country()
        if len(country_results) < 2:
            raise RuntimeError(
                f"PMGModel: only {len(country_results)} countries could be estimated "
                f"(minimum 2 required)."
            )

        # Collect per-country long-run coefficients and their SEs
        lr_by_country = pd.DataFrame(
            {c: r["long_run"] for c, r in country_results.items()}
        ).T  # shape: (n_countries, k_regressors)

        pd.DataFrame({c: r["long_run_se"] for c, r in country_results.items()}).T

        short_run_rows = []
        for country, r in country_results.items():
            for var, coef in r["short_run"].items():
                short_run_rows.append(
                    {_AREA: country, "variable": var, "coef": round(coef, 4)}
                )
        short_run_df = (
            pd.DataFrame(short_run_rows).set_index([_AREA, "variable"])
            if short_run_rows
            else pd.DataFrame()
        )

        n_obs = sum(r["n_obs"] for r in country_results.values())

        if self._estimator == "mg":
            # Mean Group: simple cross-country mean of long-run coefficients
            theta = lr_by_country.mean()
            theta_se = lr_by_country.std() / np.sqrt(len(lr_by_country))
            return PMGResult(
                estimator="mg",
                long_run=theta,
                long_run_se=theta_se,
                short_run_country=short_run_df,
                n_countries=len(country_results),
                n_obs_total=n_obs,
                _mg_long_run_by_country=lr_by_country,
            )

        # PMG: iterate towards pooled long-run coefficients via MLE
        theta_pmg, theta_se_pmg = self._pmg_iterate(country_results, lr_by_country)

        return PMGResult(
            estimator="pmg",
            long_run=theta_pmg,
            long_run_se=theta_se_pmg,
            short_run_country=short_run_df,
            n_countries=len(country_results),
            n_obs_total=n_obs,
            _mg_long_run_by_country=lr_by_country,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fit_per_country(self) -> Dict[str, Dict]:
        """Fit ARDL per country and extract long-run and short-run coefficients."""
        from statsmodels.tsa.ardl import ARDL

        results: Dict[str, Dict] = {}
        countries = self._panel.index.get_level_values(0).unique()
        for country in countries:
            try:
                cols = [self._dependent] + self._regressors
                ts = self._panel.loc[country][cols].sort_index().dropna()
                if len(ts) < self._min_obs:
                    logger.debug(
                        "PMGModel: skipping %s — too few obs (%d).", country, len(ts)
                    )
                    continue
                y = ts[self._dependent]
                X = ts[self._regressors]
                # Convert integer year index to PeriodIndex so statsmodels
                # recognises it as a supported date-based index and can
                # generate forecasts without emitting ValueWarning.
                period_idx = pd.PeriodIndex(y.index.astype(int), freq="A")
                y = y.set_axis(period_idx)
                X = X.set_axis(period_idx)
                lags_dict = {reg: self._lags for reg in self._regressors}
                mod = ARDL(y, lags=self._lags, exog=X, order=lags_dict)
                fitted = mod.fit()

                # Extract long-run coefficients from ARDL representation
                lr, lr_se = self._extract_long_run(fitted, self._regressors)
                # Short-run: first-difference lags + ECM coefficient
                sr = self._extract_short_run(fitted)
                results[country] = {
                    "long_run": lr,
                    "long_run_se": lr_se,
                    "short_run": sr,
                    "n_obs": int(fitted.nobs),
                }
            except Exception as exc:
                logger.debug("PMGModel: country %s failed: %s", country, exc)
                continue

        logger.info(
            "PMGModel: estimated %d/%d countries successfully.",
            len(results),
            len(countries),
        )
        return results

    def _extract_long_run(
        self, fitted, regressors: List[str]
    ) -> Tuple[pd.Series, pd.Series]:
        """Compute long-run multipliers from ARDL coefficient estimates."""
        params = fitted.params
        # Long-run: θ_j = sum of X lag coefficients / (1 - sum of Y lag coefficients)
        y_lags_sum = sum(
            float(params.get(f"L{lag}.{self._dependent}", 0.0))
            for lag in range(1, self._lags + 1)
        )
        denom = 1.0 - y_lags_sum
        if abs(denom) < 1e-8:
            denom = 1e-8

        lr_coefs: Dict[str, float] = {}
        lr_ses: Dict[str, float] = {}
        for reg in regressors:
            x_sum = sum(
                float(
                    params.get(
                        f"L{lag}.{reg}",
                        params.get(reg, 0.0) if lag == 0 else 0.0,
                    )
                )
                for lag in range(self._lags + 1)
            )
            lr_coefs[reg] = round(x_sum / denom, 6)
            # Delta method SE (simplified): se_lr ≈ se(X_sum) / |denom|
            try:
                cov = fitted.cov_params()
                x_keys = [k for k in params.index if reg in k]
                if x_keys:
                    se_x = float(
                        np.sqrt(
                            sum(float(cov.loc[k, k]) for k in x_keys if k in cov.index)
                        )
                    )
                else:
                    se_x = float(fitted.bse.get(reg, np.nan))
                lr_ses[reg] = round(se_x / abs(denom), 6)
            except Exception:
                lr_ses[reg] = np.nan

        return pd.Series(lr_coefs), pd.Series(lr_ses)

    def _extract_short_run(self, fitted) -> Dict[str, float]:
        """Extract short-run parameters: ECM speed + contemporaneous X effects."""
        params = fitted.params
        sr: Dict[str, float] = {}
        # ECM speed: coefficient on L1.y (negated = phi in ECM)
        for key in params.index:
            if key.startswith("L1.") or key == "const":
                sr[key] = round(float(params[key]), 6)
        return sr

    def _pmg_iterate(
        self,
        country_results: Dict[str, Dict],
        lr_by_country: pd.DataFrame,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> Tuple[pd.Series, pd.Series]:
        """Simplified PMG iteration: weighted average of country LR coefficients.

        Uses GLS weights (inverse variance) per country and iterates until
        convergence.  This is an approximation to the full PMG MLE.
        """
        # Initial estimate: unweighted mean
        theta = lr_by_country.mean()
        # Per-country variances from SEs
        variances = pd.DataFrame(
            {c: r["long_run_se"] ** 2 for c, r in country_results.items()}
        ).T.fillna(1.0)
        variances = variances.clip(lower=1e-12)

        for _ in range(max_iter):
            # GLS weights: w_i = 1/var_i
            weights = 1.0 / variances
            theta_new = (lr_by_country * weights).sum() / weights.sum()
            if (theta_new - theta).abs().max() < tol:
                theta = theta_new
                break
            theta = theta_new

        # Pooled SE: sqrt(1 / sum(1/var_i))
        theta_se = pd.Series(
            np.sqrt(1.0 / weights.sum()),
            index=theta.index,
        )
        return theta, theta_se

    def _validate(
        self,
        panel: pd.DataFrame,
        dependent: str,
        regressors: Sequence[str],
        estimator: str,
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "PMGModel expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        cols = [dependent] + list(regressors)
        missing = [c for c in cols if c not in panel.columns]
        if missing:
            raise ValueError(f"Columns not found in panel: {missing}")
        if estimator not in ("pmg", "mg"):
            raise ValueError(f"estimator must be 'pmg' or 'mg', got '{estimator}'.")
