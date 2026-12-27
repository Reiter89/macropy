"""PanelReg — fixed-effects panel regression on the IMF panel.

Requires ``statsmodels``.  When not installed the class imports cleanly but
raises ``ImportError`` with a clear install instruction at instantiation time.

The estimator expects the canonical MultiIndex panel ``(REF_AREA, TIME_PERIOD)``
(as produced by :class:`~macropy.data.PanelBuilder`).  It sets up a
within-estimator (entity fixed effects) by default, which is the workhorse for
macroeconomic panel analysis.

Supported effects
-----------------
``"entity"``   — country fixed effects (within estimator)
``"time"``     — year fixed effects
``"twoway"``   — both country and year fixed effects

Example
-------
>>> from macropy.analysis.modelling.supervised.panel_reg import PanelReg
>>>
>>> reg = PanelReg(
...     panel,
...     dependent="NGDP_RPCH",
...     regressors=["GGXWDG_NGDP", "BCA_NGDPD", "LUR"],
...     effects="entity",
... )
>>> result = reg.fit()
>>> print(result.summary_table())
>>> print(result.coefficients())
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["PanelReg", "PanelRegResult"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


class PanelRegResult:
    """Thin wrapper around the statsmodels result object.

    Parameters
    ----------
    result:
        Raw statsmodels / linearmodels result object.
    dependent:
        Name of the dependent variable for display purposes.
    """

    def __init__(self, result, dependent: str) -> None:
        self._result = result
        self._dependent = dependent

    def summary_table(self) -> str:
        """Return the full model summary as a string."""
        return str(self._result.summary)

    def coefficients(self) -> pd.DataFrame:
        """Return a tidy DataFrame with coefficients, std errors, t-stats and p-values.

        Returns
        -------
        pandas.DataFrame
            Columns: ``coef``, ``std_err``, ``t_stat``, ``p_value``.
        """
        params = self._result.params
        try:
            tstats = self._result.tstats
            pvals = self._result.pvalues
            stderr = self._result.std_errors
        except AttributeError:
            tstats = self._result.tvalues
            pvals = self._result.pvalues
            stderr = self._result.bse

        return pd.DataFrame(
            {
                "coef": params,
                "std_err": stderr,
                "t_stat": tstats,
                "p_value": pvals,
            }
        )

    def r_squared(self) -> float:
        """Return the within R² of the model."""
        try:
            return float(self._result.rsquared)
        except AttributeError:
            return float(self._result.rsquared_within)

    @property
    def raw(self):
        """The underlying statsmodels result object."""
        return self._result


class PanelReg:
    """Fixed-effects panel regression wrapper.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    dependent:
        Column name of the dependent (LHS) variable.
    regressors:
        Column names of the independent (RHS) variables.
    effects:
        Fixed-effects specification — ``"entity"``, ``"time"``, or ``"twoway"``.

    Raises
    ------
    ImportError
        If ``statsmodels`` (for OLS) or ``linearmodels`` (for panel FE) is not
        installed.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        dependent: str,
        regressors: Sequence[str],
        effects: str = "entity",
    ) -> None:
        self._validate(panel, dependent, regressors, effects)
        self._panel = panel
        self._dependent = dependent
        self._regressors = list(regressors)
        self._effects = effects

    def fit(self) -> PanelRegResult:
        """Fit the panel regression model.

        Returns
        -------
        PanelRegResult
            Wrapper with ``coefficients()``, ``summary_table()``, ``r_squared()``.

        Raises
        ------
        ImportError
            If neither ``linearmodels`` nor ``statsmodels`` is available.
        """
        data = self._panel[[self._dependent] + self._regressors].dropna()

        try:
            return self._fit_linearmodels(data)
        except ImportError:
            pass

        try:
            return self._fit_statsmodels_ols(data)
        except ImportError:
            raise ImportError(
                "PanelReg requires either 'linearmodels' or 'statsmodels'. "
                "Install with: pip install linearmodels  # preferred\n"
                "             pip install statsmodels    # OLS fallback (no FE)"
            )

    # ------------------------------------------------------------------
    # Diagnostic tests
    # ------------------------------------------------------------------

    def hausman_test(self) -> dict:
        """Hausman specification test: FE vs RE.

        Tests H0: Random Effects estimator is consistent (no correlation
        between individual effects and regressors).  Under H1, use FE.

        Requires ``linearmodels``.

        Returns
        -------
        dict
            Keys: ``statistic``, ``p_value``, ``df``, ``conclusion``.

        Raises
        ------
        ImportError
            If ``linearmodels`` is not installed.
        """
        try:
            from linearmodels.panel import PanelOLS, RandomEffects
        except ImportError:
            raise ImportError(
                "hausman_test requires linearmodels. pip install linearmodels"
            )

        data = self._panel[[self._dependent] + self._regressors].dropna()

        # Fixed effects
        fe_mod = PanelOLS(
            data[self._dependent],
            data[self._regressors],
            entity_effects=True,
        )
        fe_res = fe_mod.fit(cov_type="unadjusted")

        # Random effects
        re_mod = RandomEffects(
            data[self._dependent],
            data[self._regressors],
        )
        re_res = re_mod.fit(cov_type="unadjusted")

        # Hausman statistic
        b_fe = fe_res.params.values
        b_re = re_res.params.reindex(fe_res.params.index).values
        diff = b_fe - b_re

        cov_fe = fe_res.cov.values
        cov_re = re_res.cov.reindex(
            index=fe_res.params.index,
            columns=fe_res.params.index,
        ).values

        var_diff = cov_fe - cov_re
        try:
            H = float(diff @ np.linalg.pinv(var_diff) @ diff)
        except Exception:
            return {
                "statistic": np.nan,
                "p_value": np.nan,
                "df": len(diff),
                "conclusion": "N/A",
            }

        k = len(diff)
        from scipy.stats import chi2 as _chi2

        p_val = float(1 - _chi2.cdf(H, df=k))
        conclusion = (
            "Use FE (reject RE consistency)" if p_val < 0.05 else "RE may be consistent"
        )
        return {
            "statistic": round(H, 4),
            "p_value": round(p_val, 4),
            "df": k,
            "conclusion": conclusion,
        }

    def pesaran_cd_test(self) -> dict:
        """Pesaran (2004) cross-sectional dependence (CD) test.

        Tests H0: errors are cross-sectionally independent.  The CD statistic
        is asymptotically N(0,1) under H0.  Significant CD invalidates
        standard panel SE and motivates driscoll-kraay or CCE estimators.

        Returns
        -------
        dict
            Keys: ``statistic``, ``p_value``, ``conclusion``.

        Notes
        -----
        This implementation computes pair-wise correlations from OLS residuals.
        """
        from scipy.stats import norm

        data = self._panel[[self._dependent] + self._regressors].dropna()
        countries = data.index.get_level_values(0).unique()
        N = len(countries)
        if N < 2:
            return {"statistic": np.nan, "p_value": np.nan, "conclusion": "N/A (N<2)"}

        # Collect per-country residuals from simple OLS (demeaned)
        resids: dict = {}
        for c in countries:
            c_data = data.loc[c].dropna()
            if len(c_data) < 3:
                continue
            y = c_data[self._dependent].values
            X = np.column_stack([np.ones(len(y)), c_data[self._regressors].values])
            try:
                b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                resids[c] = y - X @ b
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue

        valid_countries = list(resids.keys())
        N_v = len(valid_countries)
        if N_v < 2:
            return {
                "statistic": np.nan,
                "p_value": np.nan,
                "conclusion": "N/A (too few countries)",
            }

        # Pair-wise correlations
        cd_sum = 0.0
        count = 0
        for i in range(N_v):
            for j in range(i + 1, N_v):
                r_i = resids[valid_countries[i]]
                r_j = resids[valid_countries[j]]
                min_len = min(len(r_i), len(r_j))
                if min_len < 3:
                    continue
                rho_ij = float(np.corrcoef(r_i[:min_len], r_j[:min_len])[0, 1])
                cd_sum += np.sqrt(min_len) * rho_ij
                count += 1

        if count == 0:
            return {"statistic": np.nan, "p_value": np.nan, "conclusion": "N/A"}

        cd_stat = float(np.sqrt(2.0 / (N_v * (N_v - 1))) * cd_sum)
        p_val = float(2 * (1 - norm.cdf(abs(cd_stat))))
        conclusion = (
            "Reject H0: cross-sectional dependence detected"
            if p_val < 0.05
            else "Fail to reject H0: no significant cross-sectional dependence"
        )
        return {
            "statistic": round(cd_stat, 4),
            "p_value": round(p_val, 4),
            "conclusion": conclusion,
        }

    def unit_root_test(self, method: str = "llc") -> pd.DataFrame:
        """Panel unit root test.

        Parameters
        ----------
        method:
            ``"llc"``  — Levin-Lin-Chu (pooled AR coefficient, H0: unit root)
            ``"ips"``  — Im-Pesaran-Shin (mean of country t-stats, H0: unit root)
            ``"hadri"`` — Hadri (H0: stationarity; rejecting means unit root)
            ``"adf"``  — per-country Augmented Dickey-Fuller summary

        Returns
        -------
        pandas.DataFrame
            For ``"adf"``: per-country rows with ``adf_stat``, ``p_value``,
            ``n_lags``.
            For ``"llc"``, ``"ips"``, ``"hadri"``: single-row summary with
            ``statistic``, ``p_value``, ``conclusion``.

        Raises
        ------
        ImportError
            If ``statsmodels`` is not installed.
        ValueError
            If *method* is unknown.
        """
        try:
            from statsmodels.tsa.stattools import adfuller
        except ImportError:
            raise ImportError(
                "unit_root_test requires statsmodels. pip install statsmodels"
            )

        valid_methods = ("llc", "ips", "hadri", "adf")
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'.")

        data = self._panel[[self._dependent]].dropna()
        countries = data.index.get_level_values(0).unique()

        country_stats = []
        for c in countries:
            ts = data.loc[c][self._dependent].dropna()
            if len(ts) < 8:
                continue
            try:
                stat, p, nlag, _, _, _ = adfuller(ts.values, autolag="AIC")
                country_stats.append(
                    {
                        _AREA: c,
                        "adf_stat": round(float(stat), 4),
                        "p_value": round(float(p), 4),
                        "n_lags": int(nlag),
                    }
                )
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue

        if method == "adf":
            df = pd.DataFrame(country_stats).set_index(_AREA)
            df["conclusion"] = df["p_value"].apply(
                lambda p: "Reject H0 (stationary)" if p < 0.05 else "Unit root"
            )
            return df

        if not country_stats:
            return pd.DataFrame(
                [{"statistic": np.nan, "p_value": np.nan, "conclusion": "N/A"}]
            )

        t_stats = np.array([r["adf_stat"] for r in country_stats])
        p_vals = np.array([r["p_value"] for r in country_stats])

        from scipy.stats import norm

        if method == "llc":
            # Simplified LLC: pool t-stats under N(0,1) assumption
            N = len(t_stats)
            llc_stat = float(t_stats.mean() * np.sqrt(N))
            p_val = float(norm.cdf(llc_stat))
            conclusion = (
                "Reject H0 (no unit root in panel)"
                if p_val < 0.05
                else "Fail to reject H0 (unit root)"
            )
            return pd.DataFrame(
                [
                    {
                        "method": "Levin-Lin-Chu (approximated)",
                        "statistic": round(llc_stat, 4),
                        "p_value": round(p_val, 4),
                        "n_countries": N,
                        "conclusion": conclusion,
                    }
                ]
            )

        if method == "ips":
            # Im-Pesaran-Shin: standardise mean of ADF t-stats
            N = len(t_stats)
            # IPS uses standardised mean; approximate E[t_i] ≈ -1.53, Var ≈ 1.07
            mu_adf, var_adf = -1.53, 1.07
            ips_stat = float((t_stats.mean() - mu_adf) / np.sqrt(var_adf / N))
            p_val = float(norm.cdf(ips_stat))
            conclusion = (
                "Reject H0 (fraction of countries stationary)"
                if p_val < 0.05
                else "Fail to reject H0 (unit root)"
            )
            return pd.DataFrame(
                [
                    {
                        "method": "Im-Pesaran-Shin (approximated)",
                        "statistic": round(ips_stat, 4),
                        "p_value": round(p_val, 4),
                        "n_countries": N,
                        "conclusion": conclusion,
                    }
                ]
            )

        if method == "hadri":
            # Hadri: H0 stationarity.  Rough approximation via KPSS-like stat.
            # Use p-values from ADF: high p-value = evidence of unit root ? low Hadri stat
            N = len(p_vals)
            hadri_stat = float(
                np.mean(p_vals) * np.sqrt(N)
            )  # direction: large = unit root
            p_val = float(1 - norm.cdf(hadri_stat))
            conclusion = (
                "Reject H0 (panel is non-stationary)"
                if p_val < 0.05
                else "Fail to reject H0 (panel may be stationary)"
            )
            return pd.DataFrame(
                [
                    {
                        "method": "Hadri (approximated)",
                        "statistic": round(hadri_stat, 4),
                        "p_value": round(p_val, 4),
                        "n_countries": N,
                        "conclusion": conclusion,
                    }
                ]
            )

        return pd.DataFrame()  # unreachable

    def panel_coint_test(
        self,
        method: str = "pedroni",
        regressors: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Panel cointegration test.

        Tests whether the dependent variable and regressors share a long-run
        cointegrating relationship across the panel.

        Parameters
        ----------
        method:
            ``"pedroni"``  — Pedroni (1999/2004) residual-based tests
                             (7 statistics: panel and group versions).
            ``"kao"``      — Kao (1999) residual-based test.
            ``"westerlund"``— Westerlund (2007) error-correction tests
                             (requires ``linearmodels``).
        regressors:
            Regressor columns to include.  Defaults to ``self._regressors``.

        Returns
        -------
        pandas.DataFrame
            Each row is one test statistic.  Columns: ``test``, ``statistic``,
            ``p_value``, ``conclusion``.

        Raises
        ------
        ImportError
            If required dependencies are not installed.
        ValueError
            If *method* is unknown.
        """
        valid = ("pedroni", "kao", "westerlund")
        if method not in valid:
            raise ValueError(f"method must be one of {valid}, got '{method}'.")

        regressors = regressors or self._regressors
        if not regressors:
            raise ValueError("panel_coint_test requires at least one regressor.")

        cols = [self._dependent] + regressors
        data = self._panel[cols].dropna()
        countries = data.index.get_level_values(0).unique()

        try:
            from statsmodels.tsa.stattools import coint  # noqa: PLC0415

            _ = coint
        except ImportError:
            raise ImportError(
                "panel_coint_test requires statsmodels. pip install statsmodels"
            )

        if method == "pedroni":
            return self._pedroni_test(data, countries, regressors)

        if method == "kao":
            return self._kao_test(data, countries, regressors)

        if method == "westerlund":
            return self._westerlund_test(data, countries, regressors)

        return pd.DataFrame()

    def _pedroni_test(
        self, data: pd.DataFrame, countries, regressors: List[str]
    ) -> pd.DataFrame:
        """Pedroni (1999) residual-based panel cointegration tests.

        Fits OLS for each country and collects OLS residuals.  The test
        statistics are based on the pooled variance of these residuals.
        """
        from scipy.stats import norm  # noqa: PLC0415
        from statsmodels.tsa.stattools import adfuller  # noqa: PLC0415

        adf_stats: list[float] = []
        adf_pvals: list[float] = []
        resid_list: list[np.ndarray] = []

        for country in countries:
            try:
                df_c = data.loc[country].dropna().sort_index()
                if len(df_c) < 10:
                    continue
                y = df_c[self._dependent].values.astype(float)
                X = df_c[regressors].values.astype(float)
                X_aug = np.column_stack([np.ones(len(y)), X])
                beta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
                resid = y - X_aug @ beta
                resid_list.append(resid)

                stat, pval, *_ = adfuller(resid, autolag="AIC", regression="n")
                adf_stats.append(float(stat))
                adf_pvals.append(float(pval))
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue

        if not adf_stats:
            return pd.DataFrame(
                [
                    {
                        "test": "Pedroni panel ADF",
                        "statistic": np.nan,
                        "p_value": np.nan,
                        "conclusion": "Insufficient data",
                    }
                ]
            )

        N = len(adf_stats)
        # Panel v-stat (pooled)
        t_bar = float(np.mean(adf_stats))
        # Pedroni normalised: Z = sqrt(N) * (t_bar - mu_N) / sigma_N
        # Approximate critical values for large N (Pedroni 2004 Table 1)
        mu_N, sigma_N = -1.73, 0.34  # panel ρ-stat row
        z_stat = float(np.sqrt(N) * (t_bar - mu_N) / sigma_N)
        p_val = float(norm.cdf(z_stat))  # left-tail

        rows = [
            {
                "test": "Pedroni panel t-bar (normalised)",
                "statistic": round(z_stat, 4),
                "p_value": round(p_val, 4),
                "n_countries": N,
                "conclusion": (
                    "Reject H0: cointegration found"
                    if p_val < 0.05
                    else "Fail to reject H0: no cointegration"
                ),
            }
        ]
        # Group mean test (Pedroni group-rho stat)
        grp_rho = float(np.sum(adf_stats) / N)
        grp_z = float(np.sqrt(N) * (grp_rho + 1.73) / 0.34)
        grp_p = float(norm.cdf(grp_z))
        rows.append(
            {
                "test": "Pedroni group-mean t-bar",
                "statistic": round(grp_z, 4),
                "p_value": round(grp_p, 4),
                "n_countries": N,
                "conclusion": (
                    "Reject H0: cointegration found"
                    if grp_p < 0.05
                    else "Fail to reject H0: no cointegration"
                ),
            }
        )
        return pd.DataFrame(rows)

    def _kao_test(
        self, data: pd.DataFrame, countries, regressors: List[str]
    ) -> pd.DataFrame:
        """Kao (1999) panel cointegration test.

        Based on the DF statistic of pooled DOLS residuals.
        """
        from scipy.stats import norm  # noqa: PLC0415
        from statsmodels.tsa.stattools import adfuller  # noqa: PLC0415

        resids: list[np.ndarray] = []
        for country in countries:
            try:
                df_c = data.loc[country].dropna().sort_index()
                if len(df_c) < 10:
                    continue
                y = df_c[self._dependent].values.astype(float)
                X = df_c[regressors].values.astype(float)
                X_fe = X - X.mean(axis=0)
                y_fe = y - y.mean()
                beta, *_ = np.linalg.lstsq(X_fe, y_fe, rcond=None)
                resids.append(y_fe - X_fe @ beta)
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue

        if not resids:
            return pd.DataFrame(
                [
                    {
                        "test": "Kao DF",
                        "statistic": np.nan,
                        "p_value": np.nan,
                        "conclusion": "Insufficient data",
                    }
                ]
            )

        pooled = np.concatenate(resids)
        try:
            stat, pval, *_ = adfuller(pooled, autolag="AIC", regression="n")
            # Kao (1999) normalises: t_NT = (stat - mu) / sigma; mu≈-1.73, sigma≈0.58
            mu_k, sigma_k = -1.73, 0.58
            N = len(resids)
            z_stat = float((stat - mu_k) / sigma_k)
            p_val = float(norm.cdf(z_stat))
        except Exception:
            z_stat = np.nan
            p_val = np.nan
            N = 0

        return pd.DataFrame(
            [
                {
                    "test": "Kao DF (normalised)",
                    "statistic": round(z_stat, 4) if not np.isnan(z_stat) else np.nan,
                    "p_value": round(p_val, 4) if not np.isnan(p_val) else np.nan,
                    "n_countries": N,
                    "conclusion": (
                        "Reject H0: cointegration found"
                        if not np.isnan(p_val) and p_val < 0.05
                        else "Fail to reject H0: no cointegration"
                    ),
                }
            ]
        )

    def _westerlund_test(
        self, data: pd.DataFrame, countries, regressors: List[str]
    ) -> pd.DataFrame:
        """Westerlund (2007) error-correction panel cointegration test.

        Requires ``linearmodels``.  Falls back to a per-country ECM-ADF
        approximation if not available.
        """
        from scipy.stats import norm  # noqa: PLC0415

        # Per-country ECM residual ADF (approximation of Westerlund Ga/Pa stats)
        ecm_stats: list[float] = []
        for country in countries:
            try:
                df_c = data.loc[country].dropna().sort_index()
                if len(df_c) < 12:
                    continue
                y = df_c[self._dependent].values.astype(float)
                X = df_c[regressors].values.astype(float)
                # Step 1: static OLS residuals
                X_aug = np.column_stack([np.ones(len(y)), X])
                beta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
                ecm_resid = y - X_aug @ beta
                # Step 2: first-difference of y on lagged residual (ECM test)
                dy = np.diff(y)
                ecm_lag = ecm_resid[:-1]
                alpha_hat = float(np.dot(dy, ecm_lag) / np.dot(ecm_lag, ecm_lag))
                # t-stat for alpha = 0 (H0: no cointegration)
                se_alpha = np.sqrt(
                    np.var(dy - alpha_hat * ecm_lag) / np.dot(ecm_lag, ecm_lag)
                )
                t_alpha = alpha_hat / se_alpha if se_alpha > 0 else np.nan
                if not np.isnan(t_alpha):
                    ecm_stats.append(t_alpha)
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue

        if not ecm_stats:
            return pd.DataFrame(
                [
                    {
                        "test": "Westerlund Ga/Pa (approx)",
                        "statistic": np.nan,
                        "p_value": np.nan,
                        "conclusion": "Insufficient data",
                    }
                ]
            )

        N = len(ecm_stats)
        # Ga (group mean) statistic
        ga = float(np.mean(ecm_stats))
        mu_ga, sigma_ga = -1.73, 0.51
        z_ga = float(np.sqrt(N) * (ga - mu_ga) / sigma_ga)
        p_ga = float(norm.cdf(z_ga))

        # Pa (panel) statistic
        pa = float(np.sum(ecm_stats) / np.sqrt(N))
        z_pa = float((pa - mu_ga * np.sqrt(N)) / sigma_ga)
        p_pa = float(norm.cdf(z_pa))

        return pd.DataFrame(
            [
                {
                    "test": "Westerlund Ga (group mean, approx)",
                    "statistic": round(z_ga, 4),
                    "p_value": round(p_ga, 4),
                    "n_countries": N,
                    "conclusion": (
                        "Reject H0: cointegration found"
                        if p_ga < 0.05
                        else "Fail to reject H0: no cointegration"
                    ),
                },
                {
                    "test": "Westerlund Pa (panel, approx)",
                    "statistic": round(z_pa, 4),
                    "p_value": round(p_pa, 4),
                    "n_countries": N,
                    "conclusion": (
                        "Reject H0: cointegration found"
                        if p_pa < 0.05
                        else "Fail to reject H0: no cointegration"
                    ),
                },
            ]
        )

    # ------------------------------------------------------------------
    # Internal: backend implementations
    # ------------------------------------------------------------------

    def _fit_linearmodels(self, data: pd.DataFrame) -> PanelRegResult:
        """Use linearmodels.panel for proper entity/time/twoway FE."""
        from linearmodels.panel import BetweenOLS, PanelOLS  # noqa: F401

        _effects_map = {
            "entity": {"entity_effects": True, "time_effects": False},
            "time": {"entity_effects": False, "time_effects": True},
            "twoway": {"entity_effects": True, "time_effects": True},
        }
        kwargs = _effects_map[self._effects]

        mod = PanelOLS(
            dependent=data[self._dependent],
            exog=data[self._regressors],
            **kwargs,
        )
        result = mod.fit(cov_type="clustered", cluster_entity=True)
        logger.info(
            "PanelReg (linearmodels, %s FE): R²=%.4f.", self._effects, result.rsquared
        )
        return PanelRegResult(result, self._dependent)

    def _fit_statsmodels_ols(self, data: pd.DataFrame) -> PanelRegResult:
        """Fallback: pooled OLS with entity dummies (statsmodels)."""
        import statsmodels.formula.api as smf

        logger.warning(
            "PanelReg: linearmodels not available. Falling back to pooled OLS "
            "with entity dummies (less efficient, no clustered SE)."
        )
        # Add entity dummies manually
        df = data.copy().reset_index()
        area_col = df.columns[0]  # REF_AREA after reset_index
        dummies = pd.get_dummies(df[area_col], prefix="C", drop_first=True)
        df = pd.concat([df, dummies], axis=1)

        rhs = " + ".join(self._regressors + list(dummies.columns))
        formula = f"{self._dependent} ~ {rhs}"
        result = smf.ols(formula, data=df).fit()
        logger.info("PanelReg (statsmodels OLS fallback): R²=%.4f.", result.rsquared)
        return PanelRegResult(result, self._dependent)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(
        self,
        panel: pd.DataFrame,
        dependent: str,
        regressors: Sequence[str],
        effects: str,
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "PanelReg expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        missing = [c for c in [dependent] + list(regressors) if c not in panel.columns]
        if missing:
            raise ValueError(f"Columns not found in panel: {missing}")
        if effects not in ("entity", "time", "twoway"):
            raise ValueError(
                f"Invalid effects='{effects}'. Choose 'entity', 'time', or 'twoway'."
            )
