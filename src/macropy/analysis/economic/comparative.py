"""ComparativeAnalysis — country-vs-group gap analysis and rankings over time.

Answers three practical questions:

1. **Gap analysis** — How far is a country from its group mean/median at each
   year?  (e.g. "How much does Germany's debt-to-GDP deviate from the G7 median?")

2. **Rankings** — How does each country rank within its group over time?

3. **Convergence** — Is the cross-group dispersion of an indicator narrowing
   or widening?  (σ-convergence: declining standard deviation over time.)

Example
-------
>>> from macropy.analysis.economic.comparative.comparative import ComparativeAnalysis
>>>
>>> ca = ComparativeAnalysis(store.full())
>>> gap = ca.gap(country="DE", group="G7", indicator="GGXWDG_NGDP")
>>> rankings = ca.rank_over_time(group="G7", indicator="NGDP_RPCH")
>>> convergence = ca.sigma_convergence(group="ADVANCED", indicator="NGDP_RPCH")
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as t_dist  # type: ignore

from macropy.config.data.config_groups import (
    COUNTRY_GROUPS,
    GROUP_ALIASES,
)
from macropy.config.analysis.config_schema import PANEL_SCHEMA
from macropy.config.data.config_group_helpers import resolve_areas

__all__ = ["ComparativeAnalysis"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]
_DECIMAL = int(PANEL_SCHEMA["decimal_places"])


class ComparativeAnalysis:
    """Country-vs-group comparison tools.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    """

    def __init__(self, panel: pd.DataFrame) -> None:
        self._validate(panel)
        self._panel = panel

    # ------------------------------------------------------------------
    # Gap analysis
    # ------------------------------------------------------------------

    def gap(
        self,
        country: str,
        group: Union[str, List[str]],
        indicator: str,
        benchmark: str = "median",
    ) -> pd.DataFrame:
        """Compute the gap between a country and its group benchmark.

        Parameters
        ----------
        country:
            REF_AREA code of the focal country.
        group:
            Group name (from :data:`COUNTRY_GROUPS`) or list of REF_AREA
            codes to form the comparison group.  The focal *country* is
            included in the group for the benchmark calculation.
        indicator:
            CONCEPT column to analyse.
        benchmark:
            Aggregation to use for the group reference — ``"mean"`` or
            ``"median"``.

        Returns
        -------
        pandas.DataFrame
            Index: TIME_PERIOD.  Columns: ``country``, ``group_benchmark``,
            ``gap`` (country − benchmark).
        """
        members = self._resolve_group(group)
        if country not in members:
            members = [country] + members

        series_country = self._series(country, indicator)
        group_data = self._group_data(members, indicator)

        if benchmark == "median":
            ref = group_data.median(axis=1)
        elif benchmark == "mean":
            ref = group_data.mean(axis=1)
        else:
            raise ValueError(
                f"'benchmark' must be 'mean' or 'median', got '{benchmark}'."
            )

        gap = (series_country - ref).round(_DECIMAL)
        result = pd.DataFrame(
            {
                "country": series_country.round(_DECIMAL),
                "group_benchmark": ref.round(_DECIMAL),
                "gap": gap,
            }
        )
        result.index.name = _TIME
        return result

    # ------------------------------------------------------------------
    # Rankings
    # ------------------------------------------------------------------

    def rank_over_time(
        self,
        group: Union[str, List[str]],
        indicator: str,
        ascending: bool = False,
    ) -> pd.DataFrame:
        """Rank countries within a group over time for a given indicator.

        Parameters
        ----------
        group:
            Group name or list of REF_AREA codes.
        indicator:
            CONCEPT column to rank by.
        ascending:
            When ``False`` (default) rank 1 = highest value.

        Returns
        -------
        pandas.DataFrame
            Rows = TIME_PERIOD, columns = REF_AREA, values = rank (integer).
        """
        members = self._resolve_group(group)
        data = self._group_data(members, indicator)
        ranked = data.rank(axis=1, ascending=ascending, method="min").astype("Int64")
        ranked.index.name = _TIME
        return ranked

    # ------------------------------------------------------------------
    # Convergence
    # ------------------------------------------------------------------

    def sigma_convergence(
        self,
        group: Union[str, List[str]],
        indicator: str,
    ) -> pd.DataFrame:
        """σ-convergence: cross-sectional standard deviation over time.

        A declining σ (std) indicates countries are converging on the
        indicator; rising σ indicates divergence.

        Parameters
        ----------
        group:
            Group name or list of REF_AREA codes.
        indicator:
            CONCEPT column to measure.

        Returns
        -------
        pandas.DataFrame
            Index: TIME_PERIOD.  Columns: ``std``, ``mean``, ``cv``
            (coefficient of variation = std/mean).
        """
        members = self._resolve_group(group)
        data = self._group_data(members, indicator)

        result = pd.DataFrame(
            {
                "std": data.std(axis=1).round(_DECIMAL),
                "mean": data.mean(axis=1).round(_DECIMAL),
            }
        )
        _cv = result["std"] / result["mean"].abs()
        result["cv"] = _cv.where(result["mean"].abs() > 1e-6).round(_DECIMAL + 2)
        result.index.name = _TIME
        return result

    # ------------------------------------------------------------------
    # Group descriptive stats
    # ------------------------------------------------------------------

    def beta_convergence(
        self,
        group: Union[str, List[str]],
        indicator: str,
        initial_year: Optional[int] = None,
        final_year: Optional[int] = None,
    ) -> dict:
        """β-convergence (Barro-Sala-i-Martin) regression.

        Tests whether countries with lower initial levels of *indicator*
        grow faster — a necessary condition for absolute convergence.

        Estimates OLS:
            avg_growth_i = α + β * ln(initial_level_i) + ε_i

        where β < 0 indicates convergence.  Derives the convergence speed
        δ = −ln(1 + β) / T and half-life = ln(2) / δ.

        Parameters
        ----------
        group:
            Group name or list of REF_AREA codes.
        indicator:
            CONCEPT column (must be positive and in level form).
        initial_year:
            Starting year.  Defaults to the first available year.
        final_year:
            Ending year.  Defaults to the last available year.

        Returns
        -------
        dict
            Keys: ``slope``, ``intercept``, ``t_stat``, ``p_value``,
            ``convergence_speed``, ``half_life``, ``r_squared``,
            ``n_countries``.

        Raises
        ------
        ValueError
            If fewer than 3 countries have data.
        """
        import warnings

        members = self._resolve_group(group)
        data = self._group_data(members, indicator)  # rows=years, cols=countries

        years = data.index.tolist()
        t0 = initial_year if initial_year is not None else int(years[0])
        t1 = final_year if final_year is not None else int(years[-1])
        T = t1 - t0 or 1

        # Extract initial level and average annual growth rate
        level0 = data.loc[t0].dropna()
        level1 = data.loc[t1].dropna() if t1 in data.index else pd.Series(dtype=float)
        common = level0.index.intersection(level1.index)
        level0, level1 = level0[common], level1[common]
        # Remove non-positive values (log undefined)
        pos_mask = (level0 > 0) & (level1 > 0)
        level0, level1 = level0[pos_mask], level1[pos_mask]

        if len(level0) < 3:
            raise ValueError(
                f"beta_convergence: need ≥3 countries with data at year {t0} and {t1}; "
                f"got {len(level0)}."
            )

        ln_y0 = np.log(level0.values)
        avg_growth = (np.log(level1.values) - np.log(level0.values)) / T

        # OLS
        X = np.column_stack([np.ones(len(ln_y0)), ln_y0])
        try:
            result = np.linalg.lstsq(X, avg_growth, rcond=None)
            coefs = result[0]
        except np.linalg.LinAlgError:
            raise ValueError("beta_convergence: OLS failed (singular X).")

        alpha_hat, beta_hat = float(coefs[0]), float(coefs[1])
        resid = avg_growth - X @ coefs
        rss = float(resid @ resid)
        tss = float(((avg_growth - avg_growth.mean()) ** 2).sum())
        r2 = float(1 - rss / tss) if tss > 0 else 0.0
        n = len(ln_y0)
        # SE via OLS formula
        s2 = rss / max(n - 2, 1)
        XtX_inv = np.linalg.pinv(X.T @ X)
        se_beta = float(np.sqrt(s2 * XtX_inv[1, 1]))
        t_stat = float(beta_hat / se_beta) if se_beta > 0 else np.nan
        p_value = (
            float(2 * (1 - t_dist.cdf(abs(t_stat), df=n - 2)))
            if not np.isnan(t_stat)
            else np.nan
        )

        # Convergence speed and half-life
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            conv_speed = (
                float(-np.log(1 + beta_hat * T) / T)
                if (1 + beta_hat * T) > 0
                else np.nan
            )
        half_life = (
            float(np.log(2) / conv_speed)
            if (not np.isnan(conv_speed) and conv_speed > 0)
            else np.nan
        )

        return {
            "slope": round(beta_hat, 6),
            "intercept": round(alpha_hat, 6),
            "t_stat": round(t_stat, 4) if not np.isnan(t_stat) else np.nan,
            "p_value": round(p_value, 4) if not np.isnan(p_value) else np.nan,
            "convergence_speed": (
                round(conv_speed, 6) if not np.isnan(conv_speed) else np.nan
            ),
            "half_life": round(half_life, 2) if not np.isnan(half_life) else np.nan,
            "r_squared": round(r2, 4),
            "n_countries": n,
        }

    def phillips_sul_test(
        self,
        group: Union[str, List[str]],
        indicator: str,
        trim: float = 0.3,
    ) -> dict:
        """Phillips-Sul (2007) log-t convergence test.

        Regresses the cross-sectional relative transition parameter on log(t)
        to test the null of panel convergence.  The test statistic follows a
        standard normal under H₀.

        Procedure:
        1. Compute relative transition path: h_it = X_it / (N⁻¹ ∑_i X_it)
        2. Compute H_t = N⁻¹ ∑_i (h_it − 1)²  (cross-sectional variance)
        3. Regress: log(H_1/H_t) − 2*log(log(t)) on log(t), t = [rT], …, T
        4. t-statistic for slope < −1.65 rejects H₀ (no convergence)

        Parameters
        ----------
        group:
            Group name or list of REF_AREA codes.
        indicator:
            CONCEPT column.
        trim:
            Fraction of sample trimmed from the start (Phillips-Sul default 0.3).

        Returns
        -------
        dict
            Keys: ``t_stat``, ``p_value``, ``conclusion``.

        Raises
        ------
        ValueError
            If fewer than 4 countries or 10 time periods are available.
        """
        members = self._resolve_group(group)
        data = (
            self._group_data(members, indicator)
            .dropna(how="all", axis=0)
            .dropna(how="all", axis=1)
        )

        N, T_full = data.shape[1], data.shape[0]
        if N < 4:
            raise ValueError(f"phillips_sul_test: need ≥4 countries, got {N}.")
        if T_full < 10:
            raise ValueError(f"phillips_sul_test: need ≥10 time periods, got {T_full}.")

        # Relative transition
        cross_mean = data.mean(axis=1)  # (T,)
        h = data.div(cross_mean, axis=0)  # (T, N)
        H = ((h - 1) ** 2).mean(axis=1)  # (T,)

        # Trim
        start = max(1, int(np.ceil(trim * T_full)))
        H_trimmed = H.iloc[start:].values.astype(float)
        T_trim = len(H_trimmed)
        if T_trim < 4:
            raise ValueError("phillips_sul_test: trimmed sample too short.")

        H1 = float(H.iloc[0]) if float(H.iloc[0]) > 0 else float(H.iloc[start])
        H1 = max(H1, 1e-12)

        # Dependent variable: log(H1/H_t) - 2*log(log(t+start))
        t_idx = np.arange(1, T_trim + 1, dtype=float) + start
        dep = np.log(H1 / np.clip(H_trimmed, 1e-12, None)) - 2.0 * np.log(np.log(t_idx))
        log_t = np.log(t_idx)

        # OLS regression
        X = np.column_stack([np.ones(T_trim), log_t])
        try:
            coefs, _, _, _ = np.linalg.lstsq(X, dep, rcond=None)
        except np.linalg.LinAlgError:
            return {"t_stat": np.nan, "p_value": np.nan, "conclusion": "OLS failed"}
        b_hat = coefs[1]
        resid = dep - X @ coefs
        rss = float(resid @ resid)
        s2 = rss / max(T_trim - 2, 1)
        XtX_inv = np.linalg.pinv(X.T @ X)
        se_b = float(np.sqrt(s2 * XtX_inv[1, 1]))
        t_stat = float(b_hat / se_b) if se_b > 0 else np.nan

        p_value = float(norm.cdf(t_stat))  # one-tailed (H₀: convergence)
        conclusion = (
            "Reject H₀ (no convergence)"
            if t_stat < -1.645
            else "Fail to reject H₀ (convergence not rejected)"
        )
        return {
            "t_stat": round(t_stat, 4) if not np.isnan(t_stat) else np.nan,
            "p_value": round(p_value, 4) if not np.isnan(p_value) else np.nan,
            "conclusion": conclusion,
        }

    def club_classify(
        self,
        group: Union[str, List[str]],
        indicator: str,
        n_clubs: Optional[int] = None,
    ) -> pd.Series:
        """Assign countries to convergence clubs (Phillips-Sul 2007 club algorithm).

        Iteratively applies the log-t test to declining subsets of countries
        to identify convergence clubs.

        Parameters
        ----------
        group:
            Group name or list of REF_AREA codes.
        indicator:
            CONCEPT column.
        n_clubs:
            Maximum number of clubs to detect.  ``None`` = no limit.

        Returns
        -------
        pandas.Series
            Index: REF_AREA.  Values: integer club id (1-indexed).
            Countries that do not converge with any club are assigned id 0.
        """
        members = self._resolve_group(group)
        data = (
            self._group_data(members, indicator)
            .dropna(how="all", axis=0)
            .dropna(how="all", axis=1)
        )
        countries = data.columns.tolist()
        unassigned = list(countries)
        club_id = {c: 0 for c in countries}
        club_num = 1

        while len(unassigned) >= 2 and (n_clubs is None or club_num <= n_clubs):
            # Sort countries by last-period level (descending) as initial club
            last_vals = data[unassigned].iloc[-1].sort_values(ascending=False)
            # Iteratively add countries that pass the log-t test
            current_club: List[str] = []
            for c in last_vals.index:
                trial = current_club + [c]
                if len(trial) < 2:
                    current_club = trial
                    continue
                try:
                    res = self.phillips_sul_test(trial, indicator)
                    if res["t_stat"] > -1.645:
                        current_club = trial
                except (ArithmeticError, KeyError, TypeError, ValueError):
                    pass
            if len(current_club) >= 2:
                for c in current_club:
                    club_id[c] = club_num
                unassigned = [c for c in unassigned if c not in current_club]
                club_num += 1
            else:
                break  # No more clubs can be formed

        return pd.Series(club_id, name="club").rename_axis(_AREA).sort_index()

    def group_stats(
        self,
        group: Union[str, List[str]],
        indicator: str,
        year: Optional[int] = None,
    ) -> pd.DataFrame:
        """Descriptive statistics for a group, optionally at a single year.

        Parameters
        ----------
        group:
            Group name or list of REF_AREA codes.
        indicator:
            CONCEPT column.
        year:
            When provided, returns stats for that single year.  Otherwise
            returns stats pooled over all years.

        Returns
        -------
        pandas.DataFrame
            Standard describe() output.
        """
        members = self._resolve_group(group)
        if year is not None:
            data = self._group_data(members, indicator).loc[year]
        else:
            data = self._group_data(members, indicator).stack()
        return data.describe().to_frame(name=indicator)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_group(self, group: Union[str, List[str]]) -> List[str]:
        if isinstance(group, str):
            upper = group.strip().upper()
            canonical = GROUP_ALIASES.get(upper, upper)
            if "," not in group and canonical not in COUNTRY_GROUPS:
                raise KeyError(
                    f"Group '{group}' not found. "
                    f"Available: {list(COUNTRY_GROUPS.keys())}"
                )
            members = resolve_areas(group)
        else:
            members = list(group)
        available = self._panel.index.get_level_values(0).unique()
        return [c for c in members if c in available]

    def _series(self, country: str, indicator: str) -> pd.Series:
        return self._panel.loc[country][indicator]

    def _group_data(self, members: List[str], indicator: str) -> pd.DataFrame:
        """Wide DataFrame: index=TIME_PERIOD, columns=REF_AREA."""
        frames = {}
        for c in members:
            try:
                frames[c] = self._panel.loc[c][indicator]
            except KeyError:
                continue
        return pd.DataFrame(frames)

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "ComparativeAnalysis expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
