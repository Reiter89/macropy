"""DerivedIndicators — compute lags, growth rates, HP-filter, and ratios.

All methods accept the canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel
and return a new panel with the derived columns appended.  The original columns
are preserved.  Operations are applied **per country** (groupby REF_AREA) so
that lags and differences never bleed across country boundaries.

Example
-------
>>> from macropy.data import PanelBuilder
>>> from macropy.analysis.transformation import DerivedIndicators
>>> from macropy.data import ImfAnnualFetcher
>>>
>>> tidy = ImfAnnualFetcher().fetch(concepts=["NGDP_RPCH", "PCPIPCH"], ref_areas=["US", "DE"])
>>> panel = PanelBuilder().build(tidy)
>>> di = DerivedIndicators(panel)
>>> enriched = di.add_lags(["NGDP_RPCH"], lags=[1, 2]).add_yoy().add_hp_cycle().build()
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["DerivedIndicators"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


class DerivedIndicators:
    """Fluent builder that enriches a MultiIndex panel with derived columns.

    Uses a fluent interface: chain ``.add_*()`` methods then call ``.build()``
    to retrieve the enriched panel.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel from :class:`~macropy.data.PanelBuilder`.
    """

    def __init__(self, panel: pd.DataFrame) -> None:
        self._validate(panel)
        # Work on a copy so the original panel is never mutated.
        self._panel = panel.copy()

    # ------------------------------------------------------------------
    # Fluent methods — each returns self for chaining
    # ------------------------------------------------------------------

    def add_lags(
        self,
        concepts: Sequence[str],
        lags: Sequence[int] = (1, 2),
    ) -> "DerivedIndicators":
        """Add lagged columns for the specified indicators.

        Column names follow the pattern ``{concept}_lag_{n}``.

        Parameters
        ----------
        concepts:
            Indicator columns to lag.
        lags:
            Lag orders to compute (e.g. ``[1, 2]`` adds lag-1 and lag-2).

        Returns
        -------
        DerivedIndicators
            Self, for chaining.
        """
        for concept in concepts:
            if concept not in self._panel.columns:
                logger.warning("add_lags: '%s' not in panel, skipped.", concept)
                continue
            for n in lags:
                col = f"{concept}_lag_{n}"
                self._panel[col] = self._panel.groupby(level=0)[concept].shift(n)
                logger.debug("add_lags: added '%s'.", col)
        return self

    def add_yoy(
        self,
        concepts: Optional[Sequence[str]] = None,
        suffix: str = "_yoy",
    ) -> "DerivedIndicators":
        """Add year-over-year percentage change columns.

        For indicators that are already growth rates (e.g. ``NGDP_RPCH``) this
        produces a *change in growth rate* (acceleration).  For level variables
        (e.g. ``GGXWDG_NGDP``) it produces a true YoY % change.

        Column names: ``{concept}_yoy``.

        Parameters
        ----------
        concepts:
            Columns to differentiate.  When ``None``, applies to all numeric
            columns that are not already derived (no underscore-separated suffix).
        suffix:
            Suffix appended to the source column name.
        """
        cols = self._target_cols(concepts)
        for concept in cols:
            col = f"{concept}{suffix}"
            self._panel[col] = (
                self._panel.groupby(level=0)[concept]
                .pct_change(fill_method=None)
                .mul(100)
                .round(4)
            )
            logger.debug("add_yoy: added '%s'.", col)
        return self

    def add_diff(
        self,
        concepts: Optional[Sequence[str]] = None,
        periods: int = 1,
        suffix: str = "_diff",
    ) -> "DerivedIndicators":
        """Add first-difference columns (absolute change).

        Column names: ``{concept}_diff``.

        Parameters
        ----------
        concepts:
            Columns to difference.  When ``None``, applies to all base numeric
            columns.
        periods:
            Number of periods to difference over (default 1 = annual change).
        suffix:
            Suffix appended to the source column name.
        """
        cols = self._target_cols(concepts)
        for concept in cols:
            col = f"{concept}{suffix}"
            self._panel[col] = self._panel.groupby(level=0)[concept].diff(periods)
            logger.debug("add_diff: added '%s'.", col)
        return self

    def add_rolling_mean(
        self,
        concepts: Optional[Sequence[str]] = None,
        window: int = 3,
        suffix: str = "_ma{window}",
    ) -> "DerivedIndicators":
        """Add rolling-mean (moving-average) columns.

        Column names: ``{concept}_ma{window}`` (e.g. ``NGDP_RPCH_ma3``).

        Parameters
        ----------
        concepts:
            Columns to smooth.  When ``None``, applies to all base numeric
            columns.
        window:
            Rolling window in years.
        suffix:
            Suffix template (``{window}`` is replaced with the actual window).
        """
        resolved_suffix = suffix.format(window=window)
        cols = self._target_cols(concepts)
        for concept in cols:
            col = f"{concept}{resolved_suffix}"
            self._panel[col] = self._panel.groupby(level=0)[concept].transform(
                lambda s: s.rolling(window, min_periods=1).mean()
            )
            logger.debug("add_rolling_mean: added '%s'.", col)
        return self

    def add_zscore(
        self,
        concepts: Optional[Sequence[str]] = None,
        across: str = "time",
        suffix: str = "_z",
    ) -> "DerivedIndicators":
        """Add z-score normalised columns.

        Parameters
        ----------
        concepts:
            Columns to normalise.  When ``None``, applies to all base numeric
            columns.
        across:
            - ``"time"``  — z-score each country's own time series (removes
              country-level mean/variance; good for within-country analysis).
            - ``"cross"`` — z-score across countries at each year (removes
              the cross-sectional mean; good for comparative rankings).
        suffix:
            Suffix appended to the source column name.
        """
        cols = self._target_cols(concepts)
        for concept in cols:
            col = f"{concept}{suffix}"
            if across == "time":
                grp = self._panel.groupby(level=0)[concept]
                self._panel[col] = grp.transform(lambda s: (s - s.mean()) / s.std())
            elif across == "cross":
                grp = self._panel.groupby(level=1)[concept]
                self._panel[col] = grp.transform(lambda s: (s - s.mean()) / s.std())
            else:
                raise ValueError(f"'across' must be 'time' or 'cross', got '{across}'.")
            logger.debug("add_zscore (%s): added '%s'.", across, col)
        return self

    def add_hp_cycle(
        self,
        concepts: Optional[Sequence[str]] = None,
        lamb: float = 6.25,
        suffix_trend: str = "_hp_trend",
        suffix_cycle: str = "_hp_cycle",
    ) -> "DerivedIndicators":
        """Decompose indicators into HP-filter trend and cycle components.

        Uses the Hodrick-Prescott filter (``statsmodels.tsa.filters.hp_filter``).
        The default smoothing parameter ``λ=6.25`` is appropriate for annual
        data (Ravn & Uhlig 2002).

        Column names: ``{concept}_hp_trend``, ``{concept}_hp_cycle``.

        Parameters
        ----------
        concepts:
            Columns to decompose.  When ``None``, applies to all base numeric
            columns.
        lamb:
            HP filter smoothing parameter.  6.25 for annual, 1600 for quarterly.
        suffix_trend:
            Suffix for the trend component column.
        suffix_cycle:
            Suffix for the cycle component column.
        """
        try:
            from statsmodels.tsa.filters.hp_filter import hpfilter
        except ImportError:
            raise ImportError(
                "statsmodels is required for HP filtering. "
                "Install it with: pip install statsmodels"
            )

        cols = self._target_cols(concepts)
        for concept in cols:
            trend_col = f"{concept}{suffix_trend}"
            cycle_col = f"{concept}{suffix_cycle}"

            trends, cycles = [], []
            for country, ts in self._panel.groupby(level=0)[concept]:
                valid = ts.dropna()
                if len(valid) < 4:
                    # Not enough points for HP filter — fill with NaN.
                    trends.append(pd.Series(np.nan, index=ts.index))
                    cycles.append(pd.Series(np.nan, index=ts.index))
                    continue
                cycle, trend = hpfilter(valid.values, lamb=lamb)
                trend_s = pd.Series(trend, index=valid.index)
                cycle_s = pd.Series(cycle, index=valid.index)
                # Re-index to the full (possibly sparse) time index.
                trends.append(trend_s.reindex(ts.index))
                cycles.append(cycle_s.reindex(ts.index))

            self._panel[trend_col] = pd.concat(trends)
            self._panel[cycle_col] = pd.concat(cycles)
            logger.debug("add_hp_cycle: added '%s', '%s'.", trend_col, cycle_col)
        return self

    def add_cf_cycle(
        self,
        concepts: Optional[Sequence[str]] = None,
        low: int = 6,
        high: int = 32,
        suffix_cycle: str = "_cf_cycle",
    ) -> "DerivedIndicators":
        """Decompose indicators using the Christiano-Fitzgerald band-pass filter.

        The CF filter (Christiano & Fitzgerald 2003) isolates the component
        of a series whose periodicity lies in ``[low, high]`` years.  The
        default band [6, 32] corresponds to the standard business-cycle range
        for annual data.

        Unlike the Baxter-King filter, CF is asymmetric and uses all available
        data (no endpoint loss), making it better suited to short series.

        Column names: ``{concept}_cf_cycle``.

        Parameters
        ----------
        concepts:
            Columns to decompose.  When ``None``, applies to all base numeric
            columns.
        low:
            Lower bound of the band-pass filter (periods, years).  Default 6.
        high:
            Upper bound of the band-pass filter (periods, years).  Default 32.
        suffix_cycle:
            Suffix for the cycle component column.
        """
        try:
            from statsmodels.tsa.filters.cf_filter import cffilter
        except ImportError:
            raise ImportError(
                "statsmodels is required for the CF filter. "
                "Install it with: pip install statsmodels"
            )

        cols = self._target_cols(concepts)
        for concept in cols:
            cycle_col = f"{concept}{suffix_cycle}"
            cycles = []
            for country, ts in self._panel.groupby(level=0)[concept]:
                valid = ts.dropna()
                if len(valid) < max(4, 2 * self._maxlags_needed(low)):
                    cycles.append(pd.Series(np.nan, index=ts.index))
                    continue
                try:
                    cycle, _ = cffilter(valid.values, low=low, high=high)
                    cycle_s = pd.Series(cycle, index=valid.index)
                except Exception:
                    cycle_s = pd.Series(np.nan, index=valid.index)
                cycles.append(cycle_s.reindex(ts.index))
            self._panel[cycle_col] = pd.concat(cycles)
            logger.debug("add_cf_cycle: added '%s'.", cycle_col)
        return self

    def add_bk_cycle(
        self,
        concepts: Optional[Sequence[str]] = None,
        low: int = 6,
        high: int = 32,
        K: int = 12,
        suffix_cycle: str = "_bk_cycle",
    ) -> "DerivedIndicators":
        """Decompose indicators using the Baxter-King band-pass filter.

        The BK filter (Baxter & King 1999) is a symmetric moving-average filter
        that isolates periodicities in ``[low, high]`` years.  The parameter
        ``K`` controls the number of lead/lag terms; higher K improves
        frequency selectivity at the cost of losing ``2*K`` endpoint observations.

        Default: K=12 for annual data (loses ±12 years at each end — may be
        too aggressive for short panels; reduce to K=3 if series < 30 years).

        Column names: ``{concept}_bk_cycle``.

        Parameters
        ----------
        concepts:
            Columns to decompose.  When ``None``, applies to all base numeric
            columns.
        low:
            Lower bound of the band-pass filter (periods, years).  Default 6.
        high:
            Upper bound of the band-pass filter (periods, years).  Default 32.
        K:
            Number of MA terms on each side.  Default 12.
        suffix_cycle:
            Suffix for the cycle component column.
        """
        try:
            from statsmodels.tsa.filters.bk_filter import bkfilter
        except ImportError:
            raise ImportError(
                "statsmodels is required for the BK filter. "
                "Install it with: pip install statsmodels"
            )

        cols = self._target_cols(concepts)
        for concept in cols:
            cycle_col = f"{concept}{suffix_cycle}"
            cycles = []
            for country, ts in self._panel.groupby(level=0)[concept]:
                valid = ts.dropna()
                min_len = 2 * K + 3
                if len(valid) < min_len:
                    logger.debug(
                        "add_bk_cycle: %s/%s too short (%d < %d), filling NaN.",
                        country,
                        concept,
                        len(valid),
                        min_len,
                    )
                    cycles.append(pd.Series(np.nan, index=ts.index))
                    continue
                try:
                    cycle = bkfilter(valid.values, low=low, high=high, K=K)
                    # bkfilter returns array of length (T - 2K) — pad NaN at ends
                    pad = pd.Series(np.nan, index=valid.index[:K])
                    cycle_mid = pd.Series(cycle, index=valid.index[K : len(valid) - K])
                    pad_end = pd.Series(np.nan, index=valid.index[len(valid) - K :])
                    cycle_s = pd.concat([pad, cycle_mid, pad_end])
                except Exception as exc:
                    logger.debug(
                        "add_bk_cycle: %s/%s failed: %s", country, concept, exc
                    )
                    cycle_s = pd.Series(np.nan, index=valid.index)
                cycles.append(cycle_s.reindex(ts.index))
            self._panel[cycle_col] = pd.concat(cycles)
            logger.debug("add_bk_cycle: added '%s'.", cycle_col)
        return self

    @staticmethod
    def _maxlags_needed(low: int) -> int:
        """Minimum series length heuristic for CF filter."""
        return max(4, low // 2)

    # ------------------------------------------------------------------
    # Yield-curve and rate signals  (requires OECD + BIS columns to be present)
    # ------------------------------------------------------------------

    def add_yield_signals(
        self,
        bond_col: str = "GOV_BOND_YIELD_LT",
        policy_rate_col: str = "CB_POLICY_RATE",
        inflation_col: str = "PCPIPCH",
        mm_rate_col: str = "MONEY_MARKET_RATE",
        rate_change_window: int = 2,
    ) -> "DerivedIndicators":
        """Compute yield-curve slope, real yields, and rate direction.

        Adds the following columns when the prerequisite source columns are
        present in the panel:

        ``YIELD_CURVE_SLOPE``
            ``GOV_BOND_YIELD_LT − CB_POLICY_RATE``  (positive = normal /
            upward-sloping; negative = inverted).

        ``REAL_YIELD_LT``
            ``GOV_BOND_YIELD_LT − PCPIPCH``  (Fisher real long-term yield).

        ``REAL_SHORT_RATE``
            ``MONEY_MARKET_RATE − PCPIPCH``  (Fisher real short rate).

        ``RATE_DIRECTION``
            Categorical string per (country, year): ``"tightening"`` when the
            policy rate has risen over the past *rate_change_window* years,
            ``"easing"`` when it has fallen, ``"neutral"`` otherwise.

        Missing columns are silently skipped rather than raising errors.

        Parameters
        ----------
        bond_col:
            Column name for the long-term government bond yield (from OECD).
        policy_rate_col:
            Column name for the central bank policy rate (from BIS).
        inflation_col:
            Column name for the CPI inflation rate (from IMF).
        mm_rate_col:
            Column name for the money market rate (from OECD).
        rate_change_window:
            Number of years over which to measure the change in policy rate
            for the rate_direction classification.
        """
        cols = set(self._panel.columns)

        # -- YIELD_CURVE_SLOPE -----------------------------------------
        if bond_col in cols and policy_rate_col in cols:
            self._panel["YIELD_CURVE_SLOPE"] = (
                self._panel[bond_col] - self._panel[policy_rate_col]
            )
            logger.debug("add_yield_signals: added YIELD_CURVE_SLOPE.")
        else:
            logger.debug(
                "add_yield_signals: skipping YIELD_CURVE_SLOPE " "(need %s and %s).",
                bond_col,
                policy_rate_col,
            )

        # -- REAL_YIELD_LT --------------------------------------------
        if bond_col in cols and inflation_col in cols:
            computed = self._panel[bond_col] - self._panel[inflation_col]
            if "REAL_YIELD_LT" in cols:
                # Non-OECD rows already filled by DataMapper; fill OECD NaN rows
                # from nominal - CPI (always current via IMF).
                mask = self._panel["REAL_YIELD_LT"].isna()
                self._panel.loc[mask, "REAL_YIELD_LT"] = computed[mask]
                logger.debug(
                    "add_yield_signals: filled %d NaN REAL_YIELD_LT rows "
                    "from nominal - CPI.",
                    int(mask.sum()),
                )
            else:
                self._panel["REAL_YIELD_LT"] = computed
                logger.debug("add_yield_signals: added REAL_YIELD_LT.")
        elif "REAL_YIELD_LT" not in cols:
            logger.debug(
                "add_yield_signals: skipping REAL_YIELD_LT " "(need %s and %s).",
                bond_col,
                inflation_col,
            )

        # -- REAL_SHORT_RATE ------------------------------------------
        if mm_rate_col in cols and inflation_col in cols:
            self._panel["REAL_SHORT_RATE"] = (
                self._panel[mm_rate_col] - self._panel[inflation_col]
            )
            logger.debug("add_yield_signals: added REAL_SHORT_RATE.")
        else:
            logger.debug(
                "add_yield_signals: skipping REAL_SHORT_RATE " "(need %s and %s).",
                mm_rate_col,
                inflation_col,
            )

        # -- RATE_DIRECTION (categorical string) ----------------------
        if policy_rate_col in cols:
            rate_change = self._panel.groupby(level=0)[policy_rate_col].diff(
                rate_change_window
            )
            threshold = 0.25  # pp — smaller changes labelled "neutral"
            direction = rate_change.apply(
                lambda v: (
                    "tightening"
                    if v > threshold
                    else ("easing" if v < -threshold else "neutral")
                )
            )
            self._panel["RATE_DIRECTION"] = direction
            logger.debug("add_yield_signals: added RATE_DIRECTION.")
        else:
            logger.debug(
                "add_yield_signals: skipping RATE_DIRECTION (need %s).",
                policy_rate_col,
            )

        return self

    # ------------------------------------------------------------------
    # Terminal method
    # ------------------------------------------------------------------

    def build(self) -> pd.DataFrame:
        """Return the enriched MultiIndex panel with all derived columns appended.

        Returns
        -------
        pandas.DataFrame
            The enriched panel.  The original columns are preserved in their
            original positions; derived columns are appended after them.
        """
        logger.info(
            "DerivedIndicators.build: panel has %d rows, %d columns (%d derived).",
            len(self._panel),
            len(self._panel.columns),
            len(self._panel.columns),
        )
        return self._panel

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "DerivedIndicators expects a MultiIndex panel (REF_AREA, TIME_PERIOD). "
                "Use PanelBuilder.build() first."
            )

    def _target_cols(self, concepts: Optional[Sequence[str]]) -> list[str]:
        """Resolve concept list: explicit list or all numeric base columns."""
        if concepts is not None:
            return [c for c in concepts if c in self._panel.columns]
        # Default: all numeric columns that do not look like derived columns
        # (no '_lag', '_yoy', '_diff', '_ma', '_z', '_hp_', '_cf_', '_bk_' suffix patterns).
        _derived_markers = (
            "_lag",
            "_yoy",
            "_diff",
            "_ma",
            "_z",
            "_hp_",
            "_cf_",
            "_bk_",
        )
        return [
            c
            for c in self._panel.select_dtypes(include="number").columns
            if not any(c.endswith(m) or m in c for m in _derived_markers)
        ]
