"""RegimeDetector — label each (country, year) with a business-cycle regime.

Regimes are defined by the sign and direction of real GDP growth (``NGDP_RPCH``
or any substitute growth indicator):

+-----------------+-----------------------------------------------------+
| Label           | Condition                                           |
+=================+=====================================================+
| ``expansion``   | growth > threshold **and** growth ≥ prior year      |
+-----------------+-----------------------------------------------------+
| ``slowdown``    | growth > threshold **but** growth < prior year      |
+-----------------+-----------------------------------------------------+
| ``recession``   | growth ≤ threshold                                  |
+-----------------+-----------------------------------------------------+
| ``recovery``    | growth ≤ threshold in prior year, growth > threshold|
|                 | this year (first year out of recession)             |
+-----------------+-----------------------------------------------------+
| ``unknown``     | insufficient data (NaN or first observation)        |
+-----------------+-----------------------------------------------------+

The output is a ``pd.Series`` with a ``(REF_AREA, TIME_PERIOD)`` MultiIndex and
string labels — ready to be used as the ``y`` response vector in PLS-DA.

Example
-------
>>> from macropy.analysis import RegimeDetector
>>> detector = RegimeDetector(panel, growth_col="NGDP_RPCH", threshold=0.0)
>>> labels = detector.detect()          # Series: (country, year) → regime str
>>> binary = detector.detect_binary()   # Series: 1=expansion, 0=recession/slowdown
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, Optional

import pandas as pd

from macropy.analysis.economic.frequency import (
    ANALYSIS_DEFAULTS,
    infer_panel_frequency,
)
from macropy.config.analysis.config_analysis import REGIME_THRESHOLDS
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["RegimeDetector"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

# Default label constants — importable for downstream mapping.
EXPANSION = "expansion"
SLOWDOWN = "slowdown"
RECESSION = "recession"
RECOVERY = "recovery"
UNKNOWN = "unknown"


class RegimeDetector:
    """Classify each (country, year) observation into a business-cycle regime.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)``.
    growth_col:
        Column name of the real GDP growth rate (default ``"NGDP_RPCH"``).
    threshold:
        Growth rate (%) below-or-equal to which a year is labelled
        ``"recession"`` (default ``0.0`` — negative growth).
    min_recovery_years:
        Number of consecutive recession years required before a rebound is
        called ``"recovery"`` rather than ``"expansion"`` (default ``1``).
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        growth_col: Optional[str] = None,
        threshold: float = 0.0,
        min_recovery_years: int = 1,
    ) -> None:
        self._frequency = infer_panel_frequency(panel)
        if growth_col is None:
            default_growth = ANALYSIS_DEFAULTS[self._frequency]["growth_col"]
            candidates = [default_growth]
            if self._frequency == "Q":
                candidates.append("NGDP_YOY_PCH")
            growth_col = next(
                (candidate for candidate in candidates if candidate in panel.columns),
                default_growth,
            )
        self._validate(panel, growth_col)
        self._panel = panel
        self._growth_col = growth_col
        self._threshold = threshold
        self._min_recovery = min_recovery_years

    @property
    def frequency(self) -> str:
        """Inferred panel frequency (``A`` or ``Q``)."""
        return self._frequency

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self) -> pd.Series:
        """Return a MultiIndex Series with regime labels for every observation.

        Returns
        -------
        pandas.Series
            Index: ``(REF_AREA, TIME_PERIOD)``.  Values: one of
            ``"expansion"``, ``"slowdown"``, ``"recession"``, ``"recovery"``,
            ``"unknown"``.  Name: ``"regime"``.
        """
        results: list[pd.Series] = []
        for country, ts in self._panel.groupby(level=0)[self._growth_col]:
            labels = self._label_series(ts)
            results.append(labels)
        return pd.concat(results).rename("regime")

    def detect_binary(self, positive: str = EXPANSION) -> pd.Series:
        """Return a binary (0/1) Series.

        Parameters
        ----------
        positive:
            The regime label mapped to ``1``; all others → ``0``.
            Defaults to ``"expansion"``.

        Returns
        -------
        pandas.Series
            Index: ``(REF_AREA, TIME_PERIOD)``.  Values: 1 or 0.
            Name: ``"regime_binary"``.
        """
        labels = self.detect()
        return (labels == positive).astype(int).rename("regime_binary")

    def detect_broad_binary(self) -> pd.Series:
        """Return 1 for expansion/recovery, 0 for recession/slowdown.

        Returns
        -------
        pandas.Series
            Index: ``(REF_AREA, TIME_PERIOD)``.  Values: 1 or 0.
            Name: ``"regime_broad"``.
        """
        labels = self.detect()
        positive_set = {EXPANSION, RECOVERY}
        return labels.isin(positive_set).astype(int).rename("regime_broad")

    def detect_multivariate(
        self,
        inflation_col: Optional[str] = None,
        unemployment_col: Optional[str] = "LUR",
        thresholds: Optional[Dict[str, float]] = None,
    ) -> pd.Series:
        """Classify each (country, year) using growth, inflation, and unemployment.

        Unlike ``detect()``, which relies solely on the growth indicator,
        this method uses a configurable rule set that incorporates inflation
        and, optionally, the unemployment rate.

        Phase rules (evaluated in order, first match wins):

        1. **overheating** — growth > threshold AND inflation > inflation_high
        2. **stagflation** — growth ≤ threshold AND inflation > inflation_high
        3. **recession**   — growth ≤ threshold (AND inflation ≤ inflation_high)
        4. **recovery**    — growth > threshold AND (inflation ≤ inflation_low
           OR unemployment fell by > unemployment_rise last year)
        5. **expansion**   — growth > threshold (catch-all)
        6. **unknown**     — any required indicator is NaN

        Parameters
        ----------
        inflation_col:
            Column name for the CPI inflation indicator (default ``"PCPIPCH"``).
        unemployment_col:
            Column name for the unemployment rate (default ``"LUR"``).
            Pass ``None`` to skip the unemployment signal.
        thresholds:
            Dict overriding any subset of the default ``REGIME_THRESHOLDS``.
            Keys: ``"growth_threshold"``, ``"inflation_low"``,
            ``"inflation_high"``, ``"unemployment_rise"``.

        Returns
        -------
        pandas.Series
            Index: ``(REF_AREA, TIME_PERIOD)``.  Values: one of
            ``"expansion"``, ``"overheating"``, ``"stagflation"``,
            ``"recession"``, ``"recovery"``, ``"unknown"``.
            Name: ``"regime_multivariate"``.
        """
        inflation_col = (
            inflation_col or ANALYSIS_DEFAULTS[self._frequency]["inflation_col"]
        )
        required_cols = [self._growth_col, inflation_col]
        if unemployment_col is not None:
            required_cols.append(unemployment_col)
        for col in required_cols:
            if col not in self._panel.columns:
                raise ValueError(
                    f"Column '{col}' not found in panel. "
                    f"Available: {list(self._panel.columns)}"
                )

        merged: Dict[str, float] = {**REGIME_THRESHOLDS, **(thresholds or {})}
        g_thr = merged["growth_threshold"]
        inf_low = merged["inflation_low"]
        inf_high = merged["inflation_high"]
        u_rise = merged["unemployment_rise"]

        results: list[pd.Series] = []
        for country, grp in self._panel.groupby(level=0):
            grp = grp.sort_index()
            growth = grp[self._growth_col]
            inflation = grp[inflation_col]
            prev_unemp = grp[unemployment_col].shift(1) if unemployment_col else None

            labels = pd.Series(UNKNOWN, index=grp.index, dtype="object")
            for yr in grp.index:
                gval = growth[yr]
                ival = inflation[yr]

                if pd.isna(gval) or pd.isna(ival):
                    labels[yr] = UNKNOWN
                    continue

                expanding = gval > g_thr
                inf_above = ival > inf_high
                inf_below = ival < inf_low

                u_falling = False
                if unemployment_col is not None:
                    uval = grp[unemployment_col][yr]
                    pval = prev_unemp[yr]
                    if not pd.isna(uval) and not pd.isna(pval):
                        u_falling = (uval - pval) < -u_rise

                if expanding and inf_above:
                    labels[yr] = "overheating"
                elif not expanding and inf_above:
                    labels[yr] = "stagflation"
                elif not expanding:
                    labels[yr] = RECESSION
                elif inf_below or u_falling:
                    labels[yr] = RECOVERY
                else:
                    labels[yr] = EXPANSION

            results.append(labels)

        return pd.concat(results).rename("regime_multivariate")

    def summary(self) -> pd.DataFrame:
        """Return a frequency table: rows=regime, columns=country.

        Returns
        -------
        pandas.DataFrame
            Count of years in each regime per country.
        """
        labels = self.detect()
        return (
            labels.unstack(level=0)
            .apply(lambda col: col.value_counts())
            .fillna(0)
            .astype(int)
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _label_series(self, ts: pd.Series) -> pd.Series:
        """Label a single country's growth time series."""
        g = ts.sort_index()
        prev_g = g.shift(1)
        labels = pd.Series(UNKNOWN, index=g.index, dtype="object")

        for yr in g.index:
            gval = g[yr]
            pval = prev_g[yr]

            if pd.isna(gval) or pd.isna(pval):
                labels[yr] = UNKNOWN
                continue

            in_recession_prior = pval <= self._threshold

            if gval <= self._threshold:
                labels[yr] = RECESSION
            elif in_recession_prior:
                labels[yr] = RECOVERY
            elif gval >= pval:
                labels[yr] = EXPANSION
            else:
                labels[yr] = SLOWDOWN

        return labels

    def _validate(self, panel: pd.DataFrame, growth_col: str) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "RegimeDetector expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if growth_col not in panel.columns:
            raise ValueError(
                f"Growth column '{growth_col}' not found in panel. "
                f"Available: {list(panel.columns)}"
            )

    # ------------------------------------------------------------------
    # Data-driven clustering
    # ------------------------------------------------------------------

    def detect_cluster(
        self,
        X: pd.DataFrame,
        method: str = "kmeans",
        n_clusters: int = 4,
        min_cluster_size: int = 5,
        random_state: int = 42,
    ) -> pd.Series:
        """Data-driven regime labelling using K-Means or HDBSCAN clustering.

        Unlike :meth:`detect` and :meth:`detect_multivariate`, which use
        rule-based growth/inflation thresholds, this method clusters the
        provided feature matrix *X* without pre-specifying phase names.  The
        result complements the rule-based taxonomy and is useful for
        exploratory cross-country or crisis-period analysis.

        Parameters
        ----------
        X:
            Scaled / normalised feature matrix with the same MultiIndex as the
            panel.  Build it with
            :class:`~macropy.analysis.transformation.FeatureMatrixPreparer`
            and :class:`~macropy.analysis.transformation.Normalizer`.
            Must contain no NaN values.
        method:
            ``"kmeans"`` (default) or ``"hdbscan"``.
        n_clusters:
            Number of clusters for K-Means (ignored for HDBSCAN).
        min_cluster_size:
            Minimum cluster size for HDBSCAN (ignored for K-Means).
        random_state:
            Random seed (K-Means only).

        Returns
        -------
        pandas.Series
            Index: ``(REF_AREA, TIME_PERIOD)``.
            Values: integer cluster labels (HDBSCAN: ``-1`` = noise).
            Name: ``"regime_cluster"``.
        """
        from macropy.analysis.modelling.unsupervised.clustering import (
            HDBSCANRegimes,
            KMeansRegimes,
        )

        if method == "kmeans":
            clf = KMeansRegimes(n_clusters=n_clusters, random_state=random_state)
        elif method == "hdbscan":
            clf = HDBSCANRegimes(min_cluster_size=min_cluster_size)
        else:
            raise ValueError(f"method must be 'kmeans' or 'hdbscan', got {method!r}")
        clf.fit(X)
        return clf.labels()
