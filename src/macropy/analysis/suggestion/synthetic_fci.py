"""Synthetic Financial Conditions Index (FCI).

Constructs a composite FCI from macro indicators that are already present in
the enriched AnnualFetcher panel. No stock-market or proprietary data
required.  The FCI synthesises seven components that together capture the
tightness of financial conditions:

Component               Panel column               Sign convention
──────────────────────────────────────────────────────────────────
Real long-term yield    REAL_YIELD_LT              + tight
Yield curve slope       YIELD_CURVE_SLOPE           − tight (inversion = tight)
Credit-to-GDP gap       CREDIT_GAP                 − tight (high gap = loose)
Debt service ratio      DEBT_SERVICE_RATIO          + tight
REER HP-cycle           REER_hp_cycle               + tight (overvalued = tight)
House price HP-cycle    HOUSE_PRICE_REAL_hp_cycle   − tight (falling = tight)
Fiscal balance / GDP    GGXONLB_NGDP               − tight (surplus = loose)

Each component is z-scored within each country over time, then the signs are
aligned so that **positive FCI = tight financial conditions**.  The composite
can be formed by:

- ``method="equal"`` — simple average of z-scored components
- ``method="pca"``   — first principal component (PCA) weighted average
- ``method="dfm"``   — dynamic factor model (single latent factor, AR(1)
  state space); also populates ``fci_uncertainty`` — square root of the
  Kalman-smoother state variance at each time step

The ``SyntheticFCI`` object is built from a MultiIndex panel and adds an
``fci`` column (and optionally ``fci_uncertainty`` for the DFM method, or
``fci_components`` debug columns).

Usage
-----
::

    from macropy.analysis.suggestion.synthetic_fci import SyntheticFCI

    fci_engine = SyntheticFCI(method="equal")
    panel_with_fci = fci_engine.fit_transform(enriched_panel)

    # Or use the convenience class method:
    panel_with_fci = SyntheticFCI.add_to_panel(enriched_panel)
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Component definitions
# ---------------------------------------------------------------------------

# (column_name, sign_multiplier)
# sign_multiplier: +1 means higher value = tighter conditions
#                  -1 means higher value = looser conditions
_COMPONENT_DEFS: List[Tuple[str, float]] = [
    ("REAL_YIELD_LT", +1.0),  # higher real yield → tighter
    ("YIELD_CURVE_SLOPE", -1.0),  # steeper slope → looser
    ("CREDIT_GAP", -1.0),  # positive gap → looser / excess credit
    ("DEBT_SERVICE_RATIO", +1.0),  # higher DSR → tighter
    ("REER_hp_cycle", +1.0),  # REER above trend → tighter (external)
    ("HOUSE_PRICE_REAL_hp_cycle", -1.0),  # house prices above trend → looser (wealth)
    ("GGXONLB_NGDP", -1.0),  # fiscal surplus → looser conditions
]

_COMPONENT_COLS: List[str] = [c for c, _ in _COMPONENT_DEFS]
_COMPONENT_SIGNS: Dict[str, float] = {c: s for c, s in _COMPONENT_DEFS}


class SyntheticFCI:
    """Build a synthetic Financial Conditions Index from macro panel columns.

    Parameters
    ----------
    method:
        ``"equal"`` (default) — equal-weight average of z-scored components.
        ``"pca"``   — first principal component of z-scored components.
        ``"dfm"``   — dynamic factor model; also writes ``fci_uncertainty``.
    uncertainty_col:
        Name of the uncertainty column added when ``method="dfm"``.
        Default ``"fci_uncertainty"``.
    components:
        Optional override list of ``(column_name, sign_multiplier)`` tuples.
        Uses the module-level ``_COMPONENT_DEFS`` if not supplied.
    min_components:
        Minimum number of valid (non-NaN) components required to compute FCI
        for a given (country, year) observation.  Default is 3.
    output_col:
        Name of the FCI column added to the panel.  Default ``"fci"``.
    debug_components:
        If ``True``, also add individual z-scored columns prefixed with
        ``"fci_z__"``.
    """

    def __init__(
        self,
        method: str = "equal",
        components: Optional[List[Tuple[str, float]]] = None,
        min_components: int = 3,
        output_col: str = "fci",
        uncertainty_col: str = "fci_uncertainty",
        debug_components: bool = False,
    ) -> None:
        if method not in ("equal", "pca", "dfm"):
            raise ValueError(f"method must be 'equal', 'pca', or 'dfm', got {method!r}")
        self._method = method
        self._components: List[Tuple[str, float]] = components or list(_COMPONENT_DEFS)
        self._min_components = min_components
        self._output_col = output_col
        self._uncertainty_col = uncertainty_col
        self._debug = debug_components
        self._pca_weights: Optional[np.ndarray] = None  # set after fit

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Compute FCI and return a copy of the panel with the FCI column added.

        Parameters
        ----------
        panel:
            MultiIndex panel (REF_AREA, TIME_PERIOD) from AnnualFetcher.

        Returns
        -------
        pandas.DataFrame
            Copy of *panel* with the ``fci`` column (and debug columns if
            ``debug_components=True``).
        """
        self._validate(panel)
        out = panel.copy()

        available = [c for c, _ in self._components if c in panel.columns]
        if not available:
            logger.warning(
                "SyntheticFCI: none of the expected component columns are "
                "present in the panel. FCI will be all NaN."
            )
            out[self._output_col] = np.nan
            return out

        logger.info(
            "SyntheticFCI: computing FCI using %d / %d components (%s). " "Method: %s.",
            len(available),
            len(self._components),
            ", ".join(available),
            self._method,
        )

        # Build signed z-score matrix per country
        z_df = self._build_z_matrix(out, available)

        if self._debug:
            for col in z_df.columns:
                out[f"fci_z__{col}"] = z_df[col]

        valid_count = z_df.notna().sum(axis=1)
        fci_unc: Optional[pd.Series] = None

        if self._method == "equal":
            fci = self._equal_weight(z_df)
        elif self._method == "pca":
            fci = self._pca_weight(z_df)
        else:  # dfm
            fci, fci_unc = self._dfm_weight(z_df)
            fci_unc = fci_unc.where(valid_count >= self._min_components)

        # Mask rows with fewer than min_components valid observations
        fci = fci.where(valid_count >= self._min_components)

        out[self._output_col] = fci
        if fci_unc is not None:
            out[self._uncertainty_col] = fci_unc
        return out

    @classmethod
    def add_to_panel(
        cls,
        panel: pd.DataFrame,
        method: str = "equal",
        **kwargs,
    ) -> pd.DataFrame:
        """Convenience class method: construct, fit and transform in one call."""
        return cls(method=method, **kwargs).fit_transform(panel)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_z_matrix(
        self, panel: pd.DataFrame, available: List[str]
    ) -> pd.DataFrame:
        """Return a DataFrame of signed z-scores, one column per component."""
        sign_map = {c: s for c, s in self._components}
        result = pd.DataFrame(index=panel.index)

        for col in available:
            sign = sign_map.get(col, 1.0)
            # Z-score within each country over time (groupby REF_AREA, level 0)
            group_mean = panel.groupby(level=0)[col].transform("mean")
            group_std = panel.groupby(level=0)[col].transform("std")
            z = (panel[col] - group_mean) / group_std.replace(0, np.nan)
            result[col] = sign * z

        return result

    def _dfm_weight(self, z_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """Fit a per-country Dynamic Factor Model (1 factor, AR(1)) and return
        ``(fci, fci_uncertainty)``.

        The Kalman smoother's state estimate is the FCI; the square root of the
        smoothed state variance is ``fci_uncertainty``.  Both are aligned so that
        a positive value means tight conditions.

        Falls back to equal-weight (NaN uncertainty) when statsmodels is
        unavailable or when a country has fewer observations than the minimum
        identification threshold.
        """
        try:
            from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
        except ImportError:
            logger.warning(
                "SyntheticFCI: statsmodels not installed — "
                "falling back to PCA FCI (no uncertainty)."
            )
            fci = self._pca_weight(z_df)
            return fci, pd.Series(np.nan, index=z_df.index, dtype=float)

        fci_parts: Dict[str, pd.Series] = {}
        unc_parts: Dict[str, pd.Series] = {}
        areas = z_df.index.get_level_values(0).unique()

        for area in areas:
            area_z = z_df.loc[area]  # (T, k) — index = TIME_PERIOD integers
            n_obs, k_vars = area_z.shape
            # Need at least 3 × number of variables for model identification.
            min_obs = max(15, k_vars * 3)
            if n_obs < min_obs:
                logger.debug(
                    "SyntheticFCI DFM: %s — %d obs < %d required; equal-weight fallback.",
                    area,
                    n_obs,
                    min_obs,
                )
                ew = area_z.mean(axis=1, skipna=True)
                valid = area_z.notna().sum(axis=1)
                fci_parts[area] = ew.where(valid >= self._min_components)
                unc_parts[area] = pd.Series(np.nan, index=area_z.index, dtype=float)
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = DynamicFactor(
                        area_z,
                        k_factors=1,
                        factor_order=1,
                        error_cov_type="diagonal",
                    )
                    res = model.fit(disp=False, maxiter=200)

                # smoothed_state: (n_states, T); state 0 = latent factor
                factor = res.smoothed_state[0, :].copy()  # (T,)
                factor_var = res.smoothed_state_cov[0, 0, :].copy()  # (T,)
                factor_std = np.sqrt(np.maximum(factor_var, 0.0))

                # Sign-align: positive = tight conditions (equal-weight is reference).
                ew_ref = area_z.mean(axis=1, skipna=True).values
                valid_mask = np.isfinite(factor) & np.isfinite(ew_ref)
                if valid_mask.any():
                    if float(np.dot(factor[valid_mask], ew_ref[valid_mask])) < 0.0:
                        factor = -factor

                logger.debug(
                    "SyntheticFCI DFM: %s fitted (%d obs, %d vars). "
                    "Mean uncertainty: %.3f",
                    area,
                    n_obs,
                    k_vars,
                    float(np.nanmean(factor_std)),
                )
                fci_parts[area] = pd.Series(factor, index=area_z.index, dtype=float)
                unc_parts[area] = pd.Series(factor_std, index=area_z.index, dtype=float)

            except Exception as exc:
                logger.warning(
                    "SyntheticFCI DFM: fitting failed for %s (%s) — equal-weight fallback.",
                    area,
                    exc,
                )
                ew = area_z.mean(axis=1, skipna=True)
                valid = area_z.notna().sum(axis=1)
                fci_parts[area] = ew.where(valid >= self._min_components)
                unc_parts[area] = pd.Series(np.nan, index=area_z.index, dtype=float)

        if not fci_parts:
            return (
                pd.Series(np.nan, index=z_df.index, dtype=float),
                pd.Series(np.nan, index=z_df.index, dtype=float),
            )

        fci_out = pd.concat(fci_parts).reindex(z_df.index)
        unc_out = pd.concat(unc_parts).reindex(z_df.index)
        fci_out.index = z_df.index
        unc_out.index = z_df.index
        return fci_out, unc_out

    def _equal_weight(self, z_df: pd.DataFrame) -> pd.Series:
        """Return row-wise mean of available (non-NaN) z-scores."""
        return z_df.mean(axis=1, skipna=True)

    def _pca_weight(self, z_df: pd.DataFrame) -> pd.Series:
        """Return first PC of z-score matrix (fitted on non-NaN rows).

        Falls back to equal-weight if scikit-learn is unavailable or if there
        are insufficient observations.
        """
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            logger.warning(
                "SyntheticFCI: scikit-learn not installed — "
                "falling back to equal-weight FCI."
            )
            return self._equal_weight(z_df)

        complete = z_df.dropna()
        if len(complete) < max(10, z_df.shape[1] * 2):
            logger.warning(
                "SyntheticFCI: insufficient complete rows (%d) for PCA — "
                "falling back to equal-weight FCI.",
                len(complete),
            )
            return self._equal_weight(z_df)

        pca = PCA(n_components=1)
        pca.fit(complete.values)
        self._pca_weights = pca.components_[0]

        # Make sure PC1 is positively correlated with tight conditions:
        # if the first component has an average negative sign relative to
        # the raw z-scores, flip it.
        if self._pca_weights.mean() < 0:
            self._pca_weights = -self._pca_weights

        logger.info(
            "SyntheticFCI PCA: explained variance = %.1f%%. Weights: %s",
            pca.explained_variance_ratio_[0] * 100,
            dict(zip(z_df.columns, np.round(self._pca_weights, 3))),
        )

        # Project all rows (including those with missing values) using
        # equal-weight for missing columns.
        fci = z_df.apply(
            lambda row: (
                np.nansum(row.values * self._pca_weights)
                / np.sum(np.isfinite(row.values))
                if np.any(np.isfinite(row.values))
                else np.nan
            ),
            axis=1,
        )
        return fci

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "SyntheticFCI expects a MultiIndex panel (REF_AREA, TIME_PERIOD). "
                "Use AnnualFetcher.enriched or PanelBuilder.build() first."
            )

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    @property
    def pca_weights(self) -> Optional[Dict[str, float]]:
        """PCA component weights (set after fitting with ``method='pca'``)."""
        if self._pca_weights is None:
            return None
        cols = [c for c, _ in self._components]
        return dict(zip(cols, self._pca_weights))

    def component_coverage(self, panel: pd.DataFrame) -> Dict[str, float]:
        """Return fraction of non-NaN rows per component column."""
        result: Dict[str, float] = {}
        for col, _ in self._components:
            if col in panel.columns:
                result[col] = panel[col].notna().mean()
            else:
                result[col] = 0.0
        return result
