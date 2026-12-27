"""FeatureMatrixPreparer — MultiIndex panel → X (sample × feature) + y (response).

This is the bridge between the canonical panel and all statistical / ML models.
The ``sample_dim`` parameter controls what constitutes one "observation":

``"country_year"``
    One row = one (country, year) pair.  Standard for panel regression and
    cross-sectional ML models.  Largest number of samples.

``"year"``
    One row = one year, averaged (or aggregated) across a country group.
    Use for **year × feature = group** PLS-DA:
    - X columns = indicators (+ optionally lags)
    - y = year-level label (e.g. regime, decade, before/after event)

``"country"``
    One row = one country, averaged over a time window.
    Use for **country × feature = group** PLS-DA:
    - X columns = indicators (time-average)
    - y = country group label (e.g. ADVANCED/EMERGING, cluster)

``"year"`` *with* ``country_groups``
    One row = one (group, year) pair — groups are aggregated separately and
    stacked.  The resulting MultiIndex ``(group, year)`` lets you discriminate
    between economic blocs based on their annual indicator profiles:
    - X columns = indicators (group-mean per year)
    - y = group label

Example — year × feature PLS-DA
---------------------------------
>>> from macropy.data import PanelBuilder, PanelStore
>>> from macropy.analysis.transformation import FeatureMatrixPreparer
>>> from macropy.data import ImfAnnualFetcher
>>> from macropy.config.data.fetchers.imf.config_imf_annual import IMF_CORE_INDICATORS
>>>
>>> store = PanelStore(PanelBuilder().build(ImfAnnualFetcher().fetch(...)))
>>> prep = FeatureMatrixPreparer(store.full())
>>> X, y = prep.build(
...     sample_dim="year",
...     features=IMF_CORE_INDICATORS,
...     target_groups={"pre_crisis": range(2000, 2008), "crisis": range(2008, 2011)},
...     ref_areas=["US", "DE", "FR"],
... )
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from macropy.config.data.config_groups import COUNTRY_GROUPS
from macropy.config.data.fetchers.imf.config_imf_annual import (
    IMF_DEFAULT_INDICATORS,
)
from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["FeatureMatrixPreparer"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

SampleDim = Literal["country_year", "year", "country"]


class FeatureMatrixPreparer:
    """Build a sample × feature matrix (X) and a response vector (y) from
    the canonical MultiIndex panel.

    Parameters
    ----------
    panel:
        Canonical wide MultiIndex panel ``(REF_AREA, TIME_PERIOD)`` produced by
        :class:`~macropy.data.PanelBuilder` and optionally enriched
        by :class:`~macropy.analysis.transformation.DerivedIndicators`.
    """

    def __init__(self, panel: pd.DataFrame) -> None:
        self._validate(panel)
        self._panel = panel

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        sample_dim: SampleDim = "country_year",
        features: Optional[Sequence[str]] = None,
        target: Optional[str] = None,
        target_groups: Optional[Dict[str, Iterable[int]]] = None,
        country_groups: Optional[Dict[str, List[str]]] = None,
        target_entity: bool = False,
        ref_areas: Optional[Sequence[str]] = None,
        year_range: Optional[Tuple[int, int]] = None,
        agg: str = "mean",
        include_group_dummies: bool = False,
        dropna: bool = True,
        impute: bool = False,
        impute_k: Union[int, str] = "auto",
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Build X and y.

        Parameters
        ----------
        sample_dim:
            Unit of analysis.  One of ``"country_year"``, ``"year"``,
            ``"country"``.  See module docstring for details.
        features:
            Indicator columns to include as features.  When ``None``,
            :data:`~macropy.config.data.fetchers.imf.config_imf_annual.IMF_DEFAULT_INDICATORS`
            keys present in the panel are used.
        target:
            A numeric column name to use as a continuous response vector y
            (e.g. ``"NGDP_RPCH"`` for a regression target).  Mutually
            exclusive with *target_groups*.
        target_groups:
            Dict of ``{label: year_iterable}`` mapping year sets to string
            labels for a **year-based** categorical y.  Used when
            ``sample_dim="year"``.
            Example: ``{"pre": range(2000, 2008), "post": range(2008, 2016)}``.
        country_groups:
            Dict of ``{label: [country_codes]}`` for a **country-based**
            categorical y.

            * ``sample_dim="country"`` — one row per country; y = group label.
            * ``sample_dim="country_year"`` — y = group label for every
              (country, year) row, based on which group the country belongs to.
            * ``sample_dim="year"`` — groups are aggregated *separately*,
              stacked into a ``(group, year)`` MultiIndex, and y = group label.
              This enables discrimination between economic blocs.

            When ``None`` and ``sample_dim="country"``, tries to use
            :data:`~macropy.config.data.config_groups.COUNTRY_GROUPS`
            membership to assign labels.
        target_entity:
            When ``True``, set y to the entity (country code) from the
            MultiIndex.  Valid for ``sample_dim="country_year"`` and
            ``"country"``.  Mutually exclusive with *target*, *target_groups*,
            and *country_groups*.
        ref_areas:
            Restrict to a subset of countries before building the matrix.
        year_range:
            ``(start_year, end_year)`` inclusive filter applied before building.
        agg:
            Aggregation function applied when collapsing across the non-sample
            dimension (e.g. ``"mean"``, ``"median"``).  Ignored for
            ``sample_dim="country_year"``.
        include_group_dummies:
            When ``True``, binary columns are appended to X for each group in
            :data:`~macropy.config.data.config_groups.COUNTRY_GROUPS`
            based on country membership.  Only applicable when
            ``sample_dim="country_year"`` or ``"country"``.
        dropna:
            When ``True``, rows with any NaN in X are dropped from both X
            and y.
        impute:
            When ``True``, apply :class:`~sklearn.impute.KNNImputer` after
            building X.  Only rows where **all** features are NaN are dropped
            first; partial rows are filled by the imputer.  Takes priority over
            *dropna*.
        impute_k:
            Number of neighbours for KNN imputation.  ``"auto"`` (default)
            selects the best *k* from ``[3, 5, 7, 10]`` via self-supervised
            reconstruction on complete rows (10 % random masking, lowest MSE
            wins).

        Returns
        -------
        X : pandas.DataFrame
            Sample × feature matrix.  Index reflects the sample dimension.
        y : pandas.Series or None
            Response vector aligned with X, or ``None`` if no target is
            specified.
        """
        _exclusives = sum(
            [
                bool(target),
                bool(target_groups),
                bool(country_groups),
                target_entity,
            ]
        )
        if _exclusives > 1:
            raise ValueError(
                "Specify at most one of 'target', 'target_groups', "
                "'country_groups', and 'target_entity'."
            )

        panel = self._subset(self._panel, ref_areas, year_range)
        feature_cols = self._resolve_features(panel, features, target)

        # ---- build X -------------------------------------------------
        if sample_dim == "country_year":
            X = panel[feature_cols]
        elif sample_dim == "year":
            if country_groups:
                # Aggregate each group separately, stack → (group, year) index
                X = self._aggregate_per_group(panel[feature_cols], country_groups, agg)
            else:
                X = self._aggregate_over_countries(panel[feature_cols], agg)
        elif sample_dim == "country":
            X = self._aggregate_over_years(panel[feature_cols], agg)
        else:
            raise ValueError(
                f"Unknown sample_dim '{sample_dim}'. "
                "Use 'country_year', 'year', or 'country'."
            )

        if include_group_dummies and sample_dim in ("country_year", "country"):
            X = self._append_group_dummies(X, sample_dim)

        # ---- build y -------------------------------------------------
        y = self._build_y(
            X,
            panel,
            sample_dim,
            target,
            target_groups,
            country_groups,
            target_entity,
        )

        if impute:
            # Drop only rows where every feature is NaN — no signal at all.
            all_nan = X.isna().all(axis=1)
            X = X.loc[~all_nan]
            if y is not None:
                y = y.reindex(X.index)
            # Resolve k — auto selects via masked reconstruction on complete rows.
            k = self._select_impute_k(X) if impute_k == "auto" else int(impute_k)
            # KNN imputation: fills partial rows using the k most similar
            # observations (Euclidean distance on available features).
            imputer = KNNImputer(n_neighbors=k)
            X_arr = imputer.fit_transform(X)
            X = pd.DataFrame(X_arr, index=X.index, columns=X.columns)
            logger.info(
                "FeatureMatrixPreparer: KNN imputation (k=%d) filled %d values.",
                k,
                int(X.isna().sum().sum()),
            )
        elif dropna:
            valid_idx = X.dropna().index
            X = X.loc[valid_idx]
            if y is not None:
                y = y.reindex(valid_idx)

        logger.info(
            "FeatureMatrixPreparer: X=%s, y=%s, sample_dim='%s'.",
            X.shape,
            y.shape if y is not None else None,
            sample_dim,
        )
        return X, y

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _subset(
        self,
        panel: pd.DataFrame,
        ref_areas: Optional[Sequence[str]],
        year_range: Optional[Tuple[int, int]],
    ) -> pd.DataFrame:
        if ref_areas is not None:
            panel = panel.loc[
                [c for c in ref_areas if c in panel.index.get_level_values(0)]
            ]
        if year_range is not None:
            start, end = year_range
            mask = (panel.index.get_level_values(1) >= start) & (
                panel.index.get_level_values(1) <= end
            )
            panel = panel.loc[mask]
        return panel

    def _resolve_features(
        self,
        panel: pd.DataFrame,
        features: Optional[Sequence[str]],
        target: Optional[str],
    ) -> list[str]:
        if features is not None:
            return [f for f in features if f in panel.columns]
        # Default: use IMF_DEFAULT_INDICATORS keys present in the panel.
        # Fall back to all numeric columns only if none of the defaults exist.
        default_cols = [c for c in IMF_DEFAULT_INDICATORS if c in panel.columns]
        cols = (
            default_cols
            if default_cols
            else list(panel.select_dtypes(include="number").columns)
        )
        if target and target in cols:
            cols = [c for c in cols if c != target]
        return cols

    def _aggregate_over_countries(self, sub: pd.DataFrame, agg: str) -> pd.DataFrame:
        """Collapse country dimension → one row per year."""
        return sub.groupby(level=1).agg(agg)

    def _aggregate_over_years(self, sub: pd.DataFrame, agg: str) -> pd.DataFrame:
        """Collapse time dimension → one row per country."""
        return sub.groupby(level=0).agg(agg)

    def _aggregate_per_group(
        self,
        sub: pd.DataFrame,
        country_groups: Dict[str, List[str]],
        agg: str,
    ) -> pd.DataFrame:
        """Aggregate separately per group and stack → MultiIndex (group, year).

        Each group's countries are averaged over the time dimension, yielding
        one row per (group, year) pair.  The resulting X has rows indexed as
        ``(group_label, TIME_PERIOD)`` and columns = indicator features.
        """
        all_countries = sub.index.get_level_values(0)
        frames: Dict[str, pd.DataFrame] = {}
        for label, members in country_groups.items():
            valid = [c for c in members if c in all_countries]
            if not valid:
                logger.warning(
                    "country_group '%s' has no matching countries in panel; skipped.",
                    label,
                )
                continue
            frames[label] = sub.loc[valid].groupby(level=1).agg(agg)
        if not frames:
            raise ValueError(
                "None of the country_groups members were found in the panel."
            )
        return pd.concat(frames, names=["group", _TIME])

    def _append_group_dummies(
        self, X: pd.DataFrame, sample_dim: SampleDim
    ) -> pd.DataFrame:
        """Add binary group membership columns for each COUNTRY_GROUPS entry."""
        X = X.copy()
        if sample_dim == "country":
            country_idx = X.index
        else:  # country_year
            country_idx = X.index.get_level_values(0)

        for group_name, members in COUNTRY_GROUPS.items():
            col = f"grp_{group_name}"
            X[col] = [1 if c in members else 0 for c in country_idx]
        return X

    def _build_y(
        self,
        X: pd.DataFrame,
        panel: pd.DataFrame,
        sample_dim: SampleDim,
        target: Optional[str],
        target_groups: Optional[Dict[str, Iterable[int]]],
        country_groups: Optional[Dict[str, List[str]]],
        target_entity: bool,
    ) -> Optional[pd.Series]:
        # --- continuous target from a panel column --------------------
        if target:
            if target not in panel.columns:
                raise ValueError(f"Target column '{target}' not found in panel.")
            if sample_dim == "country_year":
                return panel[target].reindex(X.index)
            elif sample_dim == "year":
                return panel[target].groupby(level=1).mean().reindex(X.index)
            elif sample_dim == "country":
                return panel[target].groupby(level=0).mean().reindex(X.index)

        # --- year-period label (target_groups) ------------------------
        if target_groups and sample_dim == "year":
            year_to_label: Dict[int, str] = {}
            for label, years in target_groups.items():
                for yr in years:
                    year_to_label[yr] = label
            # X may have a flat year index or a (group, year) MultiIndex
            if isinstance(X.index, pd.MultiIndex):
                time_vals = X.index.get_level_values(_TIME)
            else:
                time_vals = X.index
            y = time_vals.map(lambda yr: year_to_label.get(yr, np.nan))
            return pd.Series(y, index=X.index, name="group", dtype="object")

        # --- entity / country label -----------------------------------
        if target_entity:
            if sample_dim == "country_year":
                vals = X.index.get_level_values(0)
                return pd.Series(vals, index=X.index, name="country", dtype="object")
            elif sample_dim == "country":
                return pd.Series(
                    X.index.values, index=X.index, name="country", dtype="object"
                )
            else:
                raise ValueError(
                    "target_entity=True is only supported for "
                    "sample_dim='country_year' or 'country'."
                )

        # --- country_groups → group label -----------------------------
        if country_groups:
            c2label: Dict[str, str] = {
                c: label for label, members in country_groups.items() for c in members
            }
            if sample_dim == "country":
                y_vals = X.index.map(lambda c: c2label.get(c, np.nan))
                return pd.Series(y_vals, index=X.index, name="group", dtype="object")
            elif sample_dim == "country_year":
                country_idx = X.index.get_level_values(0)
                y_vals = pd.Index(country_idx).map(lambda c: c2label.get(c, np.nan))
                return pd.Series(
                    y_vals.values, index=X.index, name="group", dtype="object"
                )
            elif sample_dim == "year":
                # X already has a (group, year) MultiIndex from _aggregate_per_group;
                # extract the group level directly.
                if isinstance(X.index, pd.MultiIndex):
                    return pd.Series(
                        X.index.get_level_values(0),
                        index=X.index,
                        name="group",
                        dtype="object",
                    )
                # Flat year index — no group information available
                return None

        return None

    def _select_impute_k(
        self,
        X: pd.DataFrame,
        k_grid: Tuple[int, ...] = (3, 5, 7, 10),
        mask_frac: float = 0.10,
    ) -> int:
        """Self-supervised k selection for KNNImputer.

        Takes the complete rows of *X*, randomly masks *mask_frac* of their
        values, imputes with each candidate k, and returns the k with the
        lowest reconstruction MSE.  Falls back to ``k_grid[0]`` when there
        are fewer complete rows than ``max(k_grid) + 5``.
        """
        complete = X.dropna()
        min_rows = max(k_grid) + 5
        if len(complete) < min_rows:
            logger.debug(
                "KNN k-selection: only %d complete rows (need %d); using k=%d.",
                len(complete),
                min_rows,
                k_grid[0],
            )
            return k_grid[0]

        rng = np.random.default_rng(42)
        arr = complete.values.astype(float)
        mask = rng.random(arr.shape) < mask_frac
        if not mask.any():
            return k_grid[0]

        arr_masked = arr.copy()
        arr_masked[mask] = np.nan

        best_k, best_mse = k_grid[0], np.inf
        for k in k_grid:
            imputed = KNNImputer(n_neighbors=k).fit_transform(arr_masked)
            mse = float(np.mean((imputed[mask] - arr[mask]) ** 2))
            logger.debug("KNN k-selection: k=%d  MSE=%.6f", k, mse)
            if mse < best_mse:
                best_mse, best_k = mse, k

        logger.info("KNN k-selection: chose k=%d (MSE=%.6f).", best_k, best_mse)
        return best_k

    def _validate(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "FeatureMatrixPreparer expects a MultiIndex panel "
                "(REF_AREA, TIME_PERIOD). Use PanelBuilder.build() first."
            )
