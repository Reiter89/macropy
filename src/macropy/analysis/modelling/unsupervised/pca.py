"""PCAModel — Principal Component Analysis on the IMF feature matrix.

Wraps ``sklearn.decomposition.PCA`` and adds economic-analysis convenience
methods: explained-variance tables, rotated loadings, score DataFrames with
the original index, and a simple biplot builder.

The input is the ``X`` matrix produced by
:class:`~macropy.analysis.transformation.FeatureMatrixPreparer` and (if
desired) scaled by :class:`~macropy.analysis.transformation.Normalizer`.

Example
-------
>>> from macropy import (
...     ImfAnnualFetcher, PanelBuilder, PanelStore,
...     DerivedIndicators, FeatureMatrixPreparer, Normalizer,
... )
>>> from macropy.analysis.modelling import PCAModel
>>> from macropy.config.data.fetchers.imf.config_imf_annual import IMF_CORE_INDICATORS
>>>
>>> store  = PanelStore(PanelBuilder().build(ImfAnnualFetcher().fetch(...)))
>>> X, _   = FeatureMatrixPreparer(store.full()).build(
...              sample_dim="country_year", features=IMF_CORE_INDICATORS)
>>> X_sc   = Normalizer("robust").fit_transform(X)
>>>
>>> pca = PCAModel(n_components=5).fit(X_sc)
>>> print(pca.explained_variance_table())
>>> scores = pca.scores()          # DataFrame indexed like X_sc
>>> loadings = pca.loadings()      # DataFrame: features × PCs
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

__all__ = ["PCAModel"]

logger = setup_logger(__name__)


class PCAModel:
    """PCA wrapper with economic-analysis convenience methods.

    Parameters
    ----------
    n_components:
        Number of principal components to retain.  Passed directly to
        ``sklearn.decomposition.PCA``.  Pass ``None`` to keep all components.
    random_state:
        Seed for reproducibility (passed to sklearn PCA).
    """

    def __init__(
        self,
        n_components: Optional[int] = None,
        random_state: int = 42,
    ) -> None:
        self._n = n_components
        self._random_state = random_state
        self._pca: Optional[PCA] = None
        self._X_index: Optional[pd.Index] = None
        self._feature_names: Optional[list[str]] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "PCAModel":
        """Fit PCA on *X*.

        Parameters
        ----------
        X:
            Sample × feature matrix (numeric, no NaNs).

        Returns
        -------
        PCAModel
            Self for chaining.
        """
        self._check_input(X)
        self._X_index = X.index
        self._feature_names = list(X.columns)
        n = self._n or min(X.shape)
        self._pca = PCA(n_components=n, random_state=self._random_state)
        self._pca.fit(X.values)
        logger.info(
            "PCAModel fitted: %d components, %.1f%% variance explained.",
            n,
            self.explained_variance_ratio().sum() * 100,
        )
        return self

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scores(self, X: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Project *X* (or the training data) into PC space.

        Parameters
        ----------
        X:
            Data to project.  When ``None`` uses the training data implicitly
            (calls ``transform`` on ``fit`` data — requires storing X, so pass
            X explicitly for out-of-sample).

        Returns
        -------
        pandas.DataFrame
            Rows = samples (original index preserved), columns = ``PC1`` …
            ``PCn``.
        """
        self._check_fitted()
        if X is None:
            raise ValueError("Pass the X DataFrame to scores() explicitly.")
        self._check_input(X)
        arr = self._pca.transform(X.values)
        cols = [f"PC{i+1}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, index=X.index, columns=cols)

    def loadings(self) -> pd.DataFrame:
        """Feature loadings (eigenvectors) for each PC.

        Returns
        -------
        pandas.DataFrame
            Rows = features, columns = ``PC1`` … ``PCn``.
            Each value is the cosine between the original feature axis and
            the PC axis (i.e. the raw sklearn ``components_`` transposed).
        """
        self._check_fitted()
        cols = [f"PC{i+1}" for i in range(self._pca.n_components_)]
        return pd.DataFrame(
            self._pca.components_.T,
            index=self._feature_names,
            columns=cols,
        )

    def explained_variance_ratio(self) -> pd.Series:
        """Per-component explained variance ratio.

        Returns
        -------
        pandas.Series
            Index = ``PC1`` … ``PCn``, values = ratio (0–1).
        """
        self._check_fitted()
        idx = [f"PC{i+1}" for i in range(self._pca.n_components_)]
        return pd.Series(self._pca.explained_variance_ratio_, index=idx)

    def explained_variance_table(self) -> pd.DataFrame:
        """Cumulative explained variance table.

        Returns
        -------
        pandas.DataFrame
            Columns: ``explained``, ``cumulative``.
            Values in % (0–100).
        """
        evr = self.explained_variance_ratio()
        return pd.DataFrame(
            {
                "explained": (evr * 100).round(2),
                "cumulative": (evr.cumsum() * 100).round(2),
            }
        )

    def top_features(self, pc: int = 1, n: int = 5) -> pd.Series:
        """Return the top-*n* features by absolute loading for a given PC.

        Parameters
        ----------
        pc:
            PC number (1-based).
        n:
            Number of features to return.

        Returns
        -------
        pandas.Series
            Feature → loading value, sorted by absolute value descending.
        """
        self._check_fitted()
        col = f"PC{pc}"
        ld = self.loadings()[col]
        return ld.reindex(ld.abs().sort_values(ascending=False).index).head(n)

    def n_components_for_variance(self, target: float = 0.90) -> int:
        """Return the minimum number of PCs needed to explain *target* variance.

        Parameters
        ----------
        target:
            Fraction of total variance to explain (e.g. ``0.90`` for 90%).

        Returns
        -------
        int
            Number of components required.
        """
        self._check_fitted()
        cumsum = np.cumsum(self._pca.explained_variance_ratio_)
        hits = np.where(cumsum >= target)[0]
        if len(hits) == 0:
            return self._pca.n_components_
        return int(hits[0]) + 1

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if self._pca is None:
            raise RuntimeError("PCAModel has not been fitted. Call fit() first.")

    @staticmethod
    def _check_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if X.select_dtypes(include="number").shape[1] != X.shape[1]:
            raise ValueError(
                "X must contain only numeric columns. Use FeatureMatrixPreparer first."
            )
        if X.isna().any().any():
            raise ValueError(
                "X contains NaN values. Drop or impute them before fitting."
            )
