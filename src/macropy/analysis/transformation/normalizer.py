"""Normalizer — scale feature columns before ML/PLS-DA.

Three strategies are supported:

``"minmax"``
    Maps each column to [0, 1] using per-column min/max fitted on the
    training data.  Simple and interpretable; sensitive to outliers.

``"robust"``
    Centres on median, scales by IQR.  Preferred for economic data where
    outliers (financial crises, hyperinflation) are common.

``"passthrough"``
    No scaling — returns the data unchanged.  Useful when the panel has
    already been z-scored via :class:`~macropy.analysis.transformation.DerivedIndicators`.

The ``Normalizer`` follows a **fit / transform** interface compatible with
scikit-learn, making it easy to swap in a sklearn scaler later if needed.

Example
-------
>>> from macropy.analysis.transformation import Normalizer
>>> norm = Normalizer(strategy="robust")
>>> X_train_scaled = norm.fit_transform(X_train)
>>> X_test_scaled  = norm.transform(X_test)
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Literal, Optional

import pandas as pd

__all__ = ["Normalizer"]

logger = setup_logger(__name__)

Strategy = Literal["minmax", "robust", "passthrough"]


class Normalizer:
    """Fit-then-transform scaler for the feature matrix.

    Parameters
    ----------
    strategy:
        Scaling strategy — ``"minmax"``, ``"robust"``, or ``"passthrough"``.

    Raises
    ------
    ValueError
        If *strategy* is not one of the supported values.
    """

    _STRATEGIES = ("minmax", "robust", "passthrough")

    def __init__(self, strategy: Strategy = "robust") -> None:
        if strategy not in self._STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Choose from {self._STRATEGIES}."
            )
        self.strategy = strategy
        self._center: Optional[pd.Series] = None
        self._scale: Optional[pd.Series] = None
        self._columns: Optional[list[str]] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "Normalizer":
        """Compute scaling parameters from *X*.

        Parameters
        ----------
        X:
            Feature matrix (samples × features).  Only numeric columns are
            considered.

        Returns
        -------
        Normalizer
            Self, for chaining ``fit(...).transform(...)`` or ``fit_transform``.
        """
        X_num = X.select_dtypes(include="number")
        self._columns = list(X_num.columns)

        if self.strategy == "minmax":
            self._center = X_num.min()
            self._scale = X_num.max() - X_num.min()
            # Avoid division by zero for constant columns.
            self._scale = self._scale.replace(0, 1.0)

        elif self.strategy == "robust":
            self._center = X_num.median()
            q75 = X_num.quantile(0.75)
            q25 = X_num.quantile(0.25)
            self._scale = (q75 - q25).replace(0, 1.0)

        elif self.strategy == "passthrough":
            self._center = pd.Series(0.0, index=X_num.columns)
            self._scale = pd.Series(1.0, index=X_num.columns)

        self._is_fitted = True
        logger.debug(
            "Normalizer fitted (%s): %d features.", self.strategy, len(self._columns)
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted scaling to *X*.

        Parameters
        ----------
        X:
            Feature matrix with the same column names as were used in ``fit``.

        Returns
        -------
        pandas.DataFrame
            Scaled copy of *X*.  Non-numeric columns are passed through
            unchanged.  Index is preserved.

        Raises
        ------
        RuntimeError
            If ``fit`` has not been called yet.
        """
        self._check_fitted()
        result = X.copy()
        for col in self._columns:
            if col in result.columns:
                result[col] = (result[col] - self._center[col]) / self._scale[col]
        return result

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit on *X* then return the scaled version.

        Equivalent to ``fit(X).transform(X)`` but slightly more efficient
        because only one copy is made.

        Parameters
        ----------
        X:
            Feature matrix.

        Returns
        -------
        pandas.DataFrame
            Scaled copy of *X*.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: pd.DataFrame) -> pd.DataFrame:
        """Reverse the scaling transformation.

        Useful for converting model predictions or loadings back to the
        original scale.

        Parameters
        ----------
        X_scaled:
            Scaled feature matrix (output of ``transform``).

        Returns
        -------
        pandas.DataFrame
            Data on the original scale.
        """
        self._check_fitted()
        result = X_scaled.copy()
        for col in self._columns:
            if col in result.columns:
                result[col] = result[col] * self._scale[col] + self._center[col]
        return result

    @property
    def is_fitted(self) -> bool:
        """``True`` after ``fit`` has been called."""
        return self._is_fitted

    @property
    def center_(self) -> pd.Series:
        """Center values used for shifting (min or median)."""
        self._check_fitted()
        return self._center.copy()

    @property
    def scale_(self) -> pd.Series:
        """Scale values used for division (range or IQR)."""
        self._check_fitted()
        return self._scale.copy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "Normalizer has not been fitted yet. Call fit() or fit_transform() first."
            )
