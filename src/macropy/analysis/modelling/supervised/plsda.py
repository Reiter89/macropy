"""PLSDAModel — Partial Least Squares Discriminant Analysis.

Uses ``sklearn.cross_decomposition.PLSRegression`` under the hood with a
one-hot-encoded dummy matrix for the class labels (standard PLS-DA approach).

Key outputs
-----------
* **scores** — X and Y score DataFrames (T and U) indexed like the input
* **loadings** — X loadings (P) and Y loadings (Q) DataFrames
* **VIP scores** — Variable Importance in Projection; values > 1.0 indicate
  features that contribute above average to the separation
* **cross-validation accuracy** — stratified k-fold, returns per-fold and
  mean accuracy
* **predict** — class labels for new observations

Typical workflow
----------------
>>> from macropy.analysis.modelling import PLSDAModel
>>> from macropy.analysis.transformation import FeatureMatrixPreparer, Normalizer
>>> from macropy.analysis import RegimeDetector
>>>
>>> store = ...   # PanelStore
>>> X, _ = FeatureMatrixPreparer(store.full()).build(
...     sample_dim="country_year",
...     features=IMF_CORE_INDICATORS,
...     dropna=True,
... )
>>> X_sc = Normalizer("robust").fit_transform(X)
>>> y = RegimeDetector(store.full()).detect_broad_binary().reindex(X_sc.index)
>>>
>>> model = PLSDAModel(n_components=3).fit(X_sc, y)
>>> print(model.vip_scores().sort_values(ascending=False).head(5))
>>> print(model.cross_val_accuracy(X_sc, y, cv=5))
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

__all__ = ["PLSDAModel"]

logger = setup_logger(__name__)


class PLSDAModel:
    """PLS-DA wrapper with VIP scores and cross-validation.

    Parameters
    ----------
    n_components:
        Number of latent components (default 2).
    scale:
        Whether to scale X and Y inside sklearn PLSRegression (default False —
        we expect pre-scaled input from Normalizer).
    max_iter:
        Maximum NIPALS iterations (default 500).
    """

    def __init__(
        self,
        n_components: int = 2,
        scale: bool = False,
        max_iter: int = 500,
    ) -> None:
        self.n_components = n_components
        self._pls: Optional[PLSRegression] = None
        self._le: Optional[LabelEncoder] = None
        self._classes: Optional[np.ndarray] = None
        self._feature_names: Optional[list[str]] = None
        self._n_components = n_components
        self._scale = scale
        self._max_iter = max_iter

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PLSDAModel":
        """Fit PLS-DA on labelled data.

        Parameters
        ----------
        X:
            Sample × feature matrix (numeric, no NaNs).
        y:
            Class labels (string or integer Series, aligned with X).

        Returns
        -------
        PLSDAModel
            Self for chaining.
        """
        self._validate_X(X)
        X_arr, Y_arr, le, classes = self._encode(X, y)
        self._le = le
        self._classes = classes
        self._feature_names = list(X.columns)

        self._pls = PLSRegression(
            n_components=self._n_components,
            scale=self._scale,
            max_iter=self._max_iter,
        )
        self._pls.fit(X_arr, Y_arr)
        logger.info(
            "PLSDAModel fitted: %d components, %d classes, %d features.",
            self._n_components,
            len(classes),
            len(self._feature_names),
        )
        return self

    # ------------------------------------------------------------------
    # Scores & loadings
    # ------------------------------------------------------------------

    def scores(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return X scores (T matrix) for *X*.

        Parameters
        ----------
        X:
            Data to project (same features as training).

        Returns
        -------
        pandas.DataFrame
            Rows = samples (index of X), columns = ``LV1`` … ``LVn``.
        """
        self._check_fitted()
        self._validate_X(X)
        T = self._pls.transform(X.values)
        cols = [f"LV{i+1}" for i in range(T.shape[1])]
        return pd.DataFrame(T, index=X.index, columns=cols)

    def x_loadings(self) -> pd.DataFrame:
        """X loadings (P matrix).

        Returns
        -------
        pandas.DataFrame
            Rows = features, columns = ``LV1`` … ``LVn``.
        """
        self._check_fitted()
        cols = [f"LV{i+1}" for i in range(self._n_components)]
        return pd.DataFrame(
            self._pls.x_loadings_,
            index=self._feature_names,
            columns=cols,
        )

    def y_loadings(self) -> pd.DataFrame:
        """Y loadings (Q matrix).

        Returns
        -------
        pandas.DataFrame
            Rows = classes (one-hot dummy columns), columns = ``LV1`` … ``LVn``.
        """
        self._check_fitted()
        cols = [f"LV{i+1}" for i in range(self._n_components)]
        row_idx = [str(c) for c in self._classes]
        return pd.DataFrame(
            self._pls.y_loadings_,
            index=row_idx,
            columns=cols,
        )

    # ------------------------------------------------------------------
    # VIP scores
    # ------------------------------------------------------------------

    def vip_scores(self) -> pd.Series:
        """Variable Importance in Projection (VIP) scores.

        VIP > 1.0 indicates a feature that contributes above the average to
        the model's discriminant power.

        Returns
        -------
        pandas.Series
            Index = feature names, values = VIP score (≥ 0).
        """
        self._check_fitted()
        W = self._pls.x_weights_  # (n_features, n_components)
        T = self._pls.x_scores_  # (n_samples, n_components)
        Q = self._pls.y_loadings_  # (n_classes, n_components)

        # Variance of Y explained per component: sum(T[:,a]^2 * ||Q[:,a]||^2)
        ss = (T**2).sum(axis=0) * (Q**2).sum(axis=0)
        # Weighted sum of squared weights per feature
        n_feat = W.shape[0]
        vip = np.sqrt(n_feat * ((W**2) * ss).sum(axis=1) / ss.sum())
        return pd.Series(vip, index=self._feature_names, name="VIP")

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict class labels for *X*.

        Parameters
        ----------
        X:
            Data to classify (same features as training).

        Returns
        -------
        pandas.Series
            Predicted class labels, indexed like *X*.
        """
        self._check_fitted()
        self._validate_X(X)
        Y_hat = self._pls.predict(X.values)  # (n_samples, n_classes)
        # Assign the class with the highest predicted score.
        class_idx = np.argmax(Y_hat, axis=1)
        labels = self._le.inverse_transform(class_idx)
        return pd.Series(labels, index=X.index, name="predicted")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return softmax-normalised class probabilities.

        Note: PLS-DA does not produce true probabilities; these are
        heuristic scores obtained by softmax of the raw PLS predictions.

        Returns
        -------
        pandas.DataFrame
            Rows = samples, columns = class labels.
        """
        self._check_fitted()
        self._validate_X(X)
        Y_hat = self._pls.predict(X.values)
        # Softmax normalisation
        exp_ = np.exp(Y_hat - Y_hat.max(axis=1, keepdims=True))
        proba = exp_ / exp_.sum(axis=1, keepdims=True)
        cols = [str(c) for c in self._classes]
        return pd.DataFrame(proba, index=X.index, columns=cols)

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------

    def cross_val_accuracy(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        cv: int = 5,
        random_state: int = 42,
    ) -> Dict[str, float]:
        """Stratified k-fold cross-validation accuracy.

        Parameters
        ----------
        X:
            Feature matrix.
        y:
            Class labels.
        cv:
            Number of folds (default 5).
        random_state:
            Seed for fold splitting.

        Returns
        -------
        dict
            Keys: ``"fold_accuracies"`` (list), ``"mean_accuracy"``,
            ``"std_accuracy"``.
        """
        self._validate_X(X)
        X_arr = X.values
        _, y_enc, _, _ = self._encode(X, y)
        y_flat = np.argmax(y_enc, axis=1)

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        fold_accs: list[float] = []

        for train_idx, test_idx in skf.split(X_arr, y_flat):
            X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
            y_tr_enc = y_enc[train_idx]
            y_te_flat = y_flat[test_idx]

            pls = PLSRegression(
                n_components=self._n_components,
                scale=self._scale,
                max_iter=self._max_iter,
            )
            pls.fit(X_tr, y_tr_enc)
            Y_hat = pls.predict(X_te)
            pred = np.argmax(Y_hat, axis=1)
            acc = float((pred == y_te_flat).mean())
            fold_accs.append(round(acc, 4))

        result = {
            "fold_accuracies": fold_accs,
            "mean_accuracy": round(float(np.mean(fold_accs)), 4),
            "std_accuracy": round(float(np.std(fold_accs)), 4),
        }
        logger.info(
            "PLSDAModel CV (%d-fold): mean=%.4f, std=%.4f.",
            cv,
            result["mean_accuracy"],
            result["std_accuracy"],
        )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode(self, X: pd.DataFrame, y: pd.Series):
        """Label-encode y and one-hot it into a dummy matrix."""
        le = LabelEncoder()
        y_enc_int = le.fit_transform(y.values)
        classes = le.classes_
        if len(classes) < 2:
            raise ValueError(
                "PLSDAModel requires at least 2 distinct classes in y, "
                f"but only found: {list(classes)}."
            )
        # One-hot
        n_classes = len(classes)
        Y_arr = np.zeros((len(y_enc_int), n_classes))
        for i, c in enumerate(y_enc_int):
            Y_arr[i, c] = 1.0
        return X.values, Y_arr, le, classes

    def _check_fitted(self) -> None:
        if self._pls is None:
            raise RuntimeError("PLSDAModel has not been fitted. Call fit() first.")

    @staticmethod
    def _validate_X(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if X.isna().any().any():
            raise ValueError("X contains NaN values. Drop or impute before fitting.")
