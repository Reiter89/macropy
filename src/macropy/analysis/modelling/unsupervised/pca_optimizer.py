"""PCAOptimizer — cross-validation for PCA hyperparameter selection.

Select the number of components that maximises predictive Q² (PRESS-based
reconstruction R²) or cumulative explained variance via k-fold CV.
"""

from __future__ import annotations

from copy import deepcopy
from logging import getLogger as setup_logger
from typing import Iterable, List, Literal, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

__all__ = ["PCAOptimizer"]

logger = setup_logger(__name__)


class PCAOptimizer:
    """Select the number of PCA components via k-fold cross-validation.

    Two metrics are computed per fold:

    **Q²** (PRESS-based predictive R²)
        Fit PCA on the training fold, project the held-out test samples into
        the PC space, reconstruct them back:

        .. math::

            \\hat{X}_{test} = (X_{test} P) P^T

        where :math:`P` are the training-fold loadings.  Then:

        .. math::

            Q^2 = 1 - \\frac{\\|X_{test} - \\hat{X}_{test}\\|_F^2}
                             {\\|X_{test} - \\bar{X}_{train}\\|_F^2}

        :math:`Q^2 > 0` indicates genuine predictive power on unseen samples.
        :math:`Q^2 < 0` means a trivial mean predictor is better.

    **Cumulative explained variance (training)**
        Mean fraction of training-set variance explained by the retained
        components, averaged over folds.

    Parameters
    ----------
    scaler:
        sklearn transformer applied leakage-free inside each CV fold (fit on
        the training split, transform both splits).  ``None`` (default) uses
        :class:`~sklearn.preprocessing.StandardScaler`.  Pass
        ``"passthrough"`` to skip scaling when *X* is already normalised.
    n_components_range:
        Candidate numbers of components to evaluate (e.g. ``range(1, 8)``).
        **When ``None`` (default)** the range is derived automatically:
        ``1 .. min(n_samples, n_features) - 1``, further capped so it never
        exceeds the smallest training-fold size.
    cv:
        Number of cross-validation folds (*k* in k-fold).
    n_repeats:
        Number of times the k-fold CV is repeated with different random
        splits.  More repeats give more stable Q² estimates at the cost of
        compute.  Default is ``2``.

    Examples
    --------
    >>> from macropy.analysis.modelling.unsupervised import PCAOptimizer
    >>> opt = PCAOptimizer(cv=5, n_repeats=2).fit(X)
    >>> print(opt.results_)
    >>> best = opt.best_n_components()   # elbow rule, min=2
    """

    def __init__(
        self,
        scaler=None,
        n_components_range: Optional[Iterable[int]] = None,
        cv: int = 5,
        n_repeats: int = 2,
    ) -> None:
        self._scaler = deepcopy(scaler) if scaler is not None else StandardScaler()
        self._n_components_range_arg: Optional[List[int]] = (
            list(n_components_range) if n_components_range is not None else None
        )
        self.cv = cv
        self.n_repeats = n_repeats
        self._results: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "PCAOptimizer":
        """Run cross-validation over all candidate ``n_components``.

        Parameters
        ----------
        X:
            Feature matrix (numeric, no NaNs).  Typically the output of
            :class:`~macropy.analysis.transformation.Normalizer`.

        Returns
        -------
        PCAOptimizer
            Self — allows chaining: ``opt = PCAOptimizer(...).fit(X)``.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if X.isna().any().any():
            raise ValueError("X contains NaN values — call dropna() first.")

        arr = X.values.astype(float)
        n_samples, n_features = arr.shape
        # Upper bound: min(n_samples, n_features) - 1, further capped at
        # the smallest training-fold size to prevent decomposition errors.
        min_train = n_samples - (n_samples // self.cv)
        max_n = min(min_train - 1, n_features)

        if self._n_components_range_arg is not None:
            n_components_range: List[int] = self._n_components_range_arg
        else:
            n_components_range = list(range(1, max_n + 1))
            logger.debug(
                "PCAOptimizer: auto range 1..%d (n_samples=%d, n_features=%d)",
                max_n,
                n_samples,
                n_features,
            )

        rkf = RepeatedKFold(n_splits=self.cv, n_repeats=self.n_repeats)
        records = []

        for n in n_components_range:
            n_eff = min(int(n), max_n)
            q2_folds: list[float] = []
            ev_folds: list[float] = []

            for train_idx, test_idx in rkf.split(arr):
                X_tr, X_te = arr[train_idx], arr[test_idx]
                sc = deepcopy(self._scaler)
                X_tr_s = sc.fit_transform(X_tr)
                X_te_s = sc.transform(X_te)
                mean_tr = X_tr_s.mean(axis=0)
                X_tr_c = X_tr_s - mean_tr
                X_te_c = X_te_s - mean_tr

                pca = PCA(n_components=n_eff)
                pca.fit(X_tr_c)
                P = pca.components_.T  # shape (n_features, n_eff)

                # Reconstruct test via training-fold loadings
                T_te = X_te_c @ P  # (n_test, n_eff)
                X_te_hat = T_te @ P.T  # (n_test, n_features)

                press = float(np.sum((X_te_c - X_te_hat) ** 2))
                ss_tot = float(np.sum(X_te_c**2))
                q2 = 1.0 - press / ss_tot if ss_tot > 1e-12 else 0.0
                q2_folds.append(q2)
                ev_folds.append(float(pca.explained_variance_ratio_.sum()))

            records.append(
                {
                    "n_components": int(n),
                    "q2_mean": round(float(np.mean(q2_folds)), 4),
                    "q2_std": round(float(np.std(q2_folds)), 4),
                    "q2_folds": list(q2_folds),
                    "explained_var_mean": round(float(np.mean(ev_folds)), 4),
                }
            )
            logger.debug(
                "PCAOptimizer n=%d (effective %d): Q²=%.4f±%.4f, EV=%.4f",
                n,
                n_eff,
                records[-1]["q2_mean"],
                records[-1]["q2_std"],
                records[-1]["explained_var_mean"],
            )

        self._fitted_range: List[int] = n_components_range
        self._results = pd.DataFrame(records).set_index("n_components")
        logger.info(
            "PCAOptimizer fitted: %d candidates, best Q² at n=%d",
            len(n_components_range),
            self.best_n_components("q2"),
        )
        return self

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_components_range(self) -> Optional[List[int]]:
        """The explicit range supplied at construction, or ``None`` for auto."""
        return self._n_components_range_arg

    @property
    def fitted_range_(self) -> List[int]:
        """The actual range of components evaluated after ``fit()``.

        When ``n_components_range=None`` was used this reflects the
        auto-detected upper bound derived from the data.
        """
        if not hasattr(self, "_fitted_range"):
            raise RuntimeError("Call fit(X) first.")
        return self._fitted_range

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    @property
    def results_(self) -> pd.DataFrame:
        """CV results DataFrame indexed by ``n_components``.

        Columns
        -------
        q2_mean:
            Mean PRESS-based Q² across folds.
        q2_std:
            Standard deviation of Q² across folds.
        explained_var_mean:
            Mean cumulative explained variance (training folds) across folds.
        """
        if self._results is None:
            raise RuntimeError("Call fit(X) first.")
        return self._results

    def best_n_components(
        self,
        metric: Literal["q2", "explained_var", "elbow"] = "elbow",
        threshold: float = 0.05,
        min_components: int = 2,
    ) -> int:
        """Return the recommended number of components.

        Parameters
        ----------
        metric:
            ``"elbow"`` (**default**) — first n ≥ *min_components* where the
            marginal Q² gain to n+1 is less than *threshold* (5 pp).  If
            every step exceeds the threshold the global maximum is returned.
            ``"q2"`` — n that maximises mean Q² (ignores threshold).
            ``"explained_var"`` — n that maximises mean training explained
            variance.
        threshold:
            Minimum Q² improvement (absolute, e.g. ``0.05`` = 5 pp) required
            to justify adding another component.  Only used for
            ``metric="elbow"``.
        min_components:
            Hard lower bound — the returned value is always ≥ this.
        """
        if metric == "elbow":
            q2 = self.results_["q2_mean"]
            for i in range(len(q2) - 1):
                n_curr = int(q2.index[i])
                if n_curr < min_components:
                    continue
                gain = float(q2.iloc[i + 1] - q2.iloc[i])
                if gain < threshold:
                    return n_curr
            # Every step exceeded threshold — return global max, floor at min
            return max(int(q2.idxmax()), min_components)
        col = "q2_mean" if metric == "q2" else "explained_var_mean"
        return max(int(self.results_[col].idxmax()), min_components)
