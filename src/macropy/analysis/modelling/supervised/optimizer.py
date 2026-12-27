"""ModelOptimizer — hyperparameter search with data-leakage-safe sklearn Pipeline.

Embedding the scaler *inside* a :class:`~sklearn.pipeline.Pipeline` ensures it
is re-fitted exclusively on each training split during cross-validation, so no
information from held-out folds leaks into the model.

Metrics
-------
R²
    Coefficient of determination on the full training set with the best
    estimator.  Measures goodness of fit.
Q²
    Cross-validated R² (PRESS-based predictive R²).  ``GridSearchCV`` and
    ``RandomizedSearchCV`` optimise this directly when ``scoring="r2"``.
    Q² < 0 indicates the model has no predictive power beyond the mean.
    For PLS-DA, Q² is computed on the one-hot dummy Y matrix in the
    standard chemometrics sense.

Cross-validation strategies
---------------------------
``"auto"``
    Selects ``RepeatedStratifiedKFold`` when *y* is categorical, otherwise
    ``RepeatedKFold``.  This is the recommended default.
``"kfold"``
    Repeated k-fold regardless of *y* type.
``"stratified_kfold"``
    Repeated stratified k-fold; falls back to ``"kfold"`` when *y* is
    continuous.

Example
-------
>>> from sklearn.cross_decomposition import PLSRegression
>>>
>>> opt = ModelOptimizer(
...     estimator=PLSRegression(),
...     n_components_range=range(2, 7),  # or None for auto
...     cv=5,
...     n_repeats=2,
... )
>>> result = opt.fit(X, y_labels)          # categorical y auto-encoded
>>> print(result.classes_)                  # ['CAN', 'DEU', ...]
>>> print(f"R²={result.r2_train:.3f}  Q²={result.q2:.3f}")
>>> result.cv_results.head()
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from logging import getLogger as setup_logger
from typing import Any, Dict, Iterable, List, Literal, Optional, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    RepeatedKFold,
    RepeatedStratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

__all__ = ["ModelOptimizer", "OptimizationResult"]

logger = setup_logger(__name__)


class _LabelAwareSplitter:
    """CV splitter that stratifies on stored *labels* regardless of the y
    passed by ``GridSearchCV`` / ``RandomizedSearchCV``.

    When ``encode_y=True`` the search passes the dummy matrix as *y* to every
    internal call including the CV splitter.  This wrapper intercepts those
    calls and substitutes the original label array so ``StratifiedKFold``
    receives proper class labels and can preserve class proportions.
    """

    def __init__(self, labels: np.ndarray, base_splitter) -> None:
        self._labels = np.asarray(labels)
        self._base = base_splitter

    def split(self, X, y=None, groups=None):
        # Ignore the y passed by GridSearchCV; use the captured labels.
        return self._base.split(X, self._labels, groups)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self._base.get_n_splits()


@dataclass
class OptimizationResult:
    """Results returned by :meth:`ModelOptimizer.fit`.

    Attributes
    ----------
    best_params : dict
        Best hyperparameters in Pipeline notation
        (e.g. ``{"scaler": RobustScaler(), "estimator__n_components": 3}``).
    best_estimator : sklearn Pipeline
        Fitted pipeline with the winning hyperparameters, ready for
        ``predict`` / ``transform``.
    r2_train : float
        R² of *best_estimator* on the **full** training data (goodness of fit).
    q2 : float
        Q² — mean cross-validated R² of the winning configuration across folds.
        For classifiers with ``encode_y=True``, this is the mean R² on the
        one-hot dummy Y matrix across folds (chemometrics Q²).
    q2_std : float
        Standard deviation of the per-fold Q² scores.
    cv_results : pandas.DataFrame
        Full search results sorted by ``mean_test_score`` descending.
        Contains one row per hyperparameter combination.
    classes\\_ : numpy.ndarray or None
        Class labels in the order used for dummy-matrix columns, when
        ``encode_y=True``.  ``None`` for continuous response.
        Use this to interpret the ``predict()`` output of ``best_estimator``:
        ``classes_[np.argmax(best_estimator.predict(X), axis=1)]``.
    """

    best_params: Dict[str, Any]
    best_estimator: Any  # sklearn Pipeline
    r2_train: float
    q2: float
    q2_std: float
    cv_results: pd.DataFrame = field(repr=False)
    classes_: Optional[np.ndarray] = field(default=None, repr=False)

    def best_n_components(
        self,
        param_key: str = "param_estimator__n_components",
        threshold: float = 0.05,
        min_components: int = 2,
    ) -> int:
        """Select n_components via the +threshold elbow rule on Q².

        For each candidate n (sorted ascending), take the **first** n where
        the marginal gain in Q² from n to n+1 is less than *threshold*
        (5 percentage points by default), subject to *min_components*.
        If every step exceeds the threshold, the n with the highest Q² is
        returned.

        When multiple scalers were searched the Q² for each n is the best
        (maximum) across all scaler configurations for that n.

        Parameters
        ----------
        param_key:
            Column name in ``cv_results`` that holds the n_components
            candidates.  Default matches the standard Pipeline notation
            ``"estimator__n_components"``.
        threshold:
            Minimum Q² improvement (absolute, e.g. 0.05 = 5 pp) required
            to justify adding another component.
        min_components:
            Hard lower bound — the returned value is always ≥ this.
        """
        if param_key not in self.cv_results.columns:
            raise KeyError(
                f"'{param_key}' not found in cv_results columns. "
                f"Available: {list(self.cv_results.columns)}"
            )
        q2_by_n = (
            self.cv_results.groupby(param_key)["mean_test_score"].max().sort_index()
        )
        best = max(int(q2_by_n.idxmax()), min_components)
        for i in range(len(q2_by_n) - 1):
            n_curr = int(q2_by_n.index[i])
            if n_curr < min_components:
                continue
            gain = float(q2_by_n.iloc[i + 1] - q2_by_n.iloc[i])
            if gain < threshold:
                return n_curr
        return best

    def summary_df(
        self,
        param_key: str = "param_estimator__n_components",
    ) -> "pd.DataFrame":
        """Return CV results as a display-ready DataFrame with renamed columns.

        Columns are renamed from sklearn pipeline notation to human-readable
        names: ``n_components``, ``Q²``, ``Q²_std``, ``R²_train``.

        Parameters
        ----------
        param_key:
            Column in ``cv_results`` holding the n_components candidates.
            Default matches the standard Pipeline notation.

        Returns
        -------
        pandas.DataFrame
        """
        cols = [param_key, "mean_test_score", "std_test_score", "mean_train_score"]
        available = [c for c in cols if c in self.cv_results.columns]
        return self.cv_results[available].rename(
            columns={
                param_key: "n_components",
                "mean_test_score": "Q²",
                "std_test_score": "Q²_std",
                "mean_train_score": "R²_train",
            }
        )


class ModelOptimizer:
    """Hyperparameter search with data-leakage-safe sklearn Pipeline.

    Parameters
    ----------
    estimator : sklearn estimator
        Unfitted sklearn estimator (e.g. ``PLSRegression()``, ``Ridge()``).
        Must implement ``fit``, ``predict`` / ``transform``, and ``score``.
    scaler : sklearn transformer or ``"passthrough"``, default ``None``
        Scaler applied leakage-free inside every CV fold (fit on the training
        split, transform both splits).  ``None`` uses
        :class:`~sklearn.preprocessing.StandardScaler` — the same default as
        :class:`PCAOptimizer` for a consistent pipeline.  Pass
        ``"passthrough"`` to skip scaling when *X* is already normalised.
    n_components_range : iterable of int, optional
        Candidate component counts to evaluate.  ``None`` (default) → auto:
        ``2 .. min(n_samples, n_features) - 1``.  Only used when
        ``param_grid=None``; otherwise *param_grid* takes precedence.
    param_grid : dict or list of dict, optional
        Full hyperparameter grid.  When ``None`` (default) the grid is built
        automatically from *n_components_range* as
        ``{"estimator__n_components": [...]}``.  The ``"scaler"`` key is no
        longer supported here — use the *scaler=* argument instead.
    cv : int, default 5
        Number of folds per repeat.
    n_repeats : int, default 2
        Number of times the k-fold CV is repeated.  More repeats give more
        stable Q² estimates.  Total CV splits = ``cv × n_repeats``.
    cv_strategy : {``"auto"``, ``"kfold"``, ``"stratified_kfold"``}, default ``"auto"``
        ``"auto"`` uses stratified splitting when *y* is categorical (string /
        object dtype), plain repeated k-fold otherwise.
    scoring : str, default ``"r2"``
        Scoring metric forwarded to ``GridSearchCV`` / ``RandomizedSearchCV``.
    search_strategy : {``"grid"``, ``"random"``}, default ``"grid"``
        ``"grid"`` → exhaustive :class:`~sklearn.model_selection.GridSearchCV`;
        ``"random"`` → :class:`~sklearn.model_selection.RandomizedSearchCV`
        sampling *n_iter* random combinations.
    n_iter : int, default 50
        Combinations to sample for ``search_strategy="random"``.
    """

    def __init__(
        self,
        estimator,
        scaler=None,
        n_components_range: Optional[Iterable[int]] = None,
        param_grid: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        cv: int = 5,
        n_repeats: int = 2,
        cv_strategy: Literal["auto", "kfold", "stratified_kfold"] = "auto",
        scoring: str = "r2",
        search_strategy: Literal["grid", "random"] = "grid",
        n_iter: int = 50,
        n_jobs: Optional[int] = 1,
        random_state: Optional[int] = 42,
    ) -> None:
        self._estimator = estimator
        self._scaler = deepcopy(scaler) if scaler is not None else StandardScaler()
        self._n_components_range = (
            list(n_components_range) if n_components_range is not None else None
        )
        self._param_grid = param_grid
        self._cv = cv
        self._n_repeats = n_repeats
        self._cv_strategy = cv_strategy
        self._scoring = scoring
        self._search_strategy = search_strategy
        self._n_iter = n_iter
        self._n_jobs = n_jobs
        self._random_state = random_state

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> OptimizationResult:
        """Run the hyperparameter search on *(X, y)*.

        Parameters
        ----------
        X : pandas.DataFrame
            Feature matrix — rows = samples (e.g. year or country×year),
            columns = indicators.  Must contain no NaNs.
        y : pandas.Series
            Response vector aligned with *X*.  May be continuous (R²/Q²)
            or categorical string/integer labels.  When ``encode_y=True``
            the labels are automatically one-hot encoded into a dummy matrix
            before being passed to the estimator.

        Returns
        -------
        OptimizationResult
            Container with best params, fitted pipeline, R², Q², full
            CV results, and (when ``encode_y=True``) the class labels.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not isinstance(y, pd.Series):
            raise TypeError("y must be a pandas Series.")
        if X.isna().any().any():
            raise ValueError("X contains NaN values — drop or impute before fitting.")

        X_arr = X.values.astype(float)
        y_arr = y.values
        n_samples, n_features = X_arr.shape

        # --- auto-detect categorical y → encode to one-hot dummy matrix ---
        is_categorical = y_arr.dtype.kind in ("U", "S", "O") or (
            y_arr.dtype.kind in ("i", "u")
            and len(np.unique(y_arr)) <= min(20, len(y_arr) // 2)
        )
        classes_: Optional[np.ndarray] = None
        y_fit: Any = y_arr
        if is_categorical:
            y_dummies = pd.get_dummies(pd.Series(y_arr), dtype=float)
            classes_ = y_dummies.columns.values.astype(str)
            y_fit = y_dummies.values
            logger.info(
                "ModelOptimizer: categorical y detected — dummy Y %s, classes=%s.",
                y_fit.shape,
                list(classes_),
            )

        # --- build param_grid (auto from n_components_range when None) ---
        param_grid = self._param_grid
        if param_grid is None:
            n_max = min(n_samples, n_features) - 1
            r = self._n_components_range or list(range(2, n_max + 1))
            param_grid = {"estimator__n_components": list(r)}
        # --- CV splitter (stratified on original labels when categorical) ---
        cv_splitter = self._build_cv_splitter(y_arr, is_categorical)

        pipeline = self._build_pipeline()
        searcher = self._build_searcher(pipeline, cv_splitter, param_grid)

        logger.info(
            "ModelOptimizer: %s search, cv=%d\u00d7%d, strategy=%s, scoring=%s, categorical=%s.",
            self._search_strategy,
            self._cv,
            self._n_repeats,
            self._cv_strategy,
            self._scoring,
            is_categorical,
        )
        searcher.fit(X_arr, y_fit)

        best_pipe = searcher.best_estimator_
        # R² — goodness of fit on the full (shuffled) training data
        r2_train = float(best_pipe.score(X_arr, y_fit))

        # Q² — mean CV score across folds for the winning configuration
        best_idx = searcher.best_index_
        q2 = float(searcher.best_score_)
        q2_std = float(searcher.cv_results_["std_test_score"][best_idx])

        cv_results = (
            pd.DataFrame(searcher.cv_results_)
            .sort_values("mean_test_score", ascending=False)
            .reset_index(drop=True)
        )

        result = OptimizationResult(
            best_params=searcher.best_params_,
            best_estimator=best_pipe,
            r2_train=round(r2_train, 4),
            q2=round(q2, 4),
            q2_std=round(q2_std, 4),
            cv_results=cv_results,
            classes_=classes_,
        )
        logger.info(
            "ModelOptimizer: best_params=%s | R²=%.4f | Q²=%.4f ± %.4f.",
            result.best_params,
            result.r2_train,
            result.q2,
            result.q2_std,
        )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> Pipeline:
        """Build a two-step Pipeline: fixed scaler → estimator."""
        return Pipeline(
            [("scaler", deepcopy(self._scaler)), ("estimator", self._estimator)]
        )

    def _build_cv_splitter(self, y_arr: np.ndarray, is_categorical: bool):
        """Return a RepeatedKFold or RepeatedStratifiedKFold splitter.

        For categorical *y* (auto-detected or ``cv_strategy="stratified_kfold"``
        requested) the splitter is wrapped in a :class:`_LabelAwareSplitter`
        so stratification always uses the original labels, even when the
        estimator receives a one-hot dummy matrix.
        """
        use_stratified = (
            self._cv_strategy == "auto" and is_categorical
        ) or self._cv_strategy == "stratified_kfold"
        if use_stratified and not is_categorical:
            logger.warning(
                "cv_strategy='stratified_kfold' requested but y appears "
                "continuous — falling back to RepeatedKFold."
            )
            use_stratified = False

        if use_stratified:
            base = RepeatedStratifiedKFold(n_splits=self._cv, n_repeats=self._n_repeats)
            return _LabelAwareSplitter(y_arr, base)
        return RepeatedKFold(n_splits=self._cv, n_repeats=self._n_repeats)

    def _build_searcher(self, pipeline: Pipeline, cv_splitter, param_grid):
        """Return a fitted-ready GridSearchCV or RandomizedSearchCV."""
        common: Dict[str, Any] = dict(
            estimator=pipeline,
            cv=cv_splitter,
            scoring=self._scoring,
            n_jobs=self._n_jobs,
            return_train_score=True,
        )
        if self._search_strategy == "random":
            return RandomizedSearchCV(
                **common,
                param_distributions=param_grid,
                n_iter=self._n_iter,
                random_state=self._random_state,
            )
        return GridSearchCV(**common, param_grid=param_grid)
