"""KMeansRegimes and HDBSCANRegimes — data-driven macro regime clustering.

Both classes accept the normalised feature matrix produced by
:class:`~macropy.analysis.transformation.FeatureMatrixPreparer` and
:class:`~macropy.analysis.transformation.Normalizer`, cluster the
observations, and expose the cluster assignments as a ``pd.Series``
indexed identically to the input matrix.

These serve as a data-driven complement to the rule-based
:class:`~macropy.analysis.RegimeDetector` taxonomy.  Rather
than pre-specifying four named phases, clustering lets the data reveal
its own regime structure — useful for cross-country or crisis-period
analysis where four fixed phases are insufficient.

``HDBSCANRegimes`` uses ``sklearn.cluster.HDBSCAN`` (scikit-learn ≥ 1.3,
a hard dependency of this package).  Falls back silently to
``KMeansRegimes(n_clusters=4)`` if the class is unexpectedly unavailable.

Example
-------
::

    from macropy.analysis.modelling.unsupervised import KMeansRegimes

    km = KMeansRegimes(n_clusters=4).fit(X_scaled)
    labels   = km.labels()             # Series: (country, year) → cluster int
    profiles = km.cluster_profiles()   # DataFrame: cluster × feature mean
"""

from __future__ import annotations

from logging import getLogger as setup_logger
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

__all__ = ["KMeansRegimes", "HDBSCANRegimes"]

logger = setup_logger(__name__)

# HDBSCAN is available in scikit-learn >= 1.3 (hard requirement of this package).
try:
    from sklearn.cluster import HDBSCAN as _HDBSCAN  # type: ignore[attr-defined]

    _HAS_HDBSCAN = True
except ImportError:  # pragma: no cover
    _HAS_HDBSCAN = False


# ===========================================================================
# KMeansRegimes
# ===========================================================================


class KMeansRegimes:
    """K-Means clustering of macro observations into data-driven regimes.

    Parameters
    ----------
    n_clusters:
        Number of clusters.  Default is 4 (mirrors the four rule-based phases
        but derived from the data rather than pre-specified rules).
    random_state:
        Seed for reproducibility.
    max_iter:
        Maximum K-Means iterations.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        random_state: int = 42,
        max_iter: int = 300,
    ) -> None:
        self._n = n_clusters
        self._random_state = random_state
        self._max_iter = max_iter
        self._km: Optional[KMeans] = None
        self._X_index: Optional[pd.Index] = None
        self._feature_names: Optional[List[str]] = None
        self._labels: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "KMeansRegimes":
        """Fit K-Means on *X* and store cluster assignments.

        Parameters
        ----------
        X:
            Scaled / normalised feature matrix.  Must contain no NaN values
            (use :class:`~macropy.analysis.transformation.Normalizer` and
            drop or impute missing rows first).

        Returns
        -------
        KMeansRegimes
            Self, for chaining.
        """
        self._check_input(X)
        self._X_index = X.index
        self._feature_names = list(X.columns)
        self._km = KMeans(
            n_clusters=self._n,
            random_state=self._random_state,
            max_iter=self._max_iter,
            n_init=10,
        )
        self._labels = self._km.fit_predict(X.values)
        logger.info(
            "KMeansRegimes fitted: %d clusters, inertia=%.2f, n_obs=%d.",
            self._n,
            float(self._km.inertia_),
            len(X),
        )
        return self

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def labels(self) -> pd.Series:
        """Cluster assignments indexed like the input *X*.

        Returns
        -------
        pandas.Series
            Values: integer cluster labels (0 … n_clusters−1).
            Name: ``"regime_cluster"``.
        """
        self._require_fit("labels")
        return pd.Series(
            self._labels,
            index=self._X_index,
            name="regime_cluster",
            dtype=int,
        )

    def cluster_profiles(self) -> pd.DataFrame:
        """Per-cluster centroids as a feature-mean table.

        Returns
        -------
        pandas.DataFrame
            Shape: (n_clusters, n_features).
            Index: cluster integers (0 … n_clusters−1).
            Columns: feature names from the fitted *X*.
        """
        self._require_fit("cluster_profiles")
        return pd.DataFrame(
            self._km.cluster_centers_,  # type: ignore[union-attr]
            columns=self._feature_names,
        )

    @property
    def inertia_(self) -> float:
        """Within-cluster sum of squared distances (set after ``fit()``)."""
        self._require_fit("inertia_")
        return float(self._km.inertia_)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_input(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if X.isna().any().any():
            raise ValueError(
                "X contains NaN values. "
                "Impute or drop missing rows before clustering."
            )

    def _require_fit(self, name: str) -> None:
        if self._km is None:
            raise RuntimeError(f"Call fit() before accessing {name}.")


# ===========================================================================
# HDBSCANRegimes
# ===========================================================================


class HDBSCANRegimes:
    """HDBSCAN density-based clustering of macro observations.

    HDBSCAN discovers the number of clusters automatically and assigns
    low-density observations to a noise cluster (label ``-1``).  It is
    particularly suited to macro data where regime boundaries are irregular
    and cluster sizes are unequal.

    Uses ``sklearn.cluster.HDBSCAN`` (scikit-learn ≥ 1.3).  Falls back
    silently to :class:`KMeansRegimes` with ``n_clusters=4`` if the class
    is unavailable.

    Parameters
    ----------
    min_cluster_size:
        Minimum number of observations for a group to qualify as a cluster
        rather than noise.  Default is 5.
    min_samples:
        Passed to HDBSCAN.  ``None`` defaults to ``min_cluster_size``.
    cluster_selection_method:
        ``"eom"`` (excess of mass, default) or ``"leaf"``.
    """

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: Optional[int] = None,
        cluster_selection_method: str = "eom",
    ) -> None:
        self._min_cluster_size = min_cluster_size
        self._min_samples = min_samples
        self._csm = cluster_selection_method
        self._clusterer = None
        self._fallback_km: Optional[KMeansRegimes] = None
        self._X: Optional[pd.DataFrame] = None
        self._X_index: Optional[pd.Index] = None
        self._feature_names: Optional[List[str]] = None
        self._labels: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame) -> "HDBSCANRegimes":
        """Fit HDBSCAN on *X*.

        Falls back to :class:`KMeansRegimes` (``n_clusters=4``) if
        ``sklearn.cluster.HDBSCAN`` is unavailable.

        Parameters
        ----------
        X:
            Scaled feature matrix (no NaN).

        Returns
        -------
        HDBSCANRegimes
            Self, for chaining.
        """
        self._check_input(X)
        self._X_index = X.index
        self._feature_names = list(X.columns)
        self._X = X

        if not _HAS_HDBSCAN:
            logger.warning(
                "HDBSCANRegimes: sklearn.cluster.HDBSCAN unavailable "
                "(requires scikit-learn >= 1.3) — falling back to "
                "KMeansRegimes(n_clusters=4)."
            )
            self._fallback_km = KMeansRegimes(n_clusters=4).fit(X)
            self._labels = self._fallback_km._labels
            return self

        ms = self._min_samples or self._min_cluster_size
        self._clusterer = _HDBSCAN(
            min_cluster_size=self._min_cluster_size,
            min_samples=ms,
            cluster_selection_method=self._csm,
        )
        self._labels = self._clusterer.fit_predict(X.values)
        n_clusters = max(0, int(np.max(self._labels)) + 1)
        noise_n = int(np.sum(self._labels == -1))
        logger.info(
            "HDBSCANRegimes fitted: %d clusters, %d noise obs (%.1f%%), n_obs=%d.",
            n_clusters,
            noise_n,
            100.0 * noise_n / len(X),
            len(X),
        )
        return self

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def labels(self) -> pd.Series:
        """Cluster assignments indexed like the input *X*.

        Noise observations receive label ``-1``.

        Returns
        -------
        pandas.Series
            Values: integer cluster labels (``-1`` = noise, 0 … k−1).
            Name: ``"regime_cluster"``.
        """
        self._require_fit("labels")
        return pd.Series(
            self._labels,
            index=self._X_index,
            name="regime_cluster",
            dtype=int,
        )

    def cluster_profiles(self) -> pd.DataFrame:
        """Per-cluster mean feature values (noise cluster excluded).

        Returns
        -------
        pandas.DataFrame
            Shape: (n_non_noise_clusters, n_features).
            Index: integer cluster labels (≥ 0).
            Columns: feature names from the fitted *X*.
        """
        self._require_fit("cluster_profiles")
        if self._fallback_km is not None:
            return self._fallback_km.cluster_profiles()
        lbl_series = pd.Series(self._labels, index=self._X_index, dtype=int)
        non_noise_idx = lbl_series[lbl_series >= 0].index
        groups = (
            self._X.loc[non_noise_idx]  # type: ignore[union-attr]
            .groupby(lbl_series.loc[non_noise_idx])
            .mean()
        )
        groups.index.name = "cluster"
        return groups

    @property
    def noise_fraction_(self) -> float:
        """Fraction of observations assigned to the noise cluster (label -1)."""
        self._require_fit("noise_fraction_")
        return float(np.mean(self._labels == -1))

    @property
    def n_clusters_(self) -> int:
        """Number of discovered clusters (noise cluster excluded)."""
        self._require_fit("n_clusters_")
        return max(0, int(np.max(self._labels)) + 1)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_input(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if X.isna().any().any():
            raise ValueError(
                "X contains NaN values. "
                "Impute or drop missing rows before clustering."
            )

    def _require_fit(self, name: str) -> None:
        if self._labels is None:
            raise RuntimeError(f"Call fit() before accessing {name}.")
