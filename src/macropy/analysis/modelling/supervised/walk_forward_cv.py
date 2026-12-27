"""WalkForwardCV — time-series-safe walk-forward cross-validation.

Standard k-fold CV shuffles the temporal order, causing future data to leak
into training folds.  Walk-forward CV preserves time ordering: the training
set is always a contiguous prefix of the data and the test set is the
immediately following block.

Two strategies are supported:

``"expanding"``
    Training window grows from ``min_train`` observations to the full history.
    Each step adds ``step`` periods to the training set and predicts the next
    ``horizon`` periods.  This is the standard strategy for economic panels.

``"rolling"``
    Training window is fixed at ``train_window`` years.  The entire window
    slides forward ``step`` periods at each fold.  Useful when structural breaks
    make early data less relevant.

The CV operates **over calendar years** so that all countries share the same
train/test split at each fold — preserving the panel structure.

Metrics returned per fold
--------------------------
``rmse``    Root mean squared error.
``mae``     Mean absolute error.
``r2``      Coefficient of determination (R²).  Can be negative.
``mape``    Mean absolute percentage error (skips near-zero observations).
``n_test``  Number of non-NaN test observations.

Example
-------
>>> from sklearn.linear_model import Ridge
>>> from macropy.analysis.modelling.supervised import WalkForwardCV
>>>
>>> cv = WalkForwardCV(
...     panel=store.actuals,
...     target="NGDP_RPCH",
...     features=["GGXWDG_NGDP", "BCA_NGDPD", "LUR", "PCPIPCH"],
...     min_train=10,
...     horizon=1,
...     strategy="expanding",
... )
>>> result = cv.run(Ridge(alpha=1.0))
>>> print(result.metrics)
>>> print(result.oos_predictions.head())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from logging import getLogger as setup_logger
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone

from macropy.analysis.economic.frequency import infer_panel_frequency
from macropy.config.analysis.config_schema import PANEL_SCHEMA
from macropy.data.core.availability import apply_release_lags

__all__ = ["WalkForwardCV", "WalkForwardResult"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]


@dataclass
class WalkForwardResult:
    """Results from a walk-forward cross-validation run.

    Attributes
    ----------
    metrics : pandas.DataFrame
        Per-fold metrics.  Columns: ``fold``, ``train_end``, ``test_start``,
        ``test_end``, ``rmse``, ``mae``, ``r2``, ``mape``, ``n_test``.
    oos_predictions : pandas.DataFrame
        Out-of-sample predictions aligned with the panel index.  Columns:
        ``y_true``, ``y_pred``.
    mean_metrics : pandas.Series
        Mean of each metric across folds (excluding folds with no data).
    """

    metrics: pd.DataFrame
    oos_predictions: pd.DataFrame
    mean_metrics: pd.Series = field(repr=False)

    def summary(self) -> str:
        """Return a formatted summary string."""
        rows = [
            "WalkForwardCV summary",
            f"  Folds   : {len(self.metrics)}",
            f"  RMSE    : {self.mean_metrics.get('rmse', float('nan')):.4f}",
            f"  MAE     : {self.mean_metrics.get('mae', float('nan')):.4f}",
            f"  R²      : {self.mean_metrics.get('r2', float('nan')):.4f}",
            f"  MAPE    : {self.mean_metrics.get('mape', float('nan')):.2f} %",
        ]
        return "\n".join(rows)

    def styled_metrics(self) -> "pd.io.formats.style.Styler":
        """Return a styled per-fold metrics table for notebook display."""
        fmt: dict = {}
        cols = self.metrics.columns.tolist()
        if "rmse" in cols:
            fmt["rmse"] = "{:.4f}"
        if "mae" in cols:
            fmt["mae"] = "{:.4f}"
        if "r2" in cols:
            fmt["r2"] = "{:.3f}"
        if "mape" in cols:
            fmt["mape"] = "{:.2%}"
        gradient_cols = [c for c in ["rmse", "mae"] if c in cols]
        styler = self.metrics.style.format(fmt).set_caption(
            "Walk-forward CV — per-fold metrics"
        )
        if gradient_cols:
            styler = styler.background_gradient(
                subset=gradient_cols, cmap="YlOrRd", axis=None
            )
        return styler


class WalkForwardCV:
    """Time-series-safe walk-forward cross-validation over a MultiIndex panel.

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    target:
        Column to predict (dependent variable).
    features:
        Feature columns.  All must be present in *panel*.
    min_train:
        Minimum number of years in the initial training set.
    horizon:
        Number of test periods per fold (look-ahead).  Default 1.
    step:
        Number of years the training window advances between folds.  Default 1.
    strategy:
        ``"expanding"`` (default) or ``"rolling"``.
    train_window:
        Fixed training window in years (only used when ``strategy="rolling"``).

    Raises
    ------
    ValueError
        If *target* or any of *features* are missing from *panel*, or if there
        are not enough years to form at least one fold.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        target: str,
        features: Sequence[str],
        min_train: int = 10,
        horizon: int = 1,
        step: int = 1,
        strategy: Literal["expanding", "rolling"] = "expanding",
        train_window: Optional[int] = None,
        release_lags: Optional[Mapping[str, int]] = None,
        default_release_lag: int = 0,
    ) -> None:
        self._validate(panel, target, features)
        self._panel = panel
        self._target = target
        self._features = list(features)
        self._min_train = min_train
        self._horizon = horizon
        self._step = step
        self._strategy = strategy
        self._train_window = train_window
        self._release_lags = dict(release_lags or {})
        self._default_release_lag = default_release_lag
        self._frequency = infer_panel_frequency(panel)
        self._years = sorted(panel.index.get_level_values(1).unique())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, estimator, **fit_kwargs) -> WalkForwardResult:
        """Execute the walk-forward CV and return results.

        Parameters
        ----------
        estimator:
            An sklearn-compatible estimator with ``fit(X, y)`` and
            ``predict(X)`` methods.  A fresh clone is made for every fold so
            the estimator's state is never shared across folds.
        **fit_kwargs:
            Additional keyword arguments forwarded to ``estimator.fit()``.

        Returns
        -------
        WalkForwardResult
            Contains per-fold metrics and a concatenated OOS prediction
            DataFrame.
        """
        splits = self._make_splits()
        if not splits:
            unit = "years" if self._frequency == "A" else "quarters"
            raise ValueError(
                f"Not enough {unit} to form any fold. "
                f"Need at least {self._min_train + self._horizon} {unit}; "
                f"panel has {len(self._years)}."
            )

        fold_records: List[Dict[str, Any]] = []
        oos_parts: List[pd.DataFrame] = []

        for fold_idx, (train_years, test_years) in enumerate(splits):
            X_train, y_train = self._slice(
                train_years, as_of=train_years[-1] if self._release_lags else None
            )
            X_test, y_test = self._slice(test_years)

            if len(X_train) < 2 or len(X_test) == 0:
                logger.debug(
                    "WalkForwardCV fold %d: skipped (insufficient data).", fold_idx
                )
                continue

            est = clone(estimator)
            try:
                est.fit(X_train, y_train, **fit_kwargs)
                y_pred = pd.Series(est.predict(X_test), index=X_test.index)
            except Exception as exc:
                logger.warning("WalkForwardCV fold %d failed: %s", fold_idx, exc)
                continue

            metrics = self._score(y_test, y_pred)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "train_end": train_years[-1],
                    "test_start": test_years[0],
                    "test_end": test_years[-1],
                    **metrics,
                }
            )

            oos = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
            oos_parts.append(oos)

            logger.debug(
                "WalkForwardCV fold %d: train=%s-%s, test=%s-%s, RMSE=%.4f, R²=%.4f",
                fold_idx,
                train_years[0],
                train_years[-1],
                test_years[0],
                test_years[-1],
                metrics["rmse"],
                metrics["r2"],
            )

        if not fold_records:
            empty_metrics = pd.DataFrame(
                columns=[
                    "fold",
                    "train_end",
                    "test_start",
                    "test_end",
                    "rmse",
                    "mae",
                    "r2",
                    "mape",
                    "n_test",
                ]
            )
            empty_oos = pd.DataFrame(columns=["y_true", "y_pred"])
            return WalkForwardResult(
                metrics=empty_metrics,
                oos_predictions=empty_oos,
                mean_metrics=pd.Series(dtype=float),
            )

        metrics_df = pd.DataFrame(fold_records)
        oos_df = pd.concat(oos_parts).sort_index()
        mean_m = metrics_df[["rmse", "mae", "r2", "mape"]].mean()

        logger.info(
            "WalkForwardCV complete: %d folds, mean RMSE=%.4f, mean R²=%.4f.",
            len(fold_records),
            float(mean_m.get("rmse", float("nan"))),
            float(mean_m.get("r2", float("nan"))),
        )
        return WalkForwardResult(
            metrics=metrics_df, oos_predictions=oos_df, mean_metrics=mean_m
        )

    def splits(self) -> List[tuple]:
        """Return the list of ``(train_years, test_years)`` tuples without running."""
        return self._make_splits()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_splits(self) -> List[tuple]:
        years = self._years
        n = len(years)
        splits = []
        start = 0
        train_end = self._min_train

        while train_end + self._horizon <= n:
            if self._strategy == "expanding":
                train_slice = years[start:train_end]
            else:  # rolling
                tw = self._train_window or self._min_train
                win_start = max(0, train_end - tw)
                train_slice = years[win_start:train_end]

            test_slice = years[train_end : train_end + self._horizon]
            splits.append((train_slice, test_slice))
            train_end += self._step

        return splits

    def _slice(self, years, as_of=None) -> tuple[pd.DataFrame, pd.Series]:
        """Extract X, y for the given year set; drop rows with NaN in features or target."""
        mask = self._panel.index.get_level_values(1).isin(years)
        sub = self._panel.loc[mask, self._features + [self._target]]
        if as_of is not None:
            sub = apply_release_lags(
                sub,
                as_of,
                self._release_lags,
                default_lag=self._default_release_lag,
            )
        sub = sub.dropna()
        X = sub[self._features]
        y = sub[self._target]
        return X, y

    def _score(self, y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
        valid = y_true.notna() & y_pred.notna()
        yt = y_true[valid].values.astype(float)
        yp = y_pred[valid].values.astype(float)
        n = len(yt)
        if n == 0:
            return {
                "rmse": float("nan"),
                "mae": float("nan"),
                "r2": float("nan"),
                "mape": float("nan"),
                "n_test": 0,
            }

        residuals = yt - yp
        rmse = float(np.sqrt(np.mean(residuals**2)))
        mae = float(np.mean(np.abs(residuals)))

        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")

        # MAPE: skip observations where |y_true| < 1e-6
        mask_nz = np.abs(yt) > 1e-6
        mape = (
            float(np.mean(np.abs(residuals[mask_nz] / yt[mask_nz]))) * 100
            if mask_nz.any()
            else float("nan")
        )

        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "mape": round(mape, 4),
            "n_test": n,
        }

    def _validate(
        self, panel: pd.DataFrame, target: str, features: Sequence[str]
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "WalkForwardCV expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        missing = [c for c in list(features) + [target] if c not in panel.columns]
        if missing:
            raise ValueError(f"Columns not found in panel: {missing}")
