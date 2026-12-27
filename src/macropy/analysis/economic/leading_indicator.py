"""Composite Leading Indicator of phase risk.

Combines multiple binary recession-probability signals (one per indicator)
into a single composite score, with signals weighted by their out-of-sample
Brier score estimated via a simple walk-forward evaluation loop.

Classes
-------
CompositeLeadingIndicator
    Fit weighted composite across indicators and horizons.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from macropy.analysis.economic.vulnerability import RecessionProbability
from macropy.config.analysis.config_analysis import (
    LEADING_INDICATORS,
    RECESSION_THRESHOLD,
)

logger = logging.getLogger(__name__)

__all__ = ["CompositeLeadingIndicator"]

_AREA = "REF_AREA"
_TIME = "TIME_PERIOD"


class CompositeLeadingIndicator:
    """Weighted average of per-indicator phase-probability signals.

    For each indicator in *indicators* and each horizon in *horizons* a
    :class:`~macropy.analysis.RecessionProbability` model is
    fitted.  Out-of-sample Brier scores are estimated via a simple expanding-
    window back-test (minimum training years = *min_train*).  The composite
    score is the Brier-score-weighted average of individual probabilities::

        weight_i = (1 − BS_i) / Σ (1 − BS_j)   for j with finite BS

    High-accuracy signals (low Brier score) receive higher weight.

    When ``multiclass=False`` (default) the composite output is a scalar
    ``composite_score`` column representing the weighted probability of
    recession.  When ``multiclass=True`` the output contains one column per
    phase (e.g. ``expansion``, ``recession``, ``recovery``, ``slowdown``).
    The Brier score is then the **multi-class Brier score** (mean of
    per-phase squared errors), sometimes called the Brier multi-category score::

        BS_i = (1/T) * Σ_t Σ_k (p_{tki} − 1_{y_t=k})^2 / K

    Parameters
    ----------
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel.
    indicators:
        Predictor column names.  Defaults to :data:`LEADING_INDICATORS`.
    horizons:
        Forecast horizons in years (default ``[1, 2, 3]``).
    min_train:
        Minimum number of years in the expanding training window when
        estimating Brier scores.  Default 10.
    model:
        ``"logit"`` (default) or ``"probit"``.
    threshold:
        Composite score above which a recession alert is raised (used only
        in :meth:`alerts`).  Default :data:`RECESSION_THRESHOLD`.
    multiclass:
        When ``True``, predict a distribution over *all* phases rather than
        the binary recession flag.  Default ``False``.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        indicators: Optional[Sequence[str]] = None,
        horizons: Optional[Sequence[int]] = None,
        min_train: int = 10,
        model: str = "logit",
        threshold: float = RECESSION_THRESHOLD,
        multiclass: bool = False,
    ) -> None:
        self._panel = panel
        self._indicators = list(indicators or LEADING_INDICATORS)
        self._horizons = list(horizons or [1, 2, 3])
        self._min_train = min_train
        self._model_type = model
        self._threshold = threshold
        self._multiclass = multiclass
        self._fitted = False
        # results after fit(): (indicator, horizon) → RecessionProbability
        self._models: Dict[tuple, RecessionProbability] = {}
        # brier_scores[(indicator, horizon)] = pooled mean Brier score
        self._brier_scores: Dict[tuple, float] = {}
        # phase labels discovered at fit time (multiclass only)
        self._phase_labels: List[str] = []

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, regimes: pd.Series) -> "CompositeLeadingIndicator":
        """Fit indicator models and estimate weights via Brier-score back-test.

        Parameters
        ----------
        regimes:
            MultiIndex Series ``(REF_AREA, TIME_PERIOD)`` → phase label, as
            returned by :meth:`RegimeDetector.detect_multivariate`.

        Returns
        -------
        CompositeLeadingIndicator
            Self, for chaining.
        """
        panel = self._panel
        if self._multiclass:
            self._phase_labels = sorted(
                {str(v) for v in regimes.values if str(v) != "unknown"}
            )
        for indicator in self._indicators:
            if indicator not in panel.columns:
                logger.warning(
                    "CompositeLeadingIndicator: indicator '%s' not in panel — skipped.",
                    indicator,
                )
                continue
            # Sub-panel with only this single indicator (+ any columns needed for alignment)
            sub_panel = panel[[indicator]].dropna()
            for h in self._horizons:
                key = (indicator, h)
                rp = RecessionProbability(
                    sub_panel,
                    leading_indicators=[indicator],
                    horizon=h,
                    model=self._model_type,
                    multiclass=self._multiclass,
                )
                rp.fit(regimes)
                self._models[key] = rp
                bs = self._estimate_brier(sub_panel, regimes, indicator, h)
                self._brier_scores[key] = bs
                logger.debug("CLI: indicator=%s h=%d  Brier=%.4f", indicator, h, bs)

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, horizon: Optional[int] = None) -> pd.DataFrame:
        """Return composite phase-probability scores.

        Parameters
        ----------
        horizon:
            Horizon to score.  When ``None`` the first entry in
            ``self.horizons`` is used (typically h=1).

        Returns
        -------
        pd.DataFrame
            MultiIndex ``(REF_AREA, TIME_PERIOD)`` with columns:

            Binary mode (``multiclass=False``):

            * ``composite_score``    — weighted average recession probability ∈ [0, 1]
            * ``{indicator}_score``  — individual recession probabilities
            * ``{indicator}_weight`` — normalised weight used for that indicator

            Multiclass mode (``multiclass=True``):

            * ``{phase}``            — weighted average probability for each phase
            * ``{indicator}_weight`` — normalised weight used for that indicator
        """
        self._check_fitted()
        h = horizon or self._horizons[0]

        # Gather individual probability DataFrames for this horizon
        indicator_proba: Dict[str, pd.DataFrame] = {}
        weights: Dict[str, float] = {}
        for indicator in self._indicators:
            key = (indicator, h)
            if key not in self._models:
                continue
            rp = self._models[key]
            try:
                prob_df = rp.predict_proba()
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue
            if prob_df.empty:
                continue
            indicator_proba[indicator] = prob_df
            bs = self._brier_scores.get(key, 0.5)
            weights[indicator] = max(0.0, 1.0 - bs)

        if not indicator_proba:
            idx = pd.MultiIndex.from_tuples([], names=[_AREA, _TIME])
            if self._multiclass:
                return pd.DataFrame(index=idx, columns=self._phase_labels)
            return pd.DataFrame({"composite_score": []}, index=idx)

        # Normalise weights
        total_w = sum(weights.values())
        if total_w == 0:
            norm_w = {k: 1.0 / len(weights) for k in weights}
        else:
            norm_w = {k: v / total_w for k, v in weights.items()}

        if self._multiclass:
            # --- Multiclass composite ---
            # Each rp.predict_proba() has columns = phase labels
            # Weighted average per phase across indicators
            phases = self._phase_labels
            composite_parts: List[pd.DataFrame] = []
            for ind, prob_df in indicator_proba.items():
                w = norm_w.get(ind, 0.0)
                # Only keep known phase columns; add missing phases as 0
                df_ph = prob_df.reindex(columns=phases).fillna(0.0)
                composite_parts.append(df_ph * w)
            composite_df = composite_parts[0].copy()
            for part in composite_parts[1:]:
                composite_df = composite_df.add(part, fill_value=0.0)
            composite_df = composite_df.round(4)
            for ind, w in norm_w.items():
                composite_df[f"{ind}_weight"] = round(w, 4)
            return composite_df.sort_index()
        else:
            # --- Binary composite (original logic) ---
            indicator_probs: Dict[str, pd.Series] = {
                ind: df["recession_prob"] for ind, df in indicator_proba.items()
            }
            prob_df_all = pd.concat(indicator_probs.values(), axis=1, join="outer")
            prob_df_all.columns = list(indicator_probs.keys())

            composite = pd.Series(0.0, index=prob_df_all.index)
            for ind, w in norm_w.items():
                if ind in prob_df_all.columns:
                    composite += w * prob_df_all[ind].fillna(0.0)

            result = prob_df_all.copy()
            result.columns = [f"{c}_score" for c in result.columns]
            result["composite_score"] = composite.round(4)
            for ind, w in norm_w.items():
                result[f"{ind}_weight"] = round(w, 4)

            return result.sort_index()

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def horizons(self) -> List[int]:
        """Forecast horizons configured at construction."""
        return list(self._horizons)

    @property
    def indicators(self) -> List[str]:
        """Indicator codes used."""
        return list(self._indicators)

    def weights(self, horizon: Optional[int] = None) -> pd.Series:
        """Return normalised indicator weights for a given horizon.

        Parameters
        ----------
        horizon:
            Horizon year.  Defaults to the first entry in :attr:`horizons`.

        Returns
        -------
        pd.Series
            Index = indicator names, values = normalised weights ∈ [0, 1].
        """
        self._check_fitted()
        h = horizon or self._horizons[0]
        raw = {
            ind: max(0.0, 1.0 - self._brier_scores[(ind, h)])
            for ind in self._indicators
            if (ind, h) in self._brier_scores
        }
        total = sum(raw.values())
        if total == 0:
            return pd.Series({k: 1.0 / len(raw) for k in raw})
        return pd.Series({k: v / total for k, v in raw.items()})

    def brier_scores(self, horizon: Optional[int] = None) -> pd.Series:
        """Return per-indicator Brier scores estimated during back-test.

        Parameters
        ----------
        horizon:
            Horizon year.  Defaults to first entry in :attr:`horizons`.

        Returns
        -------
        pd.Series
            Index = indicator names, values = Brier scores ∈ [0, 1].
        """
        self._check_fitted()
        h = horizon or self._horizons[0]
        return pd.Series(
            {
                ind: self._brier_scores[(ind, h)]
                for ind in self._indicators
                if (ind, h) in self._brier_scores
            }
        )

    def alerts(self, horizon: Optional[int] = None) -> pd.DataFrame:
        """Return rows with elevated recession risk above the threshold.

        In binary mode (``multiclass=False``), returns rows where
        ``composite_score >= threshold``.

        In multiclass mode (``multiclass=True``), returns rows where
        ``recession >= threshold``.

        Parameters
        ----------
        horizon:
            Horizon to evaluate.  Defaults to first entry in :attr:`horizons`.

        Returns
        -------
        pd.DataFrame
            Subset of :meth:`predict` output.
        """
        scores = self.predict(horizon=horizon)
        if self._multiclass:
            col = "recession" if "recession" in scores.columns else scores.columns[0]
            return scores[scores[col] >= self._threshold]
        return scores[scores["composite_score"] >= self._threshold]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _estimate_brier(
        self,
        sub_panel: pd.DataFrame,
        regimes: pd.Series,
        indicator: str,
        horizon: int,
    ) -> float:
        """Expanding-window walk-forward Brier score estimation.

        For binary mode: standard Brier score on the recession class.
        For multiclass mode: mean per-phase squared error (multi-category
        Brier score), normalised by the number of phases K so the scale
        stays ∈ [0, 1] and is comparable to the binary case.
        """
        years = sorted(sub_panel.index.get_level_values(1).unique())
        if len(years) < self._min_train + horizon + 1:
            return 0.5  # fallback: uninformative weight

        brier_list: list[float] = []
        phases = self._phase_labels if self._multiclass else None
        for t_idx in range(self._min_train, len(years) - horizon):
            train_years = years[:t_idx]
            pred_year = years[t_idx]  # X at t → model predicts phase/recession at t + h
            actual_idx = t_idx + horizon
            if actual_idx >= len(years):
                continue
            actual_year = years[actual_idx]  # actual phase label h steps ahead

            train_mask = sub_panel.index.get_level_values(1).isin(train_years)
            train_panel = sub_panel[train_mask]
            if train_panel.empty:
                continue

            # Out-of-sample prediction panel: features at pred_year only
            pred_mask = sub_panel.index.get_level_values(1) == pred_year
            pred_panel = sub_panel[pred_mask]
            if pred_panel.empty:
                continue

            rp_fold = RecessionProbability(
                train_panel,
                leading_indicators=[indicator],
                horizon=horizon,
                model=self._model_type,
                multiclass=self._multiclass,
            )
            try:
                rp_fold.fit(regimes)
                pred_df = rp_fold.predict_proba(new_panel=pred_panel)
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue

            if pred_df.empty:
                continue

            # Actual label h steps ahead
            actual_mask = regimes.index.get_level_values(1) == actual_year
            y_true = regimes[actual_mask]

            if self._multiclass and phases:
                K = len(phases)
                for country, _yr in pred_df.index:
                    try:
                        y_label = str(y_true.loc[(country, actual_year)])
                        row_probs = pred_df.loc[(country, _yr)]
                        # one-hot indicator for actual label
                        sq_err = sum(
                            (
                                float(row_probs.get(ph, 0.0))
                                - (1.0 if ph == y_label else 0.0)
                            )
                            ** 2
                            for ph in phases
                        )
                        brier_list.append(sq_err / K)
                    except (KeyError, TypeError):
                        continue
            else:
                # binary
                prob_series = pred_df["recession_prob"]
                for country, _yr in prob_series.index:
                    try:
                        p_val = float(prob_series.loc[(country, _yr)])
                        if np.isnan(p_val):
                            # Model fold produced NaN (e.g. zero-variance features after
                            # StandardScaler on a short training window).  Treat as
                            # maximum-uncertainty prediction so the fold is penalised
                            # rather than silently discarded.
                            p_val = 0.5
                        actual_val = y_true.get((country, actual_year))
                        if actual_val is None or pd.isna(actual_val):
                            continue
                        y_val = 1.0 if str(actual_val) == "recession" else 0.0
                        brier_list.append((p_val - y_val) ** 2)
                    except (KeyError, TypeError, AttributeError):
                        continue

        valid = [b for b in brier_list if not np.isnan(b)]
        return float(np.mean(valid)) if valid else 0.5

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit(regimes) before predict().")
