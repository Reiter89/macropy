"""PipelineBacktest — walk-forward backtest for the full ``predict_cycle()`` pipeline.

For each fold the backtest:

1. Slices the actuals panel to a training window (expanding or rolling).
2. Calls ``CycleSuggestionEngine.predict_cycle()`` over the forecast horizon to
   obtain predicted phase labels and phase probabilities.
3. Derives *realised* phases for the hold-out period using
   ``RegimeDetector.detect_multivariate()`` applied to the full actuals panel.
4. Scores each ``(country, horizon-year)`` observation on:

   * **Phase accuracy** — predicted ``phase_label`` == actual phase label.
   * **Brier score** — $(1 - \\hat{p}_{\\text{actual}})^2$ where
     $\\hat{p}_{\\text{actual}}$ is the predicted probability assigned to the
     actual phase.  Smaller is better; perfect forecast = 0.
   * **Recession hit-rate** — among actual recession years, fraction where
     ``recession_prob > recession_threshold`` (default 0.5).
   * **Recession false-alarm rate** — among actual *non*-recession years,
     fraction flagged as recession.

Results are aggregated per fold, per years-ahead horizon, and per country.

Example
-------
>>> from macropy import CycleSuggestionEngine
>>> from macropy.analysis.modelling.supervised import PipelineBacktest
>>>
>>> engine = CycleSuggestionEngine()
>>> bt = PipelineBacktest(engine=engine, panel=master.enriched, min_train=15, horizon=3)
>>> result = bt.run()
>>> print(result.summary())
>>> result.metrics.head()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from logging import getLogger as setup_logger
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Mapping, Optional

import numpy as np
import pandas as pd

from macropy.analysis.economic.frequency import (
    ANALYSIS_DEFAULTS,
    infer_panel_frequency,
    period_distance,
)
from macropy.data.core.availability import apply_release_lags

if TYPE_CHECKING:
    from macropy.analysis.suggestion.cycle_suggestion_engine import (
        CycleSuggestionEngine,
    )

__all__ = ["PipelineBacktest", "PipelineBacktestResult"]

logger = setup_logger(__name__)

_PHASE_PROB_COLS = (
    "expansion_prob",
    "overheating_prob",
    "stagflation_prob",
    "recession_prob",
    "recovery_prob",
)
_PHASE_TO_PROB_COL: Dict[str, str] = {
    "expansion": "expansion_prob",
    "overheating": "overheating_prob",
    "stagflation": "stagflation_prob",
    "recession": "recession_prob",
    "recovery": "recovery_prob",
}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class PipelineBacktestResult:
    """Results from a :class:`PipelineBacktest` run.

    Attributes
    ----------
    metrics : pandas.DataFrame
        Per-fold aggregate statistics.  Columns: ``fold``, ``train_end``,
        ``test_start``, ``test_end``, ``phase_accuracy``, ``brier_score``,
        ``recession_hit_rate``, ``recession_false_alarm_rate``, ``n_obs``.
    by_horizon : pandas.DataFrame
        Metrics broken down by *years_ahead* (1, 2, …, horizon).
        Columns: ``years_ahead``, ``phase_accuracy``, ``brier_score``,
        ``recession_hit_rate``, ``n_obs``.
    by_country : pandas.DataFrame
        Metrics broken down by ``REF_AREA``.
        Columns: ``REF_AREA``, ``phase_accuracy``, ``brier_score``,
        ``recession_hit_rate``, ``n_obs``.
    by_country_horizon : pandas.DataFrame
        Metrics by country and forecast horizon.  In addition to the usual
        accuracy and Brier metrics, includes ``mean_predicted_confidence`` and
        ``calibration_gap`` (stated confidence minus realised phase accuracy;
        a positive value indicates overconfidence).
    oos_detail : pandas.DataFrame
        Full observation-level detail table.  Index: ``(REF_AREA, TIME_PERIOD)``.
        Columns: ``fold``, ``years_ahead``, ``train_end``,
        ``actual_phase``, ``predicted_phase``, ``phase_match``,
        ``recession_prob``, ``actual_recession``, ``brier_score``.
    mean_metrics : pandas.Series
        Mean of ``phase_accuracy``, ``brier_score``, ``recession_hit_rate``
        across folds.
    """

    metrics: pd.DataFrame
    by_horizon: pd.DataFrame
    by_country: pd.DataFrame
    by_country_horizon: pd.DataFrame
    oos_detail: pd.DataFrame
    mean_metrics: pd.Series = field(repr=False)

    def summary(self) -> str:
        """Return a formatted multi-line summary string."""
        n_folds = len(self.metrics)
        n_obs = int(self.oos_detail.shape[0])
        pa = self.mean_metrics.get("phase_accuracy", float("nan"))
        bs = self.mean_metrics.get("brier_score", float("nan"))
        rhr = self.mean_metrics.get("recession_hit_rate", float("nan"))
        rfar = self.mean_metrics.get("recession_false_alarm_rate", float("nan"))
        lines = [
            "PipelineBacktest summary",
            f"  Folds              : {n_folds}",
            f"  Observations       : {n_obs}",
            (
                f"  Phase accuracy     : {pa:.3f}"
                if np.isfinite(pa)
                else "  Phase accuracy     : n/a"
            ),
            (
                f"  Brier score        : {bs:.4f}"
                if np.isfinite(bs)
                else "  Brier score        : n/a"
            ),
            (
                f"  Recession hit-rate : {rhr:.3f}"
                if np.isfinite(rhr)
                else "  Recession hit-rate : n/a"
            ),
            (
                f"  Recession FAR      : {rfar:.3f}"
                if np.isfinite(rfar)
                else "  Recession FAR      : n/a"
            ),
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main backtest class
# ---------------------------------------------------------------------------


class PipelineBacktest:
    """Walk-forward backtest for the full ``predict_cycle()`` pipeline.

    Parameters
    ----------
    engine:
        A configured :class:`~macropy.analysis.suggestion.CycleSuggestionEngine`
        instance.  The same engine is reused across folds; its internal state
        is stateless between calls.
    panel:
        Canonical MultiIndex ``(REF_AREA, TIME_PERIOD)`` actuals panel —
        typically ``AnnualFetcher.enriched``.
    min_train:
        Minimum number of years in the initial training window.  Default 15.
    horizon:
        Number of years ahead to forecast per fold.  Default 3.
    step:
        Number of years the training window advances between folds.  Default 1.
    strategy:
        ``"expanding"`` (default) — training window grows each fold.
        ``"rolling"`` — fixed-length window slides forward.
    train_window:
        Fixed window size in years (only used when ``strategy="rolling"``).
    method:
        Forecasting method passed to ``predict_cycle()``: ``"var"`` (default)
        or ``"bvar"``.
    n_mc_samples:
        Monte-Carlo samples for ``PhaseForecast.classify_probs()``.  Default 200.
        Lower than the production default (500) for back-test speed.
    seed:
        Random seed.  Default 42.
    recession_threshold:
        ``recession_prob`` cut-off for flagging a recession alert.  Default 0.5.
    countries:
        Optional list of ISO-2 country codes to evaluate.  Defaults to all.
    inflation_col:
        CPI inflation column name for ``RegimeDetector``.  Default ``"PCPIPCH"``.
    unemployment_col:
        Unemployment column name for ``RegimeDetector``.  Default ``"LUR"``.
    """

    def __init__(
        self,
        engine: "CycleSuggestionEngine",
        panel: pd.DataFrame,
        min_train: int = 15,
        horizon: int = 3,
        step: int = 1,
        strategy: Literal["expanding", "rolling"] = "expanding",
        train_window: Optional[int] = None,
        method: str = "var",
        n_mc_samples: int = 200,
        seed: int = 42,
        recession_threshold: float = 0.5,
        countries: Optional[List[str]] = None,
        inflation_col: Optional[str] = None,
        unemployment_col: str = "LUR",
        release_lags: Optional[Mapping[str, int]] = None,
        default_release_lag: int = 0,
    ) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(
                "PipelineBacktest expects a MultiIndex panel (REF_AREA, TIME_PERIOD)."
            )
        if method not in ("var", "bvar"):
            raise ValueError(f"method must be 'var' or 'bvar', got {method!r}")
        self._engine = engine
        self._panel = panel
        self._frequency = infer_panel_frequency(panel)
        self._min_train = min_train
        self._horizon = horizon
        self._step = step
        self._strategy = strategy
        self._train_window = train_window
        self._method = method
        self._n_mc = n_mc_samples
        self._seed = seed
        self._recession_threshold = recession_threshold
        self._countries = countries
        self._inflation_col = (
            inflation_col or ANALYSIS_DEFAULTS[self._frequency]["inflation_col"]
        )
        self._unemployment_col = unemployment_col
        self._release_lags = dict(release_lags or {})
        self._default_release_lag = default_release_lag
        self._years = sorted(panel.index.get_level_values(1).unique())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> PipelineBacktestResult:
        """Execute all folds and return a :class:`PipelineBacktestResult`.

        Returns
        -------
        PipelineBacktestResult
        """
        from macropy.analysis.economic.regime import RegimeDetector

        splits = self._make_splits()
        if not splits:
            unit = "years" if self._frequency == "A" else "quarters"
            raise ValueError(
                f"Not enough {unit} to form any fold. "
                f"Need at least {self._min_train + self._horizon} {unit}; "
                f"panel has {len(self._years)}."
            )

        # Derive realised phases once over the full panel (avoids repeated fits).
        logger.info("PipelineBacktest: computing realised phases on full panel.")
        realised_phases: pd.Series = self._get_realised_phases(
            self._panel, RegimeDetector
        )

        detail_rows: List[Dict[str, Any]] = []
        fold_records: List[Dict[str, Any]] = []

        for fold_idx, (train_years, test_years) in enumerate(splits):
            train_end = train_years[-1]
            test_start = test_years[0]
            test_end = test_years[-1]
            logger.info(
                "PipelineBacktest fold %d: train <= %s, test %s-%s.",
                fold_idx,
                train_end,
                test_start,
                test_end,
            )

            # Slice training actuals.
            train_mask = self._panel.index.get_level_values(1).isin(train_years)
            train_panel = self._panel.loc[train_mask]
            if self._release_lags:
                train_panel = apply_release_lags(
                    train_panel,
                    train_end,
                    self._release_lags,
                    default_lag=self._default_release_lag,
                )

            # Run predict_cycle on the training slice.
            try:
                forecast_df = self._engine.predict_cycle(
                    panel=train_panel,
                    countries=self._countries,
                    horizon=self._horizon,
                    method=self._method,
                    n_mc_samples=self._n_mc,
                    seed=self._seed,
                )
            except Exception as exc:
                logger.warning("PipelineBacktest fold %d failed: %s", fold_idx, exc)
                continue

            if forecast_df.empty:
                logger.debug(
                    "PipelineBacktest fold %d: empty forecast, skipping.", fold_idx
                )
                continue

            # Score this fold.
            fold_detail = self._score_fold(
                fold_idx=fold_idx,
                train_end=train_end,
                test_years=test_years,
                forecast_df=forecast_df,
                realised_phases=realised_phases,
            )
            if fold_detail.empty:
                continue

            detail_rows.append(fold_detail)
            agg = self._aggregate_fold(fold_detail)
            fold_records.append(
                {
                    "fold": fold_idx,
                    "train_end": train_end,
                    "test_start": test_start,
                    "test_end": test_end,
                    **agg,
                }
            )

        if not detail_rows:
            return self._empty_result()

        oos_detail = pd.concat(detail_rows).sort_index()
        metrics_df = pd.DataFrame(fold_records)
        horizon_col = "years_ahead" if self._frequency == "A" else "periods_ahead"
        by_horizon = self._group_by(oos_detail, horizon_col)
        by_country = self._group_by(oos_detail, "REF_AREA")
        by_country_horizon = self._group_by(oos_detail, ["REF_AREA", horizon_col])
        numeric_cols = [
            "phase_accuracy",
            "brier_score",
            "recession_hit_rate",
            "recession_false_alarm_rate",
        ]
        valid_cols = [c for c in numeric_cols if c in metrics_df.columns]
        mean_m = metrics_df[valid_cols].mean()
        logger.info(
            "PipelineBacktest complete: %d folds, phase_accuracy=%.3f, brier=%.4f.",
            len(fold_records),
            float(mean_m.get("phase_accuracy", float("nan"))),
            float(mean_m.get("brier_score", float("nan"))),
        )
        return PipelineBacktestResult(
            metrics=metrics_df,
            by_horizon=by_horizon,
            by_country=by_country,
            by_country_horizon=by_country_horizon,
            oos_detail=oos_detail,
            mean_metrics=mean_m,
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
        train_end_idx = self._min_train

        while train_end_idx + self._horizon <= n:
            if self._strategy == "expanding":
                train_slice = years[:train_end_idx]
            else:
                tw = self._train_window or self._min_train
                win_start = max(0, train_end_idx - tw)
                train_slice = years[win_start:train_end_idx]

            test_slice = years[train_end_idx : train_end_idx + self._horizon]
            splits.append((train_slice, test_slice))
            train_end_idx += self._step

        return splits

    def _get_realised_phases(self, panel: pd.DataFrame, RegimeDetector) -> pd.Series:
        """Return actual phase labels for all (country, year) in *panel*."""
        rd = RegimeDetector(panel)
        try:
            phases = rd.detect_multivariate(
                inflation_col=self._inflation_col,
                unemployment_col=self._unemployment_col,
            )
        except Exception:
            phases = rd.detect_multivariate()
        return phases

    def _score_fold(
        self,
        fold_idx: int,
        train_end: Any,
        test_years: List[Any],
        forecast_df: pd.DataFrame,
        realised_phases: pd.Series,
    ) -> pd.DataFrame:
        """Build observation-level detail rows for one fold."""
        rows: List[Dict[str, Any]] = []
        test_year_set = set(test_years)

        for idx in forecast_df.index:
            if isinstance(idx, tuple):
                ref_area, time_period = str(idx[0]), idx[1]
            else:
                continue

            if time_period not in test_year_set:
                continue

            fc_row = forecast_df.loc[idx]
            predicted_phase: str = str(fc_row.get("phase_label", "unknown"))

            # Look up realised phase.
            actual_phase: str = "unknown"
            try:
                actual_phase = str(realised_phases.loc[(ref_area, time_period)])
            except KeyError:
                pass

            phase_match = int(predicted_phase == actual_phase)

            # Brier score: (1 - p_actual)^2
            prob_col = _PHASE_TO_PROB_COL.get(actual_phase)
            if prob_col and prob_col in fc_row.index and np.isfinite(fc_row[prob_col]):
                p_actual = float(fc_row[prob_col])
                brier = (1.0 - p_actual) ** 2
            else:
                brier = float("nan")

            rec_prob = float(fc_row.get("recession_prob", float("nan")))
            stated_confidence = float(fc_row.get("confidence", float("nan")))
            actual_recession = int(actual_phase == "recession")
            rec_alert = int(
                np.isfinite(rec_prob) and rec_prob > self._recession_threshold
            )

            rows.append(
                {
                    "REF_AREA": ref_area,
                    "TIME_PERIOD": time_period,
                    "fold": fold_idx,
                    "years_ahead": period_distance(train_end, time_period),
                    "periods_ahead": period_distance(train_end, time_period),
                    "train_end": train_end,
                    "actual_phase": actual_phase,
                    "predicted_phase": predicted_phase,
                    "predicted_confidence": stated_confidence,
                    "phase_match": phase_match,
                    "recession_prob": rec_prob,
                    "actual_recession": actual_recession,
                    "rec_alert": rec_alert,
                    "brier_score": brier,
                }
            )

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df = df.set_index(["REF_AREA", "TIME_PERIOD"])
        return df

    def _aggregate_fold(self, fold_detail: pd.DataFrame) -> Dict[str, Any]:
        """Compute aggregate metrics from an observation-level fold DataFrame."""
        n_obs = len(fold_detail)
        phase_accuracy = (
            float(fold_detail["phase_match"].mean()) if n_obs else float("nan")
        )
        brier_valid = fold_detail["brier_score"].dropna()
        brier_score = float(brier_valid.mean()) if len(brier_valid) else float("nan")

        rec_rows = fold_detail[fold_detail["actual_recession"] == 1]
        recession_hit_rate = (
            float(rec_rows["rec_alert"].mean()) if len(rec_rows) else float("nan")
        )
        non_rec_rows = fold_detail[fold_detail["actual_recession"] == 0]
        recession_false_alarm_rate = (
            float(non_rec_rows["rec_alert"].mean())
            if len(non_rec_rows)
            else float("nan")
        )

        return {
            "phase_accuracy": round(phase_accuracy, 4),
            "brier_score": (
                round(brier_score, 4) if np.isfinite(brier_score) else float("nan")
            ),
            "recession_hit_rate": (
                round(recession_hit_rate, 4)
                if np.isfinite(recession_hit_rate)
                else float("nan")
            ),
            "recession_false_alarm_rate": (
                round(recession_false_alarm_rate, 4)
                if np.isfinite(recession_false_alarm_rate)
                else float("nan")
            ),
            "n_obs": n_obs,
        }

    def _group_by(
        self, oos_detail: pd.DataFrame, group_col: str | List[str]
    ) -> pd.DataFrame:
        """Aggregate ``oos_detail`` by *group_col*."""
        # REF_AREA is in the index; reset to access as column for groupby.
        df = oos_detail.reset_index()
        group_cols = [group_col] if isinstance(group_col, str) else group_col

        if any(column not in df.columns for column in group_cols):
            return pd.DataFrame()

        groups = []
        for grp_val, sub in df.groupby(group_cols):
            n = len(sub)
            pa = float(sub["phase_match"].mean()) if n else float("nan")
            bs_valid = sub["brier_score"].dropna()
            bs = float(bs_valid.mean()) if len(bs_valid) else float("nan")
            confidence = sub["predicted_confidence"].dropna()
            mean_confidence = (
                float(confidence.mean()) if len(confidence) else float("nan")
            )
            rec = sub[sub["actual_recession"] == 1]
            rhr = float(rec["rec_alert"].mean()) if len(rec) else float("nan")
            record = dict(
                zip(
                    group_cols,
                    (grp_val,) if len(group_cols) == 1 else grp_val,
                )
            )
            record.update(
                {
                    "phase_accuracy": round(pa, 4),
                    "brier_score": round(bs, 4) if np.isfinite(bs) else float("nan"),
                    "mean_predicted_confidence": (
                        round(mean_confidence, 4)
                        if np.isfinite(mean_confidence)
                        else float("nan")
                    ),
                    "calibration_gap": (
                        round(mean_confidence - pa, 4)
                        if np.isfinite(mean_confidence) and np.isfinite(pa)
                        else float("nan")
                    ),
                    "recession_hit_rate": (
                        round(rhr, 4) if np.isfinite(rhr) else float("nan")
                    ),
                    "n_obs": n,
                }
            )
            groups.append(record)
        return pd.DataFrame(groups).sort_values(group_cols).reset_index(drop=True)

    def _empty_result(self) -> PipelineBacktestResult:
        empty_df = pd.DataFrame()
        empty_country_horizon = pd.DataFrame(
            columns=[
                "REF_AREA",
                "years_ahead",
                "phase_accuracy",
                "brier_score",
                "mean_predicted_confidence",
                "calibration_gap",
                "recession_hit_rate",
                "n_obs",
            ]
        )
        return PipelineBacktestResult(
            metrics=pd.DataFrame(
                columns=[
                    "fold",
                    "train_end",
                    "test_start",
                    "test_end",
                    "phase_accuracy",
                    "brier_score",
                    "recession_hit_rate",
                    "recession_false_alarm_rate",
                    "n_obs",
                ]
            ),
            by_horizon=empty_df,
            by_country=empty_df,
            by_country_horizon=empty_country_horizon,
            oos_detail=empty_df,
            mean_metrics=pd.Series(dtype=float),
        )
