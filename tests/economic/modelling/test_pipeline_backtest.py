"""Tests for PipelineBacktest and PipelineBacktestResult (R-08).

Unit tests mock CycleSuggestionEngine.predict_cycle() to isolate the
backtest orchestration logic from the full forecast pipeline.  A lightweight
integration test uses a real (but small) panel with VARForecast mocked.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.modelling.supervised.pipeline_backtest import (
    PipelineBacktest,
    PipelineBacktestResult,
)
from macropy.analysis.suggestion.cycle_suggestion_engine import CycleSuggestionEngine

# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------


def make_panel(
    n_countries: int = 5,
    n_years: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthetic 5-country / 30-year panel with macro indicators."""
    rng = np.random.default_rng(seed)
    countries = ["US", "DE", "FR", "JP", "GB"][:n_countries]
    years = list(range(1990, 1990 + n_years))
    idx = pd.MultiIndex.from_product(
        [countries, years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    df = pd.DataFrame(
        {
            "NGDP_RPCH": rng.standard_normal(size) * 2 + 2.0,
            "PCPIPCH": rng.standard_normal(size) + 2.0,
            "LUR": rng.standard_normal(size) * 0.5 + 6.0,
            "fci": rng.standard_normal(size) * 0.1,
        },
        index=idx,
    )
    return df


def make_synthetic_predict_cycle_result(
    countries: list[str],
    test_years: list[int],
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic predict_cycle() output matching the expected column schema."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [countries, test_years], names=["REF_AREA", "TIME_PERIOD"]
    )
    size = len(idx)
    # Sample phase labels.
    phases = ["expansion", "recession", "overheating", "stagflation", "recovery"]
    phase_labels = rng.choice(phases, size=size)
    # Probabilities: draw Dirichlet, assign to phases.
    probs = rng.dirichlet(np.ones(len(phases)), size=size)
    df = pd.DataFrame(
        {
            "phase_label": phase_labels,
            "phase_prob": probs[:, 0],
            "expansion_prob": probs[:, 0],
            "overheating_prob": probs[:, 1],
            "stagflation_prob": probs[:, 2],
            "recession_prob": probs[:, 3],
            "recovery_prob": probs[:, 4],
            "confidence": rng.uniform(0.4, 0.9, size=size),
            "fci": rng.standard_normal(size) * 0.1,
            "allocation_uncertainty": rng.uniform(0.05, 0.3, size=size),
        },
        index=idx,
    )
    return df


def make_mocked_engine(
    panel: pd.DataFrame, test_years: list[int]
) -> CycleSuggestionEngine:
    """Return a CycleSuggestionEngine whose predict_cycle() is mocked."""
    engine = CycleSuggestionEngine(compute_fci=False)
    list(panel.index.get_level_values(0).unique())

    def _fake_predict_cycle(p, countries=None, horizon=3, **kwargs):
        c = countries if countries else list(p.index.get_level_values(0).unique())
        return make_synthetic_predict_cycle_result(c, test_years)

    engine.predict_cycle = MagicMock(side_effect=_fake_predict_cycle)  # type: ignore
    return engine


# ===========================================================================
# PipelineBacktest — construction validation
# ===========================================================================


class TestPipelineBacktestConstruction:
    def test_accepts_valid_panel(self):
        panel = make_panel()
        engine = CycleSuggestionEngine(compute_fci=False)
        bt = PipelineBacktest(engine=engine, panel=panel, min_train=15, horizon=2)
        assert bt is not None

    def test_rejects_flat_panel(self):
        flat = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0]})
        engine = CycleSuggestionEngine(compute_fci=False)
        with pytest.raises(ValueError, match="MultiIndex"):
            PipelineBacktest(engine=engine, panel=flat)

    def test_rejects_invalid_method(self):
        panel = make_panel()
        engine = CycleSuggestionEngine(compute_fci=False)
        with pytest.raises(ValueError, match="method must be"):
            PipelineBacktest(engine=engine, panel=panel, method="arima")

    def test_splits_expanding(self):
        panel = make_panel(n_years=30)
        engine = CycleSuggestionEngine(compute_fci=False)
        bt = PipelineBacktest(
            engine=engine, panel=panel, min_train=15, horizon=2, step=1
        )
        splits = bt.splits()
        assert len(splits) > 0

    def test_splits_rolling(self):
        panel = make_panel(n_years=30)
        engine = CycleSuggestionEngine(compute_fci=False)
        bt = PipelineBacktest(
            engine=engine,
            panel=panel,
            min_train=10,
            horizon=2,
            strategy="rolling",
            train_window=10,
        )
        splits = bt.splits()
        # Rolling window — all train slices should have the same length.
        for train, _ in splits:
            assert len(train) == 10

    def test_too_few_years_raises(self):
        panel = make_panel(n_years=5)
        engine = CycleSuggestionEngine(compute_fci=False)
        bt = PipelineBacktest(engine=engine, panel=panel, min_train=4, horizon=2)
        # Only one fold possible with 5 years, min_train=4, horizon=2 → needs 6 years.
        with pytest.raises(ValueError, match="Not enough years"):
            bt.run()


# ===========================================================================
# PipelineBacktest.run() — mocked predict_cycle
# ===========================================================================


class TestPipelineBacktestRun:
    @pytest.fixture(scope="class")
    def panel(self):
        return make_panel(n_countries=5, n_years=30)

    @pytest.fixture(scope="class")
    def result(self, panel) -> PipelineBacktestResult:
        years = list(panel.index.get_level_values(1).unique())
        # Two folds: train on first 16 years, test on next 2; train on 17, test on next 2.
        test_years = years[16:18]
        engine = make_mocked_engine(panel, test_years)
        bt = PipelineBacktest(
            engine=engine,
            panel=panel,
            min_train=16,
            horizon=2,
            step=2,
        )
        return bt.run()

    def test_returns_result_object(self, result):
        assert isinstance(result, PipelineBacktestResult)

    def test_metrics_is_dataframe(self, result):
        assert isinstance(result.metrics, pd.DataFrame)

    def test_metrics_has_expected_columns(self, result):
        for col in (
            "fold",
            "phase_accuracy",
            "brier_score",
            "recession_hit_rate",
            "n_obs",
        ):
            assert col in result.metrics.columns

    def test_by_horizon_is_dataframe(self, result):
        assert isinstance(result.by_horizon, pd.DataFrame)

    def test_by_country_is_dataframe(self, result):
        assert isinstance(result.by_country, pd.DataFrame)

    def test_by_country_horizon_is_dataframe(self, result):
        assert isinstance(result.by_country_horizon, pd.DataFrame)

    def test_country_horizon_exposes_confidence_calibration(self, result):
        for col in (
            "REF_AREA",
            "years_ahead",
            "mean_predicted_confidence",
            "calibration_gap",
            "phase_accuracy",
        ):
            assert col in result.by_country_horizon.columns

    def test_oos_detail_is_dataframe(self, result):
        assert isinstance(result.oos_detail, pd.DataFrame)

    def test_oos_detail_has_phase_match(self, result):
        if not result.oos_detail.empty:
            assert "phase_match" in result.oos_detail.columns
            assert "predicted_confidence" in result.oos_detail.columns

    def test_oos_detail_brier_in_zero_one(self, result):
        if not result.oos_detail.empty:
            valid = result.oos_detail["brier_score"].dropna()
            assert (valid >= 0.0).all() and (valid <= 1.0).all()

    def test_phase_accuracy_in_zero_one(self, result):
        for val in result.metrics["phase_accuracy"].dropna():
            assert 0.0 <= float(val) <= 1.0

    def test_brier_score_non_negative(self, result):
        for val in result.metrics["brier_score"].dropna():
            assert float(val) >= 0.0

    def test_summary_returns_string(self, result):
        assert isinstance(result.summary(), str)

    def test_summary_contains_folds(self, result):
        assert "Folds" in result.summary()

    def test_mean_metrics_is_series(self, result):
        assert isinstance(result.mean_metrics, pd.Series)

    def test_by_country_has_ref_area_column(self, result):
        if not result.by_country.empty:
            assert "REF_AREA" in result.by_country.columns

    def test_by_horizon_has_years_ahead_column(self, result):
        if not result.by_horizon.empty:
            assert "years_ahead" in result.by_horizon.columns


# ===========================================================================
# PipelineBacktestResult — empty result (no valid folds)
# ===========================================================================


class TestPipelineBacktestEmptyResult:
    """When predict_cycle() always returns empty, result containers are empty."""

    def test_empty_result_has_dataframe_attributes(self):
        panel = make_panel(n_years=25)
        engine = CycleSuggestionEngine(compute_fci=False)
        # Make predict_cycle always return empty DataFrame.
        engine.predict_cycle = MagicMock(return_value=pd.DataFrame())  # type: ignore
        bt = PipelineBacktest(engine=engine, panel=panel, min_train=15, horizon=2)
        result = bt.run()
        assert isinstance(result, PipelineBacktestResult)
        assert isinstance(result.metrics, pd.DataFrame)
        assert isinstance(result.oos_detail, pd.DataFrame)


# ===========================================================================
# Integration test: PipelineBacktest with mocked VARForecast
# ===========================================================================


class TestPipelineBacktestIntegration:
    """Runs the full pipeline with VARForecast mocked to avoid network/fit overhead."""

    def test_full_run_with_mock_var(self):
        panel = make_panel(n_countries=4, n_years=25)

        countries = list(panel.index.get_level_values(0).unique())
        last_actual_year = int(panel.index.get_level_values(1).max())
        test_years = list(range(last_actual_year - 1, last_actual_year + 1))

        # Build a realistic forecast panel the mocked VARForecast will return.
        rng = np.random.default_rng(11)
        fc_idx = pd.MultiIndex.from_product(
            [countries, test_years], names=["REF_AREA", "TIME_PERIOD"]
        )
        fc_size = len(fc_idx)
        fc_panel = pd.DataFrame(
            {
                "NGDP_RPCH": rng.standard_normal(fc_size) * 2 + 2.0,
                "NGDP_RPCH_lower": rng.standard_normal(fc_size) * 2 + 1.0,
                "NGDP_RPCH_upper": rng.standard_normal(fc_size) * 2 + 3.0,
                "PCPIPCH": rng.standard_normal(fc_size) + 2.0,
                "PCPIPCH_lower": rng.standard_normal(fc_size) + 1.0,
                "PCPIPCH_upper": rng.standard_normal(fc_size) + 3.0,
                "LUR": rng.standard_normal(fc_size) * 0.5 + 6.0,
                "LUR_lower": rng.standard_normal(fc_size) * 0.5 + 5.5,
                "LUR_upper": rng.standard_normal(fc_size) * 0.5 + 6.5,
            },
            index=fc_idx,
        )

        engine = CycleSuggestionEngine(compute_fci=False)

        mock_var_cls = MagicMock()
        mock_var_instance = MagicMock()
        mock_var_instance.fit_predict.return_value = fc_panel
        mock_var_cls.return_value = mock_var_instance

        with patch(
            "macropy.analysis.modelling.forecasting.var.VARForecast",
            mock_var_cls,
        ):
            bt = PipelineBacktest(
                engine=engine,
                panel=panel,
                min_train=22,
                horizon=2,
                step=1,
                n_mc_samples=5,
            )
            result = bt.run()

        assert isinstance(result, PipelineBacktestResult)
        assert isinstance(result.metrics, pd.DataFrame)
        assert isinstance(result.oos_detail, pd.DataFrame)


def test_country_horizon_calibration_uses_stated_confidence_minus_accuracy():
    panel = make_panel(n_countries=1, n_years=20)
    backtest = PipelineBacktest(
        engine=CycleSuggestionEngine(compute_fci=False), panel=panel
    )
    detail = pd.DataFrame(
        {
            "REF_AREA": ["US", "US"],
            "TIME_PERIOD": [2008, 2009],
            "years_ahead": [1, 1],
            "phase_match": [1, 0],
            "brier_score": [0.1, 0.4],
            "predicted_confidence": [0.8, 0.8],
            "actual_recession": [0, 1],
            "rec_alert": [0, 1],
        }
    ).set_index(["REF_AREA", "TIME_PERIOD"])

    summary = backtest._group_by(detail, ["REF_AREA", "years_ahead"])

    row = summary.iloc[0]
    assert row["phase_accuracy"] == 0.5
    assert row["mean_predicted_confidence"] == 0.8
    assert row["calibration_gap"] == 0.3


class TestQuarterlyPipelineBacktest:
    def test_release_lags_mask_fold_endpoint_and_preserve_periods(self):
        periods = pd.period_range("2020Q1", periods=20, freq="Q")
        idx = pd.MultiIndex.from_product(
            [["US"], periods], names=["REF_AREA", "TIME_PERIOD"]
        )
        panel = pd.DataFrame(
            {
                "NGDP_YOY_PCH": np.linspace(1.0, 2.0, len(idx)),
                "PCPI_YOY_PCH": np.linspace(2.0, 3.0, len(idx)),
                "LUR": np.linspace(6.0, 5.0, len(idx)),
            },
            index=idx,
        )
        received = []
        engine = MagicMock()

        def fake_predict_cycle(panel, countries=None, horizon=2, **kwargs):
            received.append(panel.copy())
            last = panel.index.get_level_values("TIME_PERIOD").max()
            future = [last + step for step in range(1, horizon + 1)]
            fc_idx = pd.MultiIndex.from_product(
                [["US"], future], names=["REF_AREA", "TIME_PERIOD"]
            )
            return pd.DataFrame(
                {
                    "phase_label": ["expansion"] * horizon,
                    "expansion_prob": [0.8] * horizon,
                    "overheating_prob": [0.05] * horizon,
                    "stagflation_prob": [0.05] * horizon,
                    "recession_prob": [0.05] * horizon,
                    "recovery_prob": [0.05] * horizon,
                },
                index=fc_idx,
            )

        engine.predict_cycle.side_effect = fake_predict_cycle
        backtest = PipelineBacktest(
            engine=engine,
            panel=panel,
            min_train=12,
            horizon=2,
            step=4,
            release_lags={
                "NGDP_YOY_PCH": 1,
                "PCPI_YOY_PCH": 1,
                "LUR": 1,
            },
        )
        result = backtest.run()
        assert received
        first_train = received[0]
        cutoff = first_train.index.get_level_values("TIME_PERIOD").max()
        assert first_train.xs(cutoff, level="TIME_PERIOD").isna().all().all()
        assert isinstance(result.metrics.loc[0, "train_end"], pd.Period)
        assert "periods_ahead" in result.oos_detail.columns
