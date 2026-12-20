"""Offline plotting and explicit execution-only test classification."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path

import pytest

SMOKE_TESTS = {
    "tests/economic/data/test_panel_store.py::test_accepts_valid_panel",
    "tests/economic/modelling/test_optimizer.py::test_categorical_r2_and_q2_finite",
    "tests/economic/modelling/test_bvar.py::test_import",
    "tests/economic/analysis/test_comparative.py::test_accepts_valid_panel",
    "tests/economic/modelling/test_gmm.py::test_import",
    "tests/economic/modelling/test_optimizer.py::test_accepts_list_param_grid",
    "tests/economic/analysis/__init__.py::test_import",
    "tests/economic/modelling/test_optimizer.py::test_instantiates_with_defaults",
    "tests/economic/analysis/test_markov.py::test_import_succeeds",
    "tests/economic/analysis/test_cycle_dating.py::test_import",
    "tests/economic/modelling/test_panel_reg.py::test_raw_property_not_none",
    "tests/economic/suggestion/test_cycle_engine.py::test_with_phase_probs_row",
    "tests/economic/modelling/test_pipeline_backtest.py::test_accepts_valid_panel",
    "tests/economic/analysis/test_common_cycle.py::test_factor_not_none",
    "tests/economic/modelling/test_vecm.py::test_import",
    "tests/economic/analysis/test_common_cycle.py::test_is_fitted",
    "tests/economic/modelling/test_optimizer.py::test_q2_finite",
    "tests/economic/analysis/test_phase_forecast_probs.py::test_point_forecast_populated_after_classify",
    "tests/economic/modelling/test_pca_and_plsda.py::test_fit_multiclass",
    "tests/economic/modelling/test_optimizer.py::test_passthrough_scaler_accepted",
    "tests/economic/modelling/test_panel_reg.py::test_valid_effects_accepted",
    "tests/economic/modelling/test_pmg.py::test_import",
    "tests/economic/suggestion/test_cycle_engine.py::test_default_construction",
    "tests/economic/analysis/test_summary_and_regime.py::test_accepts_valid_panel",
    "tests/economic/analysis/test_phase_forecast_probs.py::test_point_forecast_set",
    "tests/economic/transformation/test_derived_and_features.py::test_accepts_valid_panel",
    "tests/economic/modelling/test_var.py::test_irf_raw_is_not_none",
    "tests/economic/analysis/test_vulnerability.py::test_import",
    "tests/economic/modelling/test_pca_and_plsda.py::test_instantiates",
}


def pytest_collection_modifyitems(items):
    for item in items:
        relative = (
            Path(str(item.path))
            .resolve()
            .relative_to(Path(__file__).parent.parent.resolve())
        )
        node_id = f"{relative.as_posix()}::{item.originalname or item.name}"
        if node_id in SMOKE_TESTS:
            item.add_marker(pytest.mark.smoke)
