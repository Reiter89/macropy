"""Deterministic tests for the synthetic financial-conditions index."""

import builtins

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace import dynamic_factor

from macropy.analysis.suggestion.synthetic_fci import SyntheticFCI


@pytest.fixture
def panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [["DEU", "USA"], range(2000, 2020)], names=["REF_AREA", "TIME_PERIOD"]
    )
    time = np.tile(np.arange(20, dtype=float), 2)
    country_shift = np.repeat([0.0, 2.0], 20)
    return pd.DataFrame(
        {
            "REAL_YIELD_LT": time + country_shift,
            "YIELD_CURVE_SLOPE": 2 * time - country_shift,
            "CREDIT_GAP": np.sin(time / 3) + country_shift,
        },
        index=index,
    )


def test_equal_weight_is_country_standardized_and_sign_aligned(panel) -> None:
    result = SyntheticFCI(method="equal", debug_components=True).fit_transform(panel)

    assert result.groupby(level=0)["fci"].mean().to_numpy() == pytest.approx([0.0, 0.0])
    assert {"fci_z__REAL_YIELD_LT", "fci_z__YIELD_CURVE_SLOPE"} <= set(result.columns)
    assert result.loc[("DEU", 2019), "fci_z__REAL_YIELD_LT"] > 0
    assert result.loc[("DEU", 2019), "fci_z__YIELD_CURVE_SLOPE"] < 0


def test_no_available_components_returns_nan_without_mutating_input(panel) -> None:
    original = panel[["REAL_YIELD_LT"]].rename(columns={"REAL_YIELD_LT": "OTHER"})
    result = SyntheticFCI().fit_transform(original)

    assert result["fci"].isna().all()
    assert "fci" not in original


def test_minimum_component_count_masks_incomplete_rows(panel) -> None:
    incomplete = panel.copy()
    incomplete.loc[("DEU", 2000), ["YIELD_CURVE_SLOPE", "CREDIT_GAP"]] = np.nan

    result = SyntheticFCI(min_components=2, debug_components=True).fit_transform(
        incomplete
    )

    assert np.isnan(result.loc[("DEU", 2000), "fci"])
    z_columns = [column for column in result if column.startswith("fci_z__")]
    assert result.loc[("DEU", 2001), "fci"] == pytest.approx(
        result.loc[("DEU", 2001), z_columns].mean()
    )


def test_convenience_api_and_custom_names(panel) -> None:
    result = SyntheticFCI.add_to_panel(
        panel,
        components=[("REAL_YIELD_LT", 1.0)],
        min_components=1,
        output_col="conditions",
    )
    assert "conditions" in result
    assert "fci" not in result


def test_pca_fits_weights_and_projects_partial_rows(panel) -> None:
    partial = panel.copy()
    partial.loc[("DEU", 2000), "CREDIT_GAP"] = np.nan
    engine = SyntheticFCI(method="pca", min_components=2)

    result = engine.fit_transform(partial)

    assert engine.pca_weights is not None
    assert len(engine.pca_weights) == 3
    assert np.isfinite(result.loc[("DEU", 2000), "fci"])


def test_pca_falls_back_when_complete_history_is_short() -> None:
    index = pd.MultiIndex.from_product(
        [["DEU"], range(5)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"A": np.arange(5.0), "B": np.arange(5.0) ** 2}, index=index)
    engine = SyntheticFCI(
        method="pca", components=[("A", 1.0), ("B", 1.0)], min_components=1
    )

    result = engine.fit_transform(panel)

    assert result["fci"].notna().all()
    assert engine.pca_weights is None


def test_pca_import_failure_falls_back_to_equal_weight(monkeypatch, panel) -> None:
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "sklearn.decomposition":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    equal = SyntheticFCI().fit_transform(panel)["fci"]
    fallback = SyntheticFCI(method="pca").fit_transform(panel)["fci"]
    pd.testing.assert_series_equal(fallback, equal)


def test_dfm_short_history_uses_equal_weight_and_nan_uncertainty() -> None:
    index = pd.MultiIndex.from_product(
        [["DEU"], range(6)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"A": np.arange(6.0), "B": np.arange(6.0) ** 2}, index=index)
    result = SyntheticFCI(
        method="dfm", components=[("A", 1.0), ("B", -1.0)], min_components=2
    ).fit_transform(panel)

    assert result["fci"].notna().all()
    assert result["fci_uncertainty"].isna().all()


def test_dfm_uses_smoothed_factor_and_aligns_its_sign(monkeypatch) -> None:
    index = pd.MultiIndex.from_product(
        [["DEU"], range(18)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"A": np.arange(18.0), "B": 2 * np.arange(18.0)}, index=index)

    class FakeResult:
        smoothed_state = -np.arange(1.0, 19.0)[None, :]
        smoothed_state_cov = np.full((1, 1, 18), 0.25)

    class FakeModel:
        def __init__(self, data, **kwargs):
            assert data.shape == (18, 2)

        def fit(self, **kwargs):
            return FakeResult()

    monkeypatch.setattr(dynamic_factor, "DynamicFactor", FakeModel)
    result = SyntheticFCI(
        method="dfm", components=[("A", 1.0), ("B", 1.0)], min_components=2
    ).fit_transform(panel)

    assert result["fci"].to_numpy() == pytest.approx(np.arange(1.0, 19.0))
    assert result["fci_uncertainty"].to_numpy() == pytest.approx(np.full(18, 0.5))


def test_dfm_fit_failure_falls_back_to_equal_weight(monkeypatch) -> None:
    index = pd.MultiIndex.from_product(
        [["DEU"], range(18)], names=["REF_AREA", "TIME_PERIOD"]
    )
    panel = pd.DataFrame({"A": np.arange(18.0), "B": np.arange(18.0) ** 2}, index=index)

    class BrokenModel:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("expected fit failure")

    monkeypatch.setattr(dynamic_factor, "DynamicFactor", BrokenModel)
    result = SyntheticFCI(
        method="dfm", components=[("A", 1.0), ("B", 1.0)], min_components=2
    ).fit_transform(panel)
    expected = SyntheticFCI(
        components=[("A", 1.0), ("B", 1.0)], min_components=2
    ).fit_transform(panel)

    pd.testing.assert_series_equal(result["fci"], expected["fci"])
    assert result["fci_uncertainty"].isna().all()


def test_empty_dfm_matrix_returns_aligned_empty_series() -> None:
    index = pd.MultiIndex.from_arrays(
        [pd.Index([], dtype=str), pd.Index([], dtype=int)],
        names=["REF_AREA", "TIME_PERIOD"],
    )
    matrix = pd.DataFrame(index=index, columns=["A"], dtype=float)
    fci, uncertainty = SyntheticFCI(
        method="dfm", components=[("A", 1.0)], min_components=1
    )._dfm_weight(matrix)
    assert fci.empty
    assert uncertainty.empty
    assert fci.index.equals(index)


@pytest.mark.parametrize("method", ["average", "PCA", ""])
def test_invalid_method_is_rejected(method) -> None:
    with pytest.raises(ValueError, match="method must be"):
        SyntheticFCI(method=method)


@pytest.mark.parametrize(
    "bad_panel",
    [
        pd.DataFrame({"x": [1]}),
        pd.DataFrame({"x": [1]}, index=pd.MultiIndex.from_tuples([("A", 1, 2)])),
    ],
)
def test_panel_requires_exactly_two_index_levels(bad_panel) -> None:
    with pytest.raises(ValueError, match="MultiIndex"):
        SyntheticFCI().fit_transform(bad_panel)


def test_component_coverage_reports_present_missing_and_nan(panel) -> None:
    panel = panel.copy()
    panel.loc[("DEU", 2000), "REAL_YIELD_LT"] = np.nan
    coverage = SyntheticFCI(
        components=[("REAL_YIELD_LT", 1.0), ("MISSING", -1.0)]
    ).component_coverage(panel)
    assert coverage == {"REAL_YIELD_LT": pytest.approx(39 / 40), "MISSING": 0.0}
