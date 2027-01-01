"""Annual dataset and workflow lifecycle tests."""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.data.orchestration.dataset_annual import AnnualDataset
from macropy.data.orchestration.fetcher_annual import AnnualFetcher


def test_annual_dataset_describes_registered_source_panels(capsys) -> None:
    index = pd.MultiIndex.from_tuples(
        [("US", 2020), ("DE", 2021)], names=["REF_AREA", "TIME_PERIOD"]
    )
    imf_panel = pd.DataFrame({"NGDP_RPCH": [1.0, 2.0]}, index=index)
    bis_panel = pd.DataFrame(
        {"REF_AREA": ["US"], "TIME_PERIOD": [2020], "CB_POLICY_RATE": [5.0]}
    )
    oecd_panel = pd.DataFrame(
        {"REF_AREA": ["DE"], "TIME_PERIOD": [2021], "GOV_BOND_YIELD_LT": [2.0]}
    )
    full_panel = imf_panel.join(
        bis_panel.set_index(["REF_AREA", "TIME_PERIOD"]), how="left"
    )
    dataset = object.__new__(AnnualDataset)
    dataset._source_panels = {}
    dataset._full_panel = None
    dataset.register_source_panels(
        {"IMF": imf_panel, "BIS": bis_panel, "OECD": oecd_panel},
        full_panel=full_panel,
    )

    dataset.describe()
    output = capsys.readouterr().out

    assert all(
        label in output for label in ("AnnualDataset", "IMF", "BIS", "OECD", "FULL")
    )
    assert "Indicators (1): ['CB_POLICY_RATE']" in output
    assert "Countries : 2" in output
    assert "Years     : 2020-2021 (2 years)" in output


def test_annual_dataset_describe_can_return_a_frame() -> None:
    panel = pd.DataFrame(
        {"NGDP_RPCH": [1.0]},
        index=pd.MultiIndex.from_tuples(
            [("US", 2020)], names=["REF_AREA", "TIME_PERIOD"]
        ),
    )
    dataset = object.__new__(AnnualDataset)
    dataset._source_panels = {"IMF": panel}
    dataset._full_panel = panel

    summary = dataset.describe(as_frame=True)

    assert list(summary["source"]) == ["IMF", "FULL"]
    assert summary.loc[0, "indicator_count"] == 1
    assert summary.loc[0, "country_count"] == 1


def test_annual_fetcher_auto_run_false_defers_fetch() -> None:
    fetcher = AnnualFetcher(auto_run=False)

    with pytest.raises(RuntimeError, match="run"):
        _ = fetcher.enriched
