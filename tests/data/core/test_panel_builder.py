"""Tests for PanelBuilder."""

import pandas as pd
import pytest

from macropy.data import PanelBuilder
from tests.economic._economic_helpers import make_tidy_df


class TestPanelBuilderBuild:
    def test_returns_dataframe(self, tidy_df):
        result = PanelBuilder().build(tidy_df)
        assert isinstance(result, pd.DataFrame)

    def test_multiindex_levels(self, tidy_df):
        panel = PanelBuilder().build(tidy_df)
        assert isinstance(panel.index, pd.MultiIndex)
        assert panel.index.nlevels == 2

    def test_index_level_names(self, tidy_df):
        panel = PanelBuilder().build(tidy_df)
        assert panel.index.names == ["REF_AREA", "TIME_PERIOD"]

    def test_columns_are_concepts(self, tidy_df):
        panel = PanelBuilder().build(tidy_df)
        assert set(panel.columns) == {"NGDP_RPCH", "PCPIPCH"}

    def test_concept_label_column_dropped(self, tidy_df):
        panel = PanelBuilder().build(tidy_df)
        assert "concept_label" not in panel.columns

    def test_row_count(self, tidy_df):
        # 2 countries Ã— 3 years = 6 rows
        panel = PanelBuilder().build(tidy_df)
        assert len(panel) == 6

    def test_time_period_dtype_integer(self, tidy_df):
        panel = PanelBuilder().build(tidy_df)
        assert pd.api.types.is_integer_dtype(panel.index.get_level_values(1))

    def test_sort_default(self, tidy_df):
        panel = PanelBuilder(sort=True).build(tidy_df)
        areas = panel.index.get_level_values(0).tolist()
        # DE should come before US when sorted
        assert areas[0] == "DE"

    def test_missing_required_column_raises(self):
        bad = pd.DataFrame(
            {"REF_AREA": ["US"], "CONCEPT": ["NGDP_RPCH"], "value": [1.0]}
        )
        with pytest.raises((KeyError, ValueError)):
            PanelBuilder().build(bad)


class TestPanelBuilderBuildFromMultiple:
    def test_merges_two_frames(self):
        tidy1 = make_tidy_df(concepts=("NGDP_RPCH",))
        tidy2 = make_tidy_df(concepts=("PCPIPCH",))
        panel = PanelBuilder().build_from_multiple([tidy1, tidy2])
        assert "NGDP_RPCH" in panel.columns
        assert "PCPIPCH" in panel.columns

    def test_empty_list_raises(self):
        with pytest.raises((ValueError, IndexError)):
            PanelBuilder().build_from_multiple([])

    def test_merges_wide_frames_and_discards_duplicate_indicator(self):
        first = pd.DataFrame({"REF_AREA": ["US"], "TIME_PERIOD": [2024], "GDP": [2.0]})
        second = pd.DataFrame(
            {
                "REF_AREA": ["US"],
                "TIME_PERIOD": [2024],
                "GDP": [99.0],
                "CPI": [3.0],
            }
        )
        panel = PanelBuilder().build_from_multiple([first, second])
        assert panel.loc[("US", 2024)].to_dict() == {"GDP": 2.0, "CPI": 3.0}


@pytest.mark.parametrize(
    "frame, missing",
    [
        (
            pd.DataFrame(
                {"REF_AREA": ["US"], "TIME_PERIOD": [2024], "CONCEPT": ["GDP"]}
            ),
            "value",
        ),
        (
            pd.DataFrame({"REF_AREA": ["US"], "TIME_PERIOD": [2024], "value": [2.0]}),
            "CONCEPT",
        ),
    ],
)
def test_rejects_half_long_format(frame, missing):
    with pytest.raises(ValueError, match=missing):
        PanelBuilder().build(frame)


def test_rejects_wide_format_without_indicator_columns():
    frame = pd.DataFrame(
        {"REF_AREA": ["US"], "TIME_PERIOD": [2024], "is_forecast": [False]}
    )
    with pytest.raises(ValueError, match="no indicator columns"):
        PanelBuilder().build(frame)
