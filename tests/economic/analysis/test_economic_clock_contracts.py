"""Complete quadrant and boundary contracts for the economic clock."""

import numpy as np
import pandas as pd
import pytest

from macropy.analysis.economic.economic_clock import EconomicClock


def _panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [["DE"], range(2000, 2007)], names=["REF_AREA", "TIME_PERIOD"]
    )
    return pd.DataFrame(
        {
            "GROWTH": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, np.nan],
            "INFLATION": [2.0, 4.0, -1.0, 2.0, 4.0, -1.0, 2.0],
        },
        index=index,
    )


def _clock() -> EconomicClock:
    return EconomicClock(
        _panel(),
        growth_col="GROWTH",
        inflation_col="INFLATION",
        thresholds={
            "growth_threshold": 0.0,
            "inflation_low": 0.0,
            "inflation_high": 3.0,
        },
    )


def test_classify_covers_every_clock_state() -> None:
    result = _clock().classify()
    assert result["quadrant"].tolist() == [
        "expansion",
        "overheating",
        "recovery",
        "recession",
        "stagflation",
        "deflation",
        "unknown",
    ]


def test_summary_counts_states_and_trajectory_is_sorted() -> None:
    clock = _clock()
    summary = clock.summary()
    trajectory = clock.trajectory("DE")
    assert summary["DE"].to_dict() == {
        "deflation": 1,
        "expansion": 1,
        "overheating": 1,
        "recession": 1,
        "recovery": 1,
        "stagflation": 1,
        "unknown": 1,
    }
    assert trajectory.index.tolist() == list(range(2000, 2007))


def test_trajectory_rejects_unknown_country() -> None:
    with pytest.raises(KeyError, match="Country 'US' not found"):
        _clock().trajectory("US")


def test_clock_rejects_flat_panel_and_missing_indicator() -> None:
    with pytest.raises(ValueError, match="two-level"):
        EconomicClock(pd.DataFrame({"GROWTH": [1], "INFLATION": [2]}))
    with pytest.raises(ValueError, match="Column 'MISSING'"):
        EconomicClock(_panel(), growth_col="GROWTH", inflation_col="MISSING")
