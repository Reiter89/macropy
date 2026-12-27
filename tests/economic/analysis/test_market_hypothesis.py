"""Tests for market-data-independent macro hypothesis evaluation."""

import pandas as pd
import pytest

from macropy.analysis.economic.market_hypothesis import (
    evaluate_allocation_hypotheses,
)


def test_evaluates_sector_increase_and_reduce_instructions():
    suggestions = pd.DataFrame(
        {
            "TIME_PERIOD": [2024, 2025, 2024, 2025],
            "sector": ["ENERGY", "ENERGY", "UTILITIES", "UTILITIES"],
            "allocation_instruction": [
                "increase_allocation",
                "increase_allocation",
                "reduce_allocation",
                "reduce_allocation",
            ],
        }
    )
    returns = pd.DataFrame(
        {
            "TIME_PERIOD": [2024, 2025, 2024, 2025],
            "sector": ["ENERGY", "ENERGY", "UTILITIES", "UTILITIES"],
            "forward_excess_return": [0.10, 0.02, -0.03, -0.01],
        }
    )

    result = evaluate_allocation_hypotheses(
        suggestions,
        returns,
        key_columns=("sector",),
        minimum_observations=2,
    )

    energy = result.summary.loc[result.summary["sector"] == "ENERGY"].iloc[0]
    utilities = result.summary.loc[result.summary["sector"] == "UTILITIES"].iloc[0]
    assert len(result.detail) == 4
    assert energy["mean_strategy_excess_return_pct"] == 6.0
    assert utilities["mean_strategy_excess_return_pct"] == 2.0
    assert set(result.summary["verdict"]) == {"supported"}


def test_marks_small_samples_as_insufficient_evidence():
    suggestions = pd.DataFrame(
        {
            "TIME_PERIOD": [2025],
            "region": ["north_america"],
            "allocation_instruction": ["increase_allocation"],
        }
    )
    returns = pd.DataFrame(
        {
            "TIME_PERIOD": [2025],
            "region": ["north_america"],
            "forward_excess_return": [0.02],
        }
    )

    result = evaluate_allocation_hypotheses(
        suggestions,
        returns,
        key_columns=("region",),
        minimum_observations=2,
    )

    assert result.summary.iloc[0]["verdict"] == "insufficient_evidence"


def test_requires_matching_keys_and_return_column():
    suggestions = pd.DataFrame({"TIME_PERIOD": [2025]})
    returns = pd.DataFrame({"TIME_PERIOD": [2025]})

    with pytest.raises(ValueError, match="suggestions missing"):
        evaluate_allocation_hypotheses(suggestions, returns, key_columns=("sector",))
