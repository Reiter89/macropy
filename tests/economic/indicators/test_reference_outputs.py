"""Synthetic reference checks for the standalone indicator workflow."""

import json
import math
from pathlib import Path

import pytest

from macropy.analysis.indicators import MacroeconomicAnalyzer


def _clean(value):
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items() if key != "timestamp"}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _compare(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _compare(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    "case",
    json.loads(
        (Path(__file__).parent / "fixtures/indicator_reference.json").read_text(
            encoding="utf-8"
        )
    ),
)
def test_indicator_outputs_match_pre_migration_synthetic_reference(case):
    analyzer = MacroeconomicAnalyzer(case["inputs"], analysis_date="2024-03-31")
    _compare(_clean(analyzer.process_all(case["inputs"])), case["output"])


def test_missing_indicator_inputs_are_reported_explicitly():
    analyzer = MacroeconomicAnalyzer({}, analysis_date="2024-03-31")
    result = analyzer.process_all({})
    assert result["calculated_metrics"] == {}
    assert result["failed_calculations"]["validation"]


def test_invalid_analysis_date_is_rejected():
    with pytest.raises(ValueError):
        MacroeconomicAnalyzer({}, analysis_date="2024-99-99")
