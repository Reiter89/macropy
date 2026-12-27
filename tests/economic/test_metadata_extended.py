"""Boundary contracts for canonical economic indicator metadata."""

from types import SimpleNamespace

import pytest

from macropy.config.data.config_metadata import IndicatorRegistry, IndicatorSpec


def _spec(code="GDP", source="IMF", frequencies=("A",), **kwargs):
    label = kwargs.pop("label", f"{code} label")
    return IndicatorSpec(
        code=code,
        label=label,
        description="Test indicator",
        source=source,
        dataset="TEST",
        native_frequency=frequencies[0],
        available_frequencies=frequencies,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"code": ""}, "code and label"),
        ({"label": ""}, "code and label"),
        ({"frequencies": ("M",)}, "Unsupported indicator frequencies"),
        ({"annual_aggregation": "median"}, "Unsupported annual aggregation"),
        ({"release_lag_periods": True}, "non-negative integer"),
        ({"release_lag_periods": -1}, "non-negative integer"),
        ({"release_lag_periods": 1.5}, "non-negative integer"),
    ],
)
def test_indicator_spec_rejects_invalid_metadata(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        _spec(**kwargs)


def test_indicator_supports_frequency_case_insensitively() -> None:
    spec = _spec(frequencies=("A", "Q"))
    assert spec.supports("q")
    assert not spec.supports("M")


def test_registry_rejects_duplicate_source_frequency_key() -> None:
    with pytest.raises(ValueError, match="unique source/frequency"):
        IndicatorRegistry([_spec(), _spec(label="duplicate")])


def test_registry_selection_preserves_requested_order_and_filters() -> None:
    registry = IndicatorRegistry(
        [
            _spec("GDP", category="activity"),
            _spec("CPI", category="prices"),
            _spec("GDP", source="OECD", frequencies=("Q",), category="activity"),
        ]
    )

    selected = registry.select(concepts=["CPI", "GDP", "CPI"])
    assert [(item.code, item.source) for item in selected] == [
        ("CPI", "IMF"),
        ("GDP", "IMF"),
        ("GDP", "OECD"),
    ]
    assert registry.codes("quarterly", source="oecd") == ["GDP"]
    assert registry.select(category="prices") == (registry.specs[1],)


def test_registry_selection_reports_unknown_frequency_and_category() -> None:
    registry = IndicatorRegistry([_spec()])
    with pytest.raises(ValueError, match="annual.*quarterly"):
        registry.select(frequency="monthly")
    with pytest.raises(KeyError, match="at frequency Q"):
        registry.select(frequency="Q", concepts=["GDP"])
    with pytest.raises(KeyError, match="category 'prices'"):
        registry.select(category="prices")


def test_registry_table_has_empty_schema_and_populated_metadata() -> None:
    registry = IndicatorRegistry([_spec("GDP", release_lag_periods=2)])
    table = registry.table(source="IMF")
    empty = registry.table(source="OECD")
    assert table.loc[0, "code"] == "GDP"
    assert table.loc[0, "release_lag_periods"] == 2
    assert empty.empty


def test_source_coverage_validates_missing_aggregation_and_release_lag() -> None:
    registry = IndicatorRegistry(
        [_spec("GDP", annual_aggregation="mean", release_lag_periods=1)]
    )

    def config(**overrides):
        values = {
            "concepts_for": lambda frequency: ("GDP",),
            "aggregation_rules": {},
            "release_lags": {},
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    registry.validate_source_coverage({("TEST", "A"): config()})
    with pytest.raises(ValueError, match="missing from"):
        registry.validate_source_coverage(
            {("TEST", "A"): config(concepts_for=lambda frequency: ("CPI",))}
        )
    with pytest.raises(ValueError, match="aggregation mismatch"):
        registry.validate_source_coverage(
            {("TEST", "A"): config(aggregation_rules={"GDP": "sum"})}
        )
    with pytest.raises(ValueError, match="release-lag mismatch"):
        registry.validate_source_coverage(
            {("TEST", "A"): config(release_lags={"GDP": 3})}
        )
