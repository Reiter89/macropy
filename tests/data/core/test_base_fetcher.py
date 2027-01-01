"""Contracts for the provider fetcher base class and registry."""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.data.core.base_fetcher import BaseFetcher, SourceRegistry


class ConcreteTestFetcher(BaseFetcher):
    @property
    def source_name(self) -> str:
        return "TEST"

    def fetch(self, concepts, ref_areas=None, start_period=None, end_period=None):
        frame = pd.DataFrame(
            {"REF_AREA": ["US", "DE"], "TIME_PERIOD": [2020, 2020], "X": [1.0, 2.0]}
        )
        self.validate_output(frame)
        return frame


def test_fetcher_validates_required_panel_keys() -> None:
    fetcher = ConcreteTestFetcher()
    with pytest.raises(ValueError, match="REF_AREA"):
        fetcher.validate_output(pd.DataFrame({"TIME_PERIOD": [2020], "X": [1.0]}))
    with pytest.raises(ValueError, match="TIME_PERIOD"):
        fetcher.validate_output(pd.DataFrame({"REF_AREA": ["US"], "X": [1.0]}))


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame({"REF_AREA": [None], "TIME_PERIOD": [2020]}), "NaN"),
        (
            pd.DataFrame(
                {"REF_AREA": ["US", "US"], "TIME_PERIOD": [2020, 2020], "X": [1.0, 2.0]}
            ),
            "duplicate",
        ),
        (
            pd.DataFrame({"REF_AREA": ["US"], "TIME_PERIOD": [2020], "X": ["bad"]}),
            "numeric",
        ),
        (
            pd.DataFrame({"REF_AREA": ["US"], "TIME_PERIOD": ["2020Q1"], "X": [1.0]}),
            "integer-like",
        ),
    ],
)
def test_fetcher_rejects_invalid_panel_values(
    frame: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ConcreteTestFetcher().validate_output(frame)


def test_fetcher_normalises_area_codes_and_repr() -> None:
    fetcher = ConcreteTestFetcher()
    assert fetcher.normalise_area_codes(pd.DataFrame({"REF_AREA": [" us ", " de "]}))[
        "REF_AREA"
    ].tolist() == ["US", "DE"]
    assert "TEST" in repr(fetcher)


def test_source_registry_registers_and_retrieves_fetchers() -> None:
    registry = SourceRegistry()
    fetcher = ConcreteTestFetcher()
    registry.register(fetcher)

    assert registry["TEST"] is fetcher
    assert registry.available == ["TEST"]
    assert "SourceRegistry" in repr(registry)


def test_source_registry_missing_key_raises() -> None:
    with pytest.raises(KeyError, match="NONEXISTENT"):
        _ = SourceRegistry()["NONEXISTENT"]
