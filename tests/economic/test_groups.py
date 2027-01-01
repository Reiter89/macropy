"""Tests for macropy.config.data.config_group_helpers — resolve_areas, resolve_labeled_areas,
list_groups, list_indicators."""

from __future__ import annotations

import pandas as pd
import pytest

from macropy.config.data.config_group_helpers import (
    country_catalog,
    indicator_catalog,
    list_groups,
    list_indicators,
    resolve_areas,
    resolve_labeled_areas,
    source_catalog,
)


def test_country_catalog_resolves_requested_group():
    result = country_catalog("G7")
    assert {"code", "country", "groups"}.issubset(result.columns)
    assert set(result["code"]) == set(resolve_areas("G7"))


def test_indicator_catalog_documents_annual_sources():
    result = indicator_catalog("A", concepts=["NGDP_RPCH", "CREDIT_GAP"])
    assert list(result["code"]) == ["NGDP_RPCH", "CREDIT_GAP"]
    assert list(result["source"]) == ["IMF WEO", "BIS"]
    assert result["description"].str.len().gt(10).all()


def test_indicator_catalog_documents_quarterly_metadata():
    result = indicator_catalog("Q", concepts=["NGDP_R", "GOV_BOND_YIELD_LT"])
    assert list(result["source"]) == ["IMF IMF.STA/QNEA/+", "OECD"]
    assert list(result["frequency"].unique()) == ["Q"]


def test_indicator_catalog_rejects_wrong_frequency_concept():
    with pytest.raises(KeyError):
        indicator_catalog("Q", concepts=["NGDP_RPCH"])


def test_source_catalog_explains_frequency_specific_coverage():
    quarterly = source_catalog("Q")
    assert list(quarterly["source"]) == ["IMF_QUARTERLY", "BIS", "OECD"]
    assert quarterly["frequency"].eq("Q").all()
    assert (
        "REAL_YIELD_LT"
        not in quarterly.loc[quarterly["source"] == "OECD", "default_concepts"].iloc[0]
    )


class TestResolveAreas:
    def test_named_group_returns_list(self):
        result = resolve_areas("G7")
        assert isinstance(result, list)
        assert len(result) > 0
        assert "US" in result

    def test_alias_resolves(self):
        result = resolve_areas("EM")
        assert isinstance(result, list)
        assert len(result) > 0

    def test_single_country_code(self):
        result = resolve_areas("DE")
        assert result == ["DE"]

    def test_comma_separated_codes(self):
        result = resolve_areas("US,DE,FR")
        assert result == ["US", "DE", "FR"]

    def test_list_of_codes(self):
        result = resolve_areas(["US", "DE", "FR"])
        assert result == ["US", "DE", "FR"]

    def test_deduplication(self):
        result = resolve_areas(["US", "US", "DE"])
        assert result == ["US", "DE"]

    def test_lowercase_normalised(self):
        result = resolve_areas("us,de")
        assert result == ["US", "DE"]

    def test_invalid_type_raises_typeerror(self):
        with pytest.raises(TypeError):
            resolve_areas(42)  # type: ignore[arg-type]


class TestResolveAliases:
    def test_brics_alias(self):
        result = resolve_areas("BRICS")
        assert "CN" in result or "BR" in result  # should resolve to BRICS members


class TestResolveLabeledAreas:
    def test_returns_dict(self):
        result = resolve_labeled_areas(["G7", "BRICS"])
        assert isinstance(result, dict)
        assert len(result) >= 1

    def test_single_country_reserved(self):
        result = resolve_labeled_areas(["G7", "DE"])
        # DE should appear as its own label
        assert "DE" in result
        # DE should NOT appear inside the G7 list if it was already reserved
        if "G7" in result:
            assert "DE" not in result["G7"]

    def test_individual_country(self):
        result = resolve_labeled_areas(["US"])
        assert result == {"US": ["US"]}


class TestListGroups:
    def test_returns_dataframe(self):
        df = list_groups()
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self):
        df = list_groups()
        assert {"group", "alias", "n_countries", "countries"}.issubset(df.columns)

    def test_nonempty(self):
        df = list_groups()
        assert len(df) > 0

    def test_g7_present(self):
        df = list_groups()
        assert "G7" in df["group"].values


class TestListIndicators:
    def test_returns_dataframe(self):
        df = list_indicators()
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self):
        df = list_indicators()
        assert {"code", "label", "category"}.issubset(df.columns)

    def test_nonempty(self):
        df = list_indicators()
        assert len(df) > 0

    def test_filter_by_category(self):
        df = list_indicators("fiscal")
        assert isinstance(df, pd.DataFrame)
        assert (df["category"] == "fiscal").all()

    def test_unknown_category_raises_keyerror(self):
        with pytest.raises(KeyError):
            list_indicators("NONEXISTENT_CATEGORY_XYZ")

    def test_question_mark_returns_empty(self):
        df = list_indicators("?")
        assert isinstance(df, pd.DataFrame)
        assert df.empty
