"""Provider-to-canonical mapping behavior."""

from __future__ import annotations

import pandas as pd

from macropy.data.mapping.imf.mapper_imf_quarterly import ImfQuarterlyMapper
from macropy.data.mapping.oecd.mapper_oecd import OecdMapper


def test_imf_mapper_preserves_sparse_area_series_without_filling() -> None:
    frame = pd.DataFrame(
        {
            "REF_AREA": ["US", "DE"],
            "TIME_PERIOD": ["2024Q1", "2024Q1"],
            "GDP_REAL": [100.0, None],
            "CPI_INDEX": [None, 120.0],
        }
    )

    observations = ImfQuarterlyMapper().map(
        frame, frequency="Q", concepts=["GDP_REAL", "CPI_INDEX", "MISSING_SERIES"]
    )
    panel = ImfQuarterlyMapper().to_panel(observations)

    assert set(
        zip(
            observations["concept"],
            observations["ref_area"],
            observations["value"],
            strict=False,
        )
    ) == {("GDP_REAL", "US", 100.0), ("CPI_INDEX", "DE", 120.0)}
    assert set(panel["REF_AREA"]) == {"US", "DE"}
    assert panel.loc[panel["REF_AREA"] == "US", "CPI_INDEX"].isna().all()
    assert panel.loc[panel["REF_AREA"] == "DE", "GDP_REAL"].isna().all()


def test_oecd_mapper_keeps_alternate_gdp_separate_from_imf_gdp() -> None:
    frame = pd.DataFrame(
        {
            "REF_AREA": ["DE"],
            "TIME_PERIOD": ["2024Q1"],
            "OECD_QNA_GDP_REAL_SA_XDC": [987.0],
        }
    )

    mapped = OecdMapper().map(
        frame, frequency="Q", concepts=["OECD_QNA_GDP_REAL_SA_XDC", "NGDP_R"]
    )

    assert mapped["concept"].tolist() == ["OECD_QNA_GDP_REAL_SA_XDC"]
    assert mapped["value"].tolist() == [987.0]
