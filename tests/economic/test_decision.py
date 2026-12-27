"""Tests for the high-level macro decision workflow."""

from types import SimpleNamespace

import pandas as pd
import pytest

from macropy import MacroDecision, build_macro_decision
from macropy.analysis.suggestion import MacroAllocationReport


def _report() -> MacroAllocationReport:
    sector = pd.DataFrame(
        {
            "TIME_PERIOD": [2026],
            "sector": ["ENERGY"],
            "allocation_instruction": ["increase_allocation"],
            "suggestion_confidence_pct": [70.0],
            "sector_tilt": [0.8],
        }
    ).set_index(["TIME_PERIOD", "sector"])
    empty = pd.DataFrame()
    return MacroAllocationReport(empty, empty, empty, sector, empty, empty)


def test_builds_one_decision_package_and_attaches_hypothesis_evidence():
    report = _report()
    engine = SimpleNamespace(predict_macro_allocation=lambda *args, **kwargs: report)
    evidence = SimpleNamespace(
        summary=pd.DataFrame(
            [
                {
                    "sector": "ENERGY",
                    "n_obs": 20,
                    "mean_strategy_excess_return_pct": 2.5,
                    "hit_rate_pct": 60.0,
                    "t_stat": 2.1,
                    "verdict": "supported",
                }
            ]
        )
    )

    decision = build_macro_decision(
        pd.DataFrame(),
        engine=engine,
        hypothesis_evidence={"sectors": evidence},
    )

    assert isinstance(decision, MacroDecision)
    sector = decision.report.sectors.loc[(2026, "ENERGY")]
    assert sector["hypothesis_verdict"] == "supported"
    assert sector["hypothesis_n_obs"] == 20
    assert decision.decision_table.iloc[0]["decision_scope"] == "sectors"


def test_rejects_unknown_hypothesis_axis():
    with pytest.raises(ValueError, match="Unknown hypothesis"):
        build_macro_decision(
            pd.DataFrame(),
            engine=SimpleNamespace(
                predict_macro_allocation=lambda *args, **kwargs: _report()
            ),
            hypothesis_evidence={"assets": SimpleNamespace(summary=pd.DataFrame())},
        )


@pytest.mark.parametrize("summary", [None, ["not", "a", "dataframe"]])
def test_rejects_evidence_without_dataframe_summary(summary):
    with pytest.raises(TypeError, match="DataFrame summary"):
        build_macro_decision(
            pd.DataFrame(),
            engine=SimpleNamespace(
                predict_macro_allocation=lambda *args, **kwargs: _report()
            ),
            hypothesis_evidence={"sectors": SimpleNamespace(summary=summary)},
        )


def test_rejects_evidence_missing_natural_axis_key():
    evidence = SimpleNamespace(summary=pd.DataFrame({"verdict": ["supported"]}))
    with pytest.raises(ValueError, match="missing keys.*sector"):
        build_macro_decision(
            pd.DataFrame(),
            engine=SimpleNamespace(
                predict_macro_allocation=lambda *args, **kwargs: _report()
            ),
            hypothesis_evidence={"sectors": evidence},
        )


def test_empty_report_produces_empty_decision_table_and_preserves_empty_axis():
    empty = pd.DataFrame()
    report = MacroAllocationReport(empty, empty, empty, empty, empty, empty)
    evidence = SimpleNamespace(summary=pd.DataFrame({"sector": ["ENERGY"]}))
    decision = build_macro_decision(
        pd.DataFrame(),
        engine=SimpleNamespace(predict_macro_allocation=lambda *args, **kwargs: report),
        hypothesis_evidence={"sectors": evidence},
    )
    assert decision.decision_table.empty
    assert decision.report.sectors.empty
