"""Public orchestration for traceable macro allocation decisions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import pandas as pd

from macropy.analysis.suggestion import CycleSuggestionEngine, MacroAllocationReport

__all__ = ["MacroDecision", "build_macro_decision"]


@dataclass(frozen=True)
class MacroDecision:
    """One complete, traceable macro allocation decision package.

    ``report`` retains the detailed country, sector, region, and combined
    views. ``decision_table`` is their common, ranked action surface.
    ``hypothesis_evidence`` contains any caller-supplied empirical evaluations
    used to annotate a recommendation table.
    """

    report: MacroAllocationReport
    decision_table: pd.DataFrame
    hypothesis_evidence: Mapping[str, object]


def build_macro_decision(
    panel: pd.DataFrame,
    *,
    countries: Sequence[str] | None = None,
    regions: Sequence[str] | None = None,
    horizon: int = 1,
    method: str = "var",
    quality_report: object | None = None,
    backtest_result: object | None = None,
    hypothesis_evidence: Mapping[str, object] | None = None,
    engine: CycleSuggestionEngine | None = None,
) -> MacroDecision:
    """Build a decision package from one panel and explicit evidence inputs.

    ``hypothesis_evidence`` maps one or more report axes (``"sectors"``,
    ``"regions"``, ``"country_sectors"``, ``"region_sectors"``) to the
    result of :func:`macropy.analysis.evaluate_allocation_hypotheses`.
    Evidence is joined on the natural axis keys and never changes the current
    macro instruction; it makes its empirical support visible.
    """
    active_engine = engine or CycleSuggestionEngine()
    report = active_engine.predict_macro_allocation(
        panel,
        countries=countries,
        regions=regions,
        horizon=horizon,
        method=method,
        quality_report=quality_report,
        backtest_result=backtest_result,
    )
    evidence = dict(hypothesis_evidence or {})
    _validate_evidence_axes(evidence)
    annotated = _annotate_report(report, evidence)
    return MacroDecision(
        report=annotated,
        decision_table=_decision_table(annotated),
        hypothesis_evidence=evidence,
    )


_AXIS_KEYS = {
    "sectors": ("sector",),
    "regions": ("region",),
    "country_sectors": ("REF_AREA", "sector"),
    "region_sectors": ("region", "sector"),
}


def _validate_evidence_axes(evidence: Mapping[str, object]) -> None:
    unknown = set(evidence).difference(_AXIS_KEYS)
    if unknown:
        raise ValueError(f"Unknown hypothesis evidence axes: {sorted(unknown)}")


def _annotate_report(
    report: MacroAllocationReport, evidence: Mapping[str, object]
) -> MacroAllocationReport:
    replacements = {}
    for axis, keys in _AXIS_KEYS.items():
        evaluation = evidence.get(axis)
        if evaluation is None:
            continue
        summary = getattr(evaluation, "summary", None)
        if not isinstance(summary, pd.DataFrame):
            raise TypeError(
                f"Hypothesis evidence for '{axis}' must expose a DataFrame summary."
            )
        missing = set(keys).difference(summary.columns)
        if missing:
            raise ValueError(
                f"Hypothesis evidence for '{axis}' is missing keys: {sorted(missing)}"
            )
        table = getattr(report, axis)
        if table.empty:
            replacements[axis] = table.copy()
            continue
        evidence_columns = [column for column in summary if column not in keys]
        renamed = summary[list(keys) + evidence_columns].rename(
            columns={column: f"hypothesis_{column}" for column in evidence_columns}
        )
        merged = table.reset_index().merge(
            renamed, on=list(keys), how="left", validate="many_to_one"
        )
        replacements[axis] = merged.set_index(list(table.index.names))
    return replace(report, **replacements)


def _decision_table(report: MacroAllocationReport) -> pd.DataFrame:
    tables = []
    for axis in _AXIS_KEYS:
        table = getattr(report, axis)
        if table.empty:
            continue
        frame = table.reset_index().copy()
        frame.insert(0, "decision_scope", axis)
        tables.append(frame)
    if not tables:
        return pd.DataFrame()
    combined = pd.concat(tables, ignore_index=True, sort=False)
    sort_columns = [
        column
        for column in (
            "suggestion_confidence_pct",
            "combined_tilt",
            "sector_tilt",
            "regional_tilt",
        )
        if column in combined
    ]
    return combined.sort_values(
        sort_columns, ascending=False, na_position="last"
    ).reset_index(drop=True)
