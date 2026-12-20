"""Evaluate macro allocation hypotheses against caller-supplied returns.

This module deliberately does not fetch market prices.  Users provide a
forward *excess-return* panel aligned to the period and allocation keys of a
macro suggestion table.  That keeps the economic package independent from a
vendor, ETF universe, or other macropy package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

__all__ = ["HypothesisEvaluation", "evaluate_allocation_hypotheses"]


@dataclass(frozen=True)
class HypothesisEvaluation:
    """Traceable realised performance of allocation instructions.

    ``detail`` contains one matched recommendation/return observation.
    ``summary`` aggregates it by the requested allocation keys and labels a
    hypothesis as supported, not supported, or insufficient evidence.
    """

    detail: pd.DataFrame
    summary: pd.DataFrame


def evaluate_allocation_hypotheses(
    suggestions: pd.DataFrame,
    forward_excess_returns: pd.DataFrame,
    key_columns: Sequence[str],
    *,
    return_column: str = "forward_excess_return",
    minimum_observations: int = 12,
) -> HypothesisEvaluation:
    """Evaluate increase/reduce allocation instructions against future returns.

    Parameters
    ----------
    suggestions:
        A table emitted by ``predict_macro_allocation``.  It must contain
        ``TIME_PERIOD``, the supplied *key_columns*, and
        ``allocation_instruction``.
    forward_excess_returns:
        Caller-supplied realised forward excess returns.  Its index or columns
        must include ``TIME_PERIOD`` and the same *key_columns*, plus
        *return_column*.  Returns must cover the future holding period to
        which the corresponding suggestion applies.
    key_columns:
        Match keys, e.g. ``("sector",)``, ``("region",)``, or
        ``("REF_AREA", "sector")``.
    return_column:
        Name of the forward excess-return column.
    minimum_observations:
        Minimum matched observations before declaring a hypothesis supported
        or not supported.
    """
    if minimum_observations < 1:
        raise ValueError("minimum_observations must be at least one.")
    keys = ["TIME_PERIOD", *key_columns]
    suggestion_table = _as_columns(suggestions)
    return_table = _as_columns(forward_excess_returns)
    required_suggestions = set(keys) | {"allocation_instruction"}
    missing_suggestions = required_suggestions.difference(suggestion_table.columns)
    if missing_suggestions:
        raise ValueError(
            f"suggestions missing required columns: {sorted(missing_suggestions)}"
        )
    required_returns = set(keys) | {return_column}
    missing_returns = required_returns.difference(return_table.columns)
    if missing_returns:
        raise ValueError(
            f"forward_excess_returns missing required columns: {sorted(missing_returns)}"
        )

    instructions = suggestion_table[keys + ["allocation_instruction"]].copy()
    instructions["position_sign"] = instructions["allocation_instruction"].map(
        {
            "increase_allocation": 1.0,
            "reduce_allocation": -1.0,
            "hold_benchmark": 0.0,
        }
    )
    instructions = instructions.dropna(subset=["position_sign"])
    realised = return_table[keys + [return_column]].copy()
    matched = instructions.merge(realised, on=keys, how="inner", validate="one_to_one")
    matched["strategy_excess_return"] = (
        matched["position_sign"] * matched[return_column]
    )
    matched["hypothesis_hit"] = (matched["strategy_excess_return"] > 0.0).astype(int)

    if matched.empty:
        return HypothesisEvaluation(matched, _empty_summary(key_columns))

    rows = []
    group_key: str | list[str] = list(key_columns)
    for values, group in matched.groupby(group_key):
        values_tuple = (
            (values[0],)
            if len(key_columns) == 1 and isinstance(values, tuple)
            else (values,) if len(key_columns) == 1 else values
        )
        record = dict(zip(key_columns, values_tuple))
        n_obs = len(group)
        mean_return = float(group["strategy_excess_return"].mean())
        hit_rate = float(group["hypothesis_hit"].mean())
        standard_error = group["strategy_excess_return"].std(ddof=1) / np.sqrt(n_obs)
        t_stat = (
            mean_return / standard_error
            if n_obs > 1 and np.isfinite(standard_error) and standard_error > 0.0
            else float("nan")
        )
        if n_obs < minimum_observations:
            verdict = "insufficient_evidence"
        elif mean_return > 0.0 and hit_rate >= 0.50:
            verdict = "supported"
        else:
            verdict = "not_supported"
        record.update(
            {
                "n_obs": n_obs,
                "mean_strategy_excess_return_pct": round(mean_return * 100.0, 3),
                "hit_rate_pct": round(hit_rate * 100.0, 1),
                "t_stat": (
                    round(float(t_stat), 3) if np.isfinite(t_stat) else float("nan")
                ),
                "verdict": verdict,
            }
        )
        rows.append(record)
    summary = pd.DataFrame(rows).sort_values(list(key_columns)).reset_index(drop=True)
    return HypothesisEvaluation(matched, summary)


def _as_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with named index levels materialised as columns."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError("suggestions and forward_excess_returns must be DataFrames.")
    if isinstance(table.index, pd.MultiIndex) or table.index.name is not None:
        return table.reset_index()
    return table.copy()


def _empty_summary(key_columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            *key_columns,
            "n_obs",
            "mean_strategy_excess_return_pct",
            "hit_rate_pct",
            "t_stat",
            "verdict",
        ]
    )
