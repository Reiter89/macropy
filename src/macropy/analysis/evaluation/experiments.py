"""Reusable orchestration for comparable forecast experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from macropy.analysis.evaluation.forecast import (
    ELIGIBILITY_COLUMNS,
    PREDICTION_COLUMNS,
    ExpandingRidgeForecaster,
    common_prediction_sample,
    forecast_metrics,
    matched_year_end,
    validate_predictions,
)

__all__ = [
    "ForecastBacktestRun",
    "ForecastComparison",
    "compare_annual_quarterly",
    "compare_common_sample",
    "comparison_deltas",
    "comparison_decisions",
    "run_backtests",
    "score_predictions",
]


SCORE_COLUMNS = (
    "forecasts",
    "MAE",
    "RMSE",
    "bias",
    "direction_accuracy",
)


@dataclass(frozen=True)
class ForecastBacktestRun:
    """Predictions and pre-fit eligibility from a collection of models."""

    predictions: pd.DataFrame
    eligibility: pd.DataFrame

    def predictions_for(self, dataset: str) -> pd.DataFrame:
        """Return predictions for one named model specification."""
        return self.predictions.loc[self.predictions["dataset"] == dataset].copy()


@dataclass(frozen=True)
class ForecastComparison:
    """Aligned predictions and their country and aggregate score tables."""

    sample: pd.DataFrame
    by_country: pd.DataFrame
    aggregate: pd.DataFrame

    def deltas(self, reference_dataset: str) -> pd.DataFrame:
        """Return aggregate metric changes relative to one reference model."""
        return comparison_deltas(self, reference_dataset)

    def decisions(self, reference_dataset: str) -> pd.DataFrame:
        """Return conservative model-selection evidence relative to a reference."""
        return comparison_decisions(self, reference_dataset)


def run_backtests(
    experiments: Sequence[tuple[ExpandingRidgeForecaster, pd.DataFrame]],
) -> ForecastBacktestRun:
    """Run model-panel pairs while retaining their explicit eligibility reports."""
    datasets = [model.dataset for model, _ in experiments]
    duplicates = sorted({name for name in datasets if datasets.count(name) > 1})
    if duplicates:
        raise ValueError(f"Experiment dataset labels must be unique: {duplicates}")
    eligibility = [model.eligibility(panel) for model, panel in experiments]
    predictions = [model.backtest(panel) for model, panel in experiments]
    return ForecastBacktestRun(
        predictions=(
            pd.concat(predictions, ignore_index=True)
            if predictions
            else pd.DataFrame(columns=PREDICTION_COLUMNS)
        ),
        eligibility=(
            pd.concat(eligibility, ignore_index=True)
            if eligibility
            else pd.DataFrame(columns=ELIGIBILITY_COLUMNS)
        ),
    )


def score_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return country-level and equally weighted cross-country forecast scores."""
    validate_predictions(predictions)
    rows: list[dict[str, object]] = []
    for (country, dataset), group in predictions.groupby(
        ["country", "dataset"], sort=True
    ):
        metrics = forecast_metrics(group)
        rows.append({"country": country, "dataset": dataset, **metrics.to_dict()})
    by_country = pd.DataFrame(
        rows, columns=["country", "dataset", *SCORE_COLUMNS]
    ).set_index(["country", "dataset"])
    aggregate = (
        by_country.groupby(level="dataset").mean()
        if not by_country.empty
        else pd.DataFrame(columns=SCORE_COLUMNS).rename_axis("dataset")
    )
    return by_country, aggregate


def compare_common_sample(
    predictions: pd.DataFrame,
    *,
    datasets: Sequence[str] | None = None,
    year_end_only: bool = False,
) -> ForecastComparison:
    """Evaluate model variants on identical country-period observations."""
    sample = common_prediction_sample(
        predictions, datasets=datasets, year_end_only=year_end_only
    )
    by_country, aggregate = score_predictions(sample)
    return ForecastComparison(sample, by_country, aggregate)


def compare_annual_quarterly(
    annual: pd.DataFrame,
    quarterly: pd.DataFrame,
) -> ForecastComparison:
    """Evaluate annual targets against matched quarterly Q4 country-years."""
    sample = matched_year_end(annual, quarterly)
    by_country, aggregate = score_predictions(sample)
    return ForecastComparison(sample, by_country, aggregate)


def comparison_deltas(
    comparison: ForecastComparison,
    reference_dataset: str,
) -> pd.DataFrame:
    """Compare aggregate errors, bias magnitude, and directional accuracy."""
    _validate_reference(comparison, reference_dataset)
    rows: list[dict[str, object]] = []
    directions = {
        "MAE": -1.0,
        "RMSE": -1.0,
        "bias": None,
        "direction_accuracy": 1.0,
    }
    reference = comparison.aggregate.loc[reference_dataset]
    for dataset, values in comparison.aggregate.drop(
        index=reference_dataset
    ).iterrows():
        for metric, direction in directions.items():
            reference_value = float(reference[metric])
            candidate_value = float(values[metric])
            delta = candidate_value - reference_value
            improvement = (
                abs(reference_value) - abs(candidate_value)
                if direction is None
                else direction * delta
            )
            rows.append(
                {
                    "reference_dataset": reference_dataset,
                    "candidate_dataset": dataset,
                    "metric": metric,
                    "reference_value": reference_value,
                    "candidate_value": candidate_value,
                    "delta": delta,
                    "improvement": improvement,
                    "is_improved": improvement > 0,
                }
            )
    return pd.DataFrame(rows).set_index(["candidate_dataset", "metric"])


def comparison_decisions(
    comparison: ForecastComparison,
    reference_dataset: str,
) -> pd.DataFrame:
    """Classify candidate evidence using aggregate and country-level errors.

    A candidate is ``supported`` only when aggregate MAE and RMSE both improve
    and RMSE improves in a strict majority of comparable countries. It is
    ``not_supported`` when both aggregate errors worsen and no majority of
    countries improves. All other outcomes are ``mixed``.
    """
    _validate_reference(comparison, reference_dataset)
    reference = comparison.aggregate.loc[reference_dataset]
    countries = comparison.by_country.index.get_level_values("country").unique()
    rows: list[dict[str, object]] = []
    for candidate, values in comparison.aggregate.drop(
        index=reference_dataset
    ).iterrows():
        comparable = 0
        rmse_wins = 0
        for country in countries:
            reference_key = (country, reference_dataset)
            candidate_key = (country, candidate)
            if (
                reference_key not in comparison.by_country.index
                or candidate_key not in comparison.by_country.index
            ):
                continue
            comparable += 1
            rmse_wins += int(
                comparison.by_country.loc[candidate_key, "RMSE"]
                < comparison.by_country.loc[reference_key, "RMSE"]
            )
        win_ratio = rmse_wins / comparable if comparable else 0.0
        rmse_improvement = float(reference["RMSE"] - values["RMSE"])
        mae_improvement = float(reference["MAE"] - values["MAE"])
        majority = win_ratio > 0.5
        if rmse_improvement > 0 and mae_improvement > 0 and majority:
            assessment = "supported"
            conclusion = "Candidate improves aggregate errors and most countries."
        elif rmse_improvement < 0 and mae_improvement < 0 and not majority:
            assessment = "not_supported"
            conclusion = (
                "Candidate worsens aggregate errors without broad country gains."
            )
        else:
            assessment = "mixed"
            conclusion = "Evidence differs across metrics or countries."
        rows.append(
            {
                "reference_dataset": reference_dataset,
                "candidate_dataset": candidate,
                "assessment": assessment,
                "RMSE_improvement": rmse_improvement,
                "MAE_improvement": mae_improvement,
                "direction_accuracy_change": float(
                    values["direction_accuracy"] - reference["direction_accuracy"]
                ),
                "countries_with_lower_RMSE": rmse_wins,
                "countries_compared": comparable,
                "country_RMSE_win_ratio": win_ratio,
                "conclusion": conclusion,
            }
        )
    return pd.DataFrame(rows).set_index("candidate_dataset")


def _validate_reference(
    comparison: ForecastComparison,
    reference_dataset: str,
) -> None:
    if comparison.aggregate.empty:
        raise ValueError("Forecast comparison contains no scored models.")
    if reference_dataset not in comparison.aggregate.index:
        raise ValueError(
            f"Reference dataset '{reference_dataset}' is not in the comparison."
        )
    if len(comparison.aggregate) < 2:
        raise ValueError("Forecast comparison requires at least two models.")
