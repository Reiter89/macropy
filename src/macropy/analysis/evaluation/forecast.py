"""Common prediction schema and expanding-window forecast evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from macropy.analysis.economic.frequency import infer_panel_frequency
from macropy.data.core.quality import (
    DataQualityContract,
    IndicatorQualityRequirement,
    evaluate_data_quality,
)

PREDICTION_COLUMNS = (
    "dataset",
    "country",
    "origin",
    "target_period",
    "actual",
    "prediction",
    "error",
)

ELIGIBILITY_COLUMNS = (
    "dataset",
    "country",
    "mode",
    "target",
    "predictors",
    "complete_periods",
    "usable_samples",
    "minimum_training_samples",
    "minimum_required_samples",
    "information_lag",
    "is_eligible",
    "reason",
)

FEATURE_AVAILABILITY_COLUMNS = (
    "feature",
    "is_present",
    "observations",
    "countries_with_data",
    "countries",
    "country_coverage_ratio",
)

__all__ = [
    "PREDICTION_COLUMNS",
    "ELIGIBILITY_COLUMNS",
    "ExpandingRidgeForecaster",
    "NaiveForecaster",
    "forecast_metrics",
    "interval_forecast_metrics",
    "panel_coverage",
    "common_prediction_sample",
    "matched_year_end",
    "panel_forecast_to_predictions",
    "validate_predictions",
    "forecast_eligibility",
    "feature_availability",
    "select_available_features",
]


def forecast_eligibility(
    panel: pd.DataFrame,
    *,
    target: str,
    predictors: Sequence[str],
    dataset: str,
    horizon: int,
    lags: int,
    min_train: int,
    mode: str = "backtest",
    information_lag: int = 0,
) -> pd.DataFrame:
    """Report country eligibility from exact complete lagged model samples."""
    if mode not in {"backtest", "latest"}:
        raise ValueError("mode must be 'backtest' or 'latest'.")
    if information_lag < 0:
        raise ValueError("information_lag must be non-negative.")
    concepts = tuple(dict.fromkeys((target, *predictors)))
    contract = DataQualityContract(
        name=f"forecast:{dataset}",
        frequency=infer_panel_frequency(panel),
        indicators=tuple(
            IndicatorQualityRequirement(concept, min_observations=1)
            for concept in concepts
        ),
        min_complete_periods=min_train + lags + horizon + information_lag - 1,
    )
    quality = evaluate_data_quality(panel, contract)
    if quality.countries.empty:
        return pd.DataFrame(columns=ELIGIBILITY_COLUMNS)
    quality_by_country = quality.countries.set_index("REF_AREA")
    rows: list[dict[str, object]] = []
    required_samples = min_train + (1 if mode == "backtest" else 0)
    for country in quality_by_country.index:
        country_panel = panel.loc[country]
        available = [concept for concept in concepts if concept in country_panel]
        data = (
            country_panel[available].sort_index()
            if len(available) == len(concepts)
            else country_panel.iloc[0:0]
        )
        samples = _model_samples(data, target, concepts, horizon, lags, information_lag)
        quality_row = quality_by_country.loc[country]
        reasons: list[str] = []
        if quality_row["missing_concepts"]:
            reasons.append(f"missing concepts={list(quality_row['missing_concepts'])}")
        if len(samples) < required_samples:
            reasons.append(f"usable samples {len(samples)} < {required_samples}")
        if mode == "latest":
            end = len(data) - information_lag
            recent = data.iloc[max(0, end - lags) : end]
            values = (
                recent[list(concepts)].to_numpy(dtype=float)
                if len(available) == len(concepts)
                else np.empty((0, 0))
            )
            if len(recent) != lags or not np.isfinite(values).all():
                reasons.append("latest information window is incomplete")
        rows.append(
            {
                "dataset": dataset,
                "country": country,
                "mode": mode,
                "target": target,
                "predictors": tuple(predictors),
                "complete_periods": int(quality_row["complete_periods"]),
                "usable_samples": len(samples),
                "minimum_training_samples": min_train,
                "minimum_required_samples": required_samples,
                "information_lag": information_lag,
                "is_eligible": not reasons,
                "reason": "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows, columns=ELIGIBILITY_COLUMNS)


def feature_availability(
    panel: pd.DataFrame,
    candidates: Sequence[str],
) -> pd.DataFrame:
    """Summarise candidate feature presence and country-level data coverage."""
    if not isinstance(panel.index, pd.MultiIndex):
        raise ValueError("Expected a (REF_AREA, TIME_PERIOD) MultiIndex panel.")
    countries = pd.Index(panel.index.get_level_values("REF_AREA")).unique()
    rows: list[dict[str, object]] = []
    for feature in dict.fromkeys(candidates):
        present = feature in panel
        observed = panel[feature].dropna() if present else pd.Series(dtype=float)
        countries_with_data = (
            observed.index.get_level_values("REF_AREA").nunique()
            if not observed.empty
            else 0
        )
        rows.append(
            {
                "feature": feature,
                "is_present": present,
                "observations": len(observed),
                "countries_with_data": countries_with_data,
                "countries": len(countries),
                "country_coverage_ratio": (
                    countries_with_data / len(countries) if len(countries) else 0.0
                ),
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_AVAILABILITY_COLUMNS)


def select_available_features(
    panel: pd.DataFrame,
    candidates: Sequence[str],
    *,
    policy: str = "raise",
) -> tuple[str, ...]:
    """Select present features under an explicit missing-feature policy."""
    if policy not in {"raise", "skip"}:
        raise ValueError("policy must be 'raise' or 'skip'.")
    availability = feature_availability(panel, candidates)
    missing = availability.loc[~availability["is_present"], "feature"].tolist()
    if missing and policy == "raise":
        raise ValueError(f"Panel is missing candidate features: {missing}")
    return tuple(availability.loc[availability["is_present"], "feature"])


def panel_coverage(
    panel: pd.DataFrame,
    target: str,
    *,
    dataset: str,
) -> pd.DataFrame:
    """Summarise usable target history by country for notebook diagnostics."""
    if not isinstance(panel.index, pd.MultiIndex):
        raise ValueError("Expected a (REF_AREA, TIME_PERIOD) MultiIndex panel.")
    if target not in panel:
        raise ValueError(f"Panel is missing target '{target}'.")
    rows: list[dict[str, object]] = []
    for country, values in panel[target].groupby(level="REF_AREA"):
        values = values.dropna()
        if values.empty:
            continue
        periods = values.index.get_level_values("TIME_PERIOD")
        rows.append(
            {
                "dataset": dataset,
                "country": country,
                "observations": len(values),
                "first": periods.min(),
                "latest": periods.max(),
                "latest_value": values.iloc[-1],
            }
        )
    return pd.DataFrame(rows)


def common_prediction_sample(
    predictions: pd.DataFrame,
    *,
    datasets: Sequence[str] | None = None,
    year_end_only: bool = False,
) -> pd.DataFrame:
    """Keep country-period observations available for every compared model.

    This prevents a richer model from being scored on a shorter or easier
    sample than its baseline. ``year_end_only`` retains Q4 observations when
    target periods are quarterly and leaves annual periods unchanged.
    """
    validate_predictions(predictions)
    result = predictions.copy()
    if datasets is None:
        datasets = tuple(result["dataset"].dropna().unique())
    datasets = tuple(dict.fromkeys(datasets))
    result = result[result["dataset"].isin(datasets)]
    if year_end_only:
        result = result[
            result["target_period"].map(
                lambda period: not isinstance(period, pd.Period) or period.quarter == 4
            )
        ]
    counts = result.groupby(["country", "target_period"])["dataset"].transform(
        "nunique"
    )
    return result[counts == len(datasets)].copy()


def validate_predictions(predictions: pd.DataFrame) -> None:
    """Validate the canonical out-of-sample prediction schema."""
    missing = [column for column in PREDICTION_COLUMNS if column not in predictions]
    if missing:
        raise ValueError(f"Prediction frame is missing columns: {missing}")
    if predictions[["actual", "prediction", "error"]].isna().any().any():
        raise ValueError("Prediction values and errors must be non-null.")


def forecast_metrics(group: pd.DataFrame) -> pd.Series:
    """Return standard point and directional forecast metrics."""
    required = ["actual", "prediction", "error"]
    missing = [column for column in required if column not in group]
    if missing:
        raise ValueError(f"Metric input is missing columns: {missing}")
    if group[required].isna().any().any():
        raise ValueError("Metric inputs must be non-null.")
    error = group["error"].astype(float)
    return pd.Series(
        {
            "forecasts": len(group),
            "MAE": error.abs().mean(),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "bias": error.mean(),
            "direction_accuracy": (
                np.sign(group["prediction"]) == np.sign(group["actual"])
            ).mean(),
        }
    )


def interval_forecast_metrics(
    group: pd.DataFrame,
    *,
    nominal_coverage: float = 0.95,
) -> pd.Series:
    """Return empirical coverage, width, and interval score.

    The interval score is the proper scoring rule of Gneiting and Raftery
    (2007): narrower intervals are rewarded, while misses receive a penalty
    proportional to their distance outside the interval.
    """
    required = ["actual", "lower", "upper"]
    missing = [column for column in required if column not in group]
    if missing:
        raise ValueError(f"Interval metric input is missing columns: {missing}")
    if not 0 < nominal_coverage < 1:
        raise ValueError("nominal_coverage must be between zero and one.")
    values = group[required].astype(float)
    if values.isna().any().any():
        raise ValueError("Interval metric inputs must be non-null.")
    if (values["lower"] > values["upper"]).any():
        raise ValueError("Forecast lower bounds must not exceed upper bounds.")
    alpha = 1 - nominal_coverage
    below = (values["lower"] - values["actual"]).clip(lower=0)
    above = (values["actual"] - values["upper"]).clip(lower=0)
    width = values["upper"] - values["lower"]
    covered = values["actual"].between(values["lower"], values["upper"])
    score = width + (2 / alpha) * (below + above)
    empirical = float(covered.mean())
    return pd.Series(
        {
            "forecasts": len(values),
            "nominal_coverage": nominal_coverage,
            "empirical_coverage": empirical,
            "coverage_gap": empirical - nominal_coverage,
            "mean_interval_width": float(width.mean()),
            "mean_interval_score": float(score.mean()),
        }
    )


def _target_year(period: object) -> int:
    return period.year if isinstance(period, pd.Period) else int(period)


def matched_year_end(
    annual: pd.DataFrame,
    quarterly: pd.DataFrame,
) -> pd.DataFrame:
    """Match annual targets to Q4 quarterly targets for identical country-years."""
    validate_predictions(annual)
    validate_predictions(quarterly)
    parts: list[pd.DataFrame] = []
    countries = sorted(set(annual["country"]) & set(quarterly["country"]))
    for country in countries:
        annual_country = annual[annual["country"] == country].copy()
        quarterly_country = quarterly[quarterly["country"] == country].copy()
        quarterly_country = quarterly_country[
            quarterly_country["target_period"].map(
                lambda period: isinstance(period, pd.Period) and period.quarter == 4
            )
        ]
        annual_country["target_year"] = annual_country["target_period"].map(
            _target_year
        )
        quarterly_country["target_year"] = quarterly_country["target_period"].map(
            _target_year
        )
        common = set(annual_country["target_year"]) & set(
            quarterly_country["target_year"]
        )
        parts.extend(
            [
                annual_country[annual_country["target_year"].isin(common)],
                quarterly_country[quarterly_country["target_year"].isin(common)],
            ]
        )
    if not parts:
        return pd.DataFrame(columns=[*PREDICTION_COLUMNS, "target_year"])
    return pd.concat(parts, ignore_index=True)


def panel_forecast_to_predictions(
    forecast: pd.DataFrame,
    actual_panel: pd.DataFrame,
    *,
    target: str,
    dataset: str,
    horizon: int,
) -> pd.DataFrame:
    """Adapt a canonical panel forecast to the common evaluation schema.

    Only forecast target periods with corresponding realised observations are
    returned. Interval columns may remain on the source forecast frame; point
    evaluation uses the target column itself.
    """
    for label, frame in (("forecast", forecast), ("actual", actual_panel)):
        if not isinstance(frame.index, pd.MultiIndex):
            raise ValueError(f"{label} must use (REF_AREA, TIME_PERIOD) index.")
        if target not in frame:
            raise ValueError(f"{label} is missing target '{target}'.")
    if horizon < 1:
        raise ValueError("horizon must be positive.")
    realised = actual_panel[[target]].rename(columns={target: "actual"})
    points = (
        forecast[[target]]
        .rename(columns={target: "prediction"})
        .join(realised, how="inner")
    )
    rows = points.reset_index()
    rows["dataset"] = dataset
    rows["country"] = rows["REF_AREA"]
    rows["target_period"] = rows["TIME_PERIOD"]
    rows["origin"] = rows["target_period"].map(lambda period: period - horizon)
    rows["error"] = rows["prediction"] - rows["actual"]
    result = rows[list(PREDICTION_COLUMNS)]
    if not result.empty:
        validate_predictions(result)
    return result


@dataclass(frozen=True)
class ExpandingRidgeForecaster:
    """Direct expanding-window ridge forecast for a canonical country panel.

    ``horizon`` and ``lags`` are expressed in panel periods, allowing the same
    estimator to compare one annual step with four quarterly steps.
    """

    target: str
    predictors: Sequence[str]
    dataset: str
    horizon: int
    lags: int
    min_train: int
    alpha: float = 2.0
    eligibility_policy: str = "raise"
    information_lag: int = 0

    def backtest(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return canonical expanding-window out-of-sample predictions."""
        self._validate_panel(panel)
        eligibility = self.eligibility(
            panel, mode="backtest", information_lag=self.information_lag
        )
        eligible_countries = self._eligible_countries(eligibility)
        rows: list[dict[str, object]] = []
        columns = [self.target, *self.predictors]
        for country, country_panel in panel[columns].groupby(level="REF_AREA"):
            if country not in eligible_countries:
                continue
            data = country_panel.droplevel("REF_AREA").sort_index()
            samples = self._samples(data)
            for test_position in range(self.min_train, len(samples)):
                x_train = np.vstack([sample[0] for sample in samples[:test_position]])
                y_train = np.asarray([sample[1] for sample in samples[:test_position]])
                x, actual, origin, target_period = samples[test_position]
                prediction = self._ridge_predict(x_train, y_train, x)
                rows.append(
                    {
                        "dataset": self.dataset,
                        "country": country,
                        "origin": origin,
                        "target_period": target_period,
                        "actual": actual,
                        "prediction": prediction,
                        "error": prediction - actual,
                    }
                )
        result = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
        if not result.empty:
            validate_predictions(result)
        return result

    def latest(
        self,
        panel: pd.DataFrame,
        *,
        information_lag: int | None = None,
    ) -> pd.DataFrame:
        """Fit on all usable observations and return the latest direct forecast."""
        self._validate_panel(panel)
        lag = self.information_lag if information_lag is None else information_lag
        eligibility = self.eligibility(panel, mode="latest", information_lag=lag)
        eligible_countries = self._eligible_countries(eligibility)
        rows: list[dict[str, object]] = []
        columns = [self.target, *self.predictors]
        for country, country_panel in panel[columns].groupby(level="REF_AREA"):
            if country not in eligible_countries:
                continue
            data = country_panel.droplevel("REF_AREA").sort_index()
            samples = self._samples(data, information_lag=lag)
            if len(samples) < self.min_train or len(data) < self.lags + lag:
                continue
            x_train = np.vstack([sample[0] for sample in samples])
            y_train = np.asarray([sample[1] for sample in samples])
            end = len(data) - lag
            recent = data.iloc[end - self.lags : end][columns].iloc[::-1]
            x = recent.to_numpy(dtype=float).ravel()
            prediction = self._ridge_predict(x_train, y_train, x)
            origin = data.index[-1]
            rows.append(
                {
                    "dataset": self.dataset,
                    "country": country,
                    "origin": origin,
                    "target_period": origin + self.horizon,
                    "prediction": prediction,
                }
            )
        return pd.DataFrame(rows)

    def eligibility(
        self,
        panel: pd.DataFrame,
        *,
        mode: str = "backtest",
        information_lag: int | None = None,
    ) -> pd.DataFrame:
        """Return explicit country eligibility before fitting the estimator."""
        self._validate_panel(panel)
        lag = self.information_lag if information_lag is None else information_lag
        return forecast_eligibility(
            panel,
            target=self.target,
            predictors=self.predictors,
            dataset=self.dataset,
            horizon=self.horizon,
            lags=self.lags,
            min_train=self.min_train,
            mode=mode,
            information_lag=lag,
        )

    def _eligible_countries(self, eligibility: pd.DataFrame) -> set[str]:
        failed = eligibility.loc[~eligibility["is_eligible"]]
        if not failed.empty and self.eligibility_policy == "raise":
            details = failed[["country", "reason"]].to_dict(orient="records")
            raise ValueError(f"Forecast inputs are not eligible: {details}")
        return set(eligibility.loc[eligibility["is_eligible"], "country"])

    def _samples(
        self,
        data: pd.DataFrame,
        *,
        information_lag: int | None = None,
    ) -> list[tuple]:
        lag = self.information_lag if information_lag is None else information_lag
        return _model_samples(
            data,
            self.target,
            (self.target, *self.predictors),
            self.horizon,
            self.lags,
            lag,
        )

    def _ridge_predict(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
    ) -> float:
        mean = x_train.mean(axis=0)
        scale = x_train.std(axis=0)
        scale[scale == 0] = 1.0
        standardized = (x_train - mean) / scale
        test = (x_test - mean) / scale
        y_mean = y_train.mean()
        penalty = np.eye(standardized.shape[1]) * self.alpha
        beta = np.linalg.solve(
            standardized.T @ standardized + penalty,
            standardized.T @ (y_train - y_mean),
        )
        return float(y_mean + test @ beta)

    def _validate_panel(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex):
            raise ValueError("Expected a (REF_AREA, TIME_PERIOD) MultiIndex panel.")
        missing = [
            column for column in [self.target, *self.predictors] if column not in panel
        ]
        if missing:
            raise ValueError(f"Panel is missing model columns: {missing}")
        for name, value in (
            ("horizon", self.horizon),
            ("lags", self.lags),
            ("min_train", self.min_train),
        ):
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if self.eligibility_policy not in {"raise", "skip"}:
            raise ValueError("eligibility_policy must be 'raise' or 'skip'.")
        if self.information_lag < 0:
            raise ValueError("information_lag must be non-negative.")


@dataclass(frozen=True)
class NaiveForecaster:
    """Time-safe persistence baseline using the latest observable target value."""

    target: str
    dataset: str
    horizon: int
    min_train: int = 1
    eligibility_policy: str = "raise"
    information_lag: int = 0

    def backtest(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return expanding-origin persistence forecasts in canonical form."""
        self._validate_panel(panel)
        eligibility = self.eligibility(panel, mode="backtest")
        failed = eligibility.loc[~eligibility["is_eligible"]]
        if not failed.empty and self.eligibility_policy == "raise":
            details = failed[["country", "reason"]].to_dict(orient="records")
            raise ValueError(f"Forecast inputs are not eligible: {details}")
        eligible = set(eligibility.loc[eligibility["is_eligible"], "country"])
        rows: list[dict[str, object]] = []
        for country, values in panel[self.target].groupby(level="REF_AREA"):
            if country not in eligible:
                continue
            series = values.droplevel("REF_AREA").sort_index()
            for target_position in range(len(series)):
                origin_position = target_position - self.horizon
                information_position = origin_position - self.information_lag
                if information_position < self.min_train - 1:
                    continue
                actual = float(series.iloc[target_position])
                prediction = float(series.iloc[information_position])
                if not np.isfinite([actual, prediction]).all():
                    continue
                rows.append(
                    {
                        "dataset": self.dataset,
                        "country": country,
                        "origin": series.index[origin_position],
                        "target_period": series.index[target_position],
                        "actual": actual,
                        "prediction": prediction,
                        "error": prediction - actual,
                    }
                )
        result = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
        if not result.empty:
            validate_predictions(result)
        return result

    def latest(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Return one persistence forecast per eligible country."""
        self._validate_panel(panel)
        rows: list[dict[str, object]] = []
        for country, values in panel[self.target].groupby(level="REF_AREA"):
            series = values.droplevel("REF_AREA").sort_index()
            position = len(series) - 1 - self.information_lag
            if position < self.min_train - 1 or not np.isfinite(series.iloc[position]):
                continue
            origin = series.index[-1]
            rows.append(
                {
                    "dataset": self.dataset,
                    "country": country,
                    "origin": origin,
                    "target_period": origin + self.horizon,
                    "prediction": float(series.iloc[position]),
                }
            )
        return pd.DataFrame(rows)

    def eligibility(
        self, panel: pd.DataFrame, *, mode: str = "backtest"
    ) -> pd.DataFrame:
        """Return the same explicit eligibility contract as model forecasts."""
        self._validate_panel(panel)
        return forecast_eligibility(
            panel,
            target=self.target,
            predictors=(),
            dataset=self.dataset,
            horizon=self.horizon,
            lags=1,
            min_train=self.min_train,
            mode=mode,
            information_lag=self.information_lag,
        )

    def _validate_panel(self, panel: pd.DataFrame) -> None:
        if not isinstance(panel.index, pd.MultiIndex):
            raise ValueError("Expected a (REF_AREA, TIME_PERIOD) MultiIndex panel.")
        if self.target not in panel:
            raise ValueError(f"Panel is missing target '{self.target}'.")
        if self.horizon < 1 or self.min_train < 1:
            raise ValueError("horizon and min_train must be positive.")
        if self.information_lag < 0:
            raise ValueError("information_lag must be non-negative.")
        if self.eligibility_policy not in {"raise", "skip"}:
            raise ValueError("eligibility_policy must be 'raise' or 'skip'.")


def _model_samples(
    data: pd.DataFrame,
    target: str,
    concepts: Sequence[str],
    horizon: int,
    lags: int,
    information_lag: int = 0,
) -> list[tuple]:
    samples: list[tuple] = []
    first_target = lags + horizon + information_lag - 1
    for target_position in range(first_target, len(data)):
        origin_position = target_position - horizon
        information_position = origin_position - information_lag
        window = data.iloc[
            information_position - lags + 1 : information_position + 1
        ].iloc[::-1]
        x = window[list(concepts)].to_numpy(dtype=float).ravel()
        actual = float(data[target].iloc[target_position])
        if len(window) == lags and np.isfinite(x).all() and np.isfinite(actual):
            samples.append(
                (x, actual, data.index[origin_position], data.index[target_position])
            )
    return samples
