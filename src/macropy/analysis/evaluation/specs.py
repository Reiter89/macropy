"""Validated model specifications and standard forecast experiment presets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import pandas as pd

from macropy.analysis.economic.frequency import infer_panel_frequency
from macropy.analysis.evaluation.forecast import ExpandingRidgeForecaster

__all__ = [
    "ForecastModelSpec",
    "ANNUAL_BASELINE_SPEC",
    "QUARTERLY_BASELINE_SPEC",
    "ANNUAL_COMMON_MACRO_SPEC",
    "QUARTERLY_COMMON_MACRO_SPEC",
]


@dataclass(frozen=True)
class ForecastModelSpec:
    """Frequency-aware configuration for a direct ridge forecast model."""

    dataset: str
    frequency: str
    target: str
    predictors: tuple[str, ...]
    horizon: int
    lags: int
    min_train: int
    alpha: float = 2.0
    information_lag: int = 0

    def __post_init__(self) -> None:
        frequency = self.frequency.upper()
        if frequency not in {"A", "Q"}:
            raise ValueError("Forecast frequency must be 'A' or 'Q'.")
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "predictors", tuple(self.predictors))
        if not self.dataset:
            raise ValueError("Forecast dataset label must not be empty.")
        if not self.target:
            raise ValueError("Forecast target must not be empty.")
        if self.target in self.predictors:
            raise ValueError("Forecast target must not also be a predictor.")
        if len(self.predictors) != len(set(self.predictors)):
            raise ValueError("Forecast predictors must be unique.")
        for name, value in (
            ("horizon", self.horizon),
            ("lags", self.lags),
            ("min_train", self.min_train),
        ):
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative.")
        if self.information_lag < 0:
            raise ValueError("information_lag must be non-negative.")

    @property
    def horizon_years(self) -> float:
        """Forecast horizon expressed in calendar years."""
        return self.horizon / (4 if self.frequency == "Q" else 1)

    def forecaster(
        self,
        panel: pd.DataFrame | None = None,
        *,
        eligibility_policy: str = "raise",
    ) -> ExpandingRidgeForecaster:
        """Build the estimator represented by this specification."""
        if panel is not None:
            frequency = infer_panel_frequency(panel)
            if frequency != self.frequency:
                raise ValueError(
                    f"Forecast specification frequency {self.frequency} does not "
                    f"match panel {frequency}."
                )
        return ExpandingRidgeForecaster(
            target=self.target,
            predictors=self.predictors,
            dataset=self.dataset,
            horizon=self.horizon,
            lags=self.lags,
            min_train=self.min_train,
            alpha=self.alpha,
            eligibility_policy=eligibility_policy,
            information_lag=self.information_lag,
        )

    def with_features(
        self,
        features: Sequence[str],
        *,
        dataset: str,
        alpha: float | None = None,
    ) -> ForecastModelSpec:
        """Return a derived specification with additional unique predictors."""
        predictors = tuple(dict.fromkeys((*self.predictors, *features)))
        return replace(
            self,
            dataset=dataset,
            predictors=predictors,
            alpha=self.alpha if alpha is None else alpha,
        )


ANNUAL_BASELINE_SPEC = ForecastModelSpec(
    dataset="Annual WEO",
    frequency="A",
    target="NGDP_RPCH",
    predictors=(),
    horizon=1,
    lags=2,
    min_train=12,
    alpha=0.0,
    information_lag=0,
)

QUARTERLY_BASELINE_SPEC = ForecastModelSpec(
    dataset="Quarterly QNEA",
    frequency="Q",
    target="NGDP_R_YOY_PCH",
    predictors=(),
    horizon=4,
    lags=8,
    min_train=32,
    alpha=0.0,
    information_lag=1,
)

ANNUAL_COMMON_MACRO_SPEC = ForecastModelSpec(
    dataset="Annual: common macro",
    frequency="A",
    target="NGDP_RPCH",
    predictors=("PCPIPCH", "LUR"),
    horizon=1,
    lags=1,
    min_train=12,
    information_lag=0,
)

QUARTERLY_COMMON_MACRO_SPEC = ForecastModelSpec(
    dataset="Quarterly: common macro",
    frequency="Q",
    target="NGDP_R_YOY_PCH",
    predictors=("PCPI_YOY_PCH", "LUR"),
    horizon=4,
    lags=4,
    min_train=32,
    information_lag=1,
)
