"""Reusable completeness, freshness, and model-readiness contracts."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from macropy.analysis.economic.frequency import infer_panel_frequency, period_distance

__all__ = [
    "IndicatorQualityRequirement",
    "DataQualityContract",
    "DataQualityReport",
    "QUARTERLY_MONITOR_CONTRACT",
    "evaluate_data_quality",
]


@dataclass(frozen=True)
class IndicatorQualityRequirement:
    """Minimum usable history and recency required for one indicator."""

    concept: str
    min_observations: int = 1
    min_coverage_ratio: float = 0.0
    max_staleness_periods: int | None = None

    def __post_init__(self) -> None:
        if not self.concept:
            raise ValueError("Quality requirement concept must not be empty.")
        if self.min_observations < 0:
            raise ValueError("min_observations must be non-negative.")
        if not 0.0 <= self.min_coverage_ratio <= 1.0:
            raise ValueError("min_coverage_ratio must be between 0 and 1.")
        if self.max_staleness_periods is not None and self.max_staleness_periods < 0:
            raise ValueError("max_staleness_periods must be non-negative.")


@dataclass(frozen=True)
class DataQualityContract:
    """Named requirements for one analytical use case."""

    name: str
    frequency: str
    indicators: tuple[IndicatorQualityRequirement, ...]
    min_complete_periods: int = 0
    reference_policy: str = "panel_latest"

    def __post_init__(self) -> None:
        frequency = self.frequency.upper()
        if frequency not in {"A", "Q"}:
            raise ValueError("Quality contract frequency must be 'A' or 'Q'.")
        object.__setattr__(self, "frequency", frequency)
        if not self.name:
            raise ValueError("Quality contract name must not be empty.")
        if not self.indicators:
            raise ValueError("Quality contract must contain indicator requirements.")
        concepts = [requirement.concept for requirement in self.indicators]
        if len(concepts) != len(set(concepts)):
            raise ValueError("Quality contract concepts must be unique.")
        if self.min_complete_periods < 0:
            raise ValueError("min_complete_periods must be non-negative.")
        if self.reference_policy not in {"panel_latest", "latest_completed"}:
            raise ValueError(
                "reference_policy must be 'panel_latest' or 'latest_completed'."
            )

    @property
    def concepts(self) -> tuple[str, ...]:
        return tuple(requirement.concept for requirement in self.indicators)


@dataclass(frozen=True)
class DataQualityReport:
    """Detailed indicator checks and country-level readiness outcomes."""

    contract: DataQualityContract
    indicators: pd.DataFrame
    countries: pd.DataFrame

    @property
    def is_ready(self) -> bool:
        return bool(not self.countries.empty and self.countries["is_ready"].all())

    def failures(self) -> pd.DataFrame:
        """Return only failed country-indicator checks."""
        if self.indicators.empty:
            return self.indicators.copy()
        return self.indicators.loc[~self.indicators["is_ready"]].copy()


QUARTERLY_MONITOR_CONTRACT = DataQualityContract(
    name="quarterly_monitor",
    frequency="Q",
    indicators=(
        IndicatorQualityRequirement("NGDP_R_YOY_PCH", 8, 0.5, 2),
        IndicatorQualityRequirement("PCPI_YOY_PCH", 8, 0.5, 2),
        IndicatorQualityRequirement("LUR", 8, 0.5, 2),
    ),
    min_complete_periods=8,
    reference_policy="latest_completed",
)


def evaluate_data_quality(
    panel: pd.DataFrame,
    contract: DataQualityContract,
) -> DataQualityReport:
    """Evaluate one canonical panel against a named quality contract."""
    frequency = infer_panel_frequency(panel)
    if frequency != contract.frequency:
        raise ValueError(
            f"Contract frequency {contract.frequency} does not match panel {frequency}."
        )
    areas = tuple(pd.Index(panel.index.get_level_values("REF_AREA")).unique())
    if contract.reference_policy == "latest_completed":
        reference = (
            pd.Period.now("Q") - 1 if frequency == "Q" else pd.Timestamp.now().year - 1
        )
    else:
        reference = panel.index.get_level_values("TIME_PERIOD").max()
    indicator_rows: list[dict[str, object]] = []
    country_rows: list[dict[str, object]] = []

    for area in areas:
        country = panel.loc[area].sort_index()
        expected = int(pd.Index(country.index).nunique())
        failed: list[str] = []
        missing: list[str] = []
        for requirement in contract.indicators:
            concept = requirement.concept
            series = country[concept] if concept in country else pd.Series(dtype=float)
            observed = series.dropna()
            observations = int(len(observed))
            coverage = observations / expected if expected else 0.0
            latest = observed.index.max() if observations else pd.NaT
            staleness = period_distance(latest, reference) if observations else None
            reasons: list[str] = []
            if concept not in country:
                missing.append(concept)
                reasons.append("missing concept")
            if observations < requirement.min_observations:
                reasons.append(
                    f"observations {observations} < {requirement.min_observations}"
                )
            if coverage < requirement.min_coverage_ratio:
                reasons.append(
                    f"coverage {coverage:.2f} < {requirement.min_coverage_ratio:.2f}"
                )
            if requirement.max_staleness_periods is not None and (
                staleness is None or staleness > requirement.max_staleness_periods
            ):
                reasons.append(
                    f"staleness {staleness} > {requirement.max_staleness_periods}"
                )
            ready = not reasons
            if not ready:
                failed.append(concept)
            indicator_rows.append(
                {
                    "contract": contract.name,
                    "REF_AREA": area,
                    "CONCEPT": concept,
                    "observations": observations,
                    "expected_observations": expected,
                    "coverage_ratio": coverage,
                    "latest_period": latest,
                    "staleness_periods": staleness,
                    "minimum_observations": requirement.min_observations,
                    "minimum_coverage_ratio": requirement.min_coverage_ratio,
                    "maximum_staleness_periods": requirement.max_staleness_periods,
                    "is_ready": ready,
                    "reason": "; ".join(reasons),
                }
            )

        available = [concept for concept in contract.concepts if concept in country]
        complete = (
            country[available].dropna()
            if len(available) == len(contract.concepts)
            else country.iloc[0:0]
        )
        complete_periods = int(len(complete))
        country_rows.append(
            {
                "contract": contract.name,
                "REF_AREA": area,
                "required_concepts": contract.concepts,
                "missing_concepts": tuple(missing),
                "failed_concepts": tuple(failed),
                "complete_periods": complete_periods,
                "latest_complete_period": (
                    complete.index.max() if complete_periods else pd.NaT
                ),
                "minimum_complete_periods": contract.min_complete_periods,
                "is_ready": not failed
                and complete_periods >= contract.min_complete_periods,
            }
        )

    return DataQualityReport(
        contract=contract,
        indicators=pd.DataFrame(indicator_rows),
        countries=pd.DataFrame(country_rows),
    )
