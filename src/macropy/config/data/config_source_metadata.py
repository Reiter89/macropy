"""Shared metadata model for economic data sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EconomicSourceConfig:
    """Static metadata describing one economic data source.

    Fetchers use this for source identity and output concepts.  Orchestration
    code uses it to apply source-level feature rules without hard-coding every
    source in the master workflow.
    """

    source_name: str
    native_frequency: str
    default_concepts: Sequence[str] = field(default_factory=tuple)
    level_concepts: Sequence[str] = field(default_factory=tuple)
    output_concepts: Sequence[str] = field(default_factory=tuple)
    dataset_id: str | None = None
    base_url: str | None = None
    router: Mapping[str, str] = field(default_factory=dict)
    supported_areas: Sequence[str] = field(default_factory=tuple)
    derived_signal_concepts: Sequence[str] = field(default_factory=tuple)
    supplements: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    supported_frequencies: Sequence[str] = field(default_factory=tuple)
    frequency_concepts: Mapping[str, Sequence[str]] = field(default_factory=dict)
    aggregation_rules: Mapping[str, str] = field(default_factory=dict)
    release_lags: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject malformed source capability metadata at construction time."""
        if not self.source_name or self.source_name != self.source_name.upper():
            raise ValueError("source_name must be a non-empty uppercase identifier")
        if self.native_frequency not in {"A", "Q", "M", "mixed"}:
            raise ValueError(f"Unsupported native_frequency '{self.native_frequency}'.")
        frequencies = tuple(self.supported_frequencies)
        invalid_frequencies = sorted(set(frequencies) - {"A", "Q"})
        if invalid_frequencies:
            raise ValueError(f"Unsupported source frequencies: {invalid_frequencies}")
        unknown_frequency_keys = sorted(set(self.frequency_concepts) - set(frequencies))
        if unknown_frequency_keys:
            raise ValueError(
                "frequency_concepts contains frequencies not declared in "
                f"supported_frequencies: {unknown_frequency_keys}"
            )
        output_duplicates = _duplicates(self.concepts)
        if output_duplicates:
            raise ValueError(f"Duplicate output concepts: {output_duplicates}")
        concepts = set(self.concepts)
        for frequency, configured in self.frequency_concepts.items():
            duplicates = _duplicates(configured)
            if duplicates:
                raise ValueError(f"Duplicate {frequency} concepts: {duplicates}")
            missing = sorted(set(configured) - concepts)
            if missing:
                raise ValueError(
                    f"{frequency} concepts are absent from output_concepts: {missing}"
                )
        invalid_rules = {
            concept: rule
            for concept, rule in self.aggregation_rules.items()
            if rule not in {"last", "mean", "sum"}
        }
        if invalid_rules:
            raise ValueError(f"Unsupported aggregation rules: {invalid_rules}")
        invalid_lags = {
            concept: lag
            for concept, lag in self.release_lags.items()
            if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0
        }
        if invalid_lags:
            raise ValueError(
                f"Release lags must be non-negative integers: {invalid_lags}"
            )

    @property
    def concepts(self) -> list[str]:
        """Canonical concept columns produced by this source."""
        return list(self.output_concepts or self.default_concepts)

    def concepts_for(self, frequency: str) -> list[str]:
        """Return default output concepts enabled for a workflow frequency."""
        value = str(frequency).strip().upper()
        aliases = {"ANNUAL": "A", "YEARLY": "A", "Y": "A", "QUARTERLY": "Q"}
        normalised = aliases.get(value, value)
        if normalised not in {"A", "Q"}:
            raise ValueError("frequency must be annual ('A') or quarterly ('Q')")
        if self.supported_frequencies and normalised not in self.supported_frequencies:
            return []
        configured = self.frequency_concepts.get(normalised)
        return list(configured) if configured is not None else self.concepts


def _duplicates(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)
