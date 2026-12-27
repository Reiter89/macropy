"""Integrated annual-structural and quarterly-current economic outlook."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from macropy.analysis.economic.economic_clock import EconomicClock
from macropy.analysis.economic.regime import RegimeDetector
from macropy.config.analysis.config_profiles import feature_profile

__all__ = ["EconomicOutlook"]


@dataclass(frozen=True)
class EconomicOutlook:
    """Synthesize annual structure and quarterly conditions without resampling.

    The two source panels remain separate. Methods return explicit synthesis
    tables while retaining the latest observed quarterly period used for cycle
    classification.
    """

    annual_panel: pd.DataFrame
    quarterly_panel: pd.DataFrame

    def __post_init__(self) -> None:
        self._validate_panel(self.annual_panel, "annual")
        self._validate_panel(self.quarterly_panel, "quarterly")

    @classmethod
    def from_fetchers(cls, annual, quarterly) -> "EconomicOutlook":
        """Build from completed ``AnnualFetcher`` and ``QuarterlyFetcher`` objects."""
        return cls(annual_panel=annual.enriched, quarterly_panel=quarterly.enriched)

    def cycle_assessment(self) -> pd.DataFrame:
        """Return the latest real-growth regime and growth-inflation quadrant."""
        regimes = self.regime_history()
        quadrants = self.clock_history()[["quadrant"]]
        return pd.concat([regimes, quadrants], axis=1).groupby(level="REF_AREA").tail(1)

    def regime_history(self) -> pd.Series:
        """Return canonical descriptive regimes for complete quarterly inputs."""
        required = ["NGDP_R_YOY_PCH", "PCPI_YOY_PCH"]
        self._require(self.quarterly_panel, required, "quarterly")
        cycle_panel = self.quarterly_panel.dropna(subset=required)
        return RegimeDetector(cycle_panel).detect().rename("regime")

    def clock_history(self) -> pd.DataFrame:
        """Return the complete quarterly growth-inflation clock classification."""
        required = ["NGDP_R_YOY_PCH", "PCPI_YOY_PCH"]
        self._require(self.quarterly_panel, required, "quarterly")
        cycle_panel = self.quarterly_panel.dropna(subset=required)
        return EconomicClock(cycle_panel).classify()

    def integrated_snapshot(self) -> pd.DataFrame:
        """Place annual growth beside the latest genuine quarterly conditions."""
        self._require(self.annual_panel, ["NGDP_RPCH"], "annual")
        self._require(
            self.quarterly_panel,
            ["NGDP_R_YOY_PCH", "PCPI_YOY_PCH"],
            "quarterly",
        )
        annual_growth = (
            self.annual_panel["NGDP_RPCH"]
            .groupby(level="REF_AREA")
            .last()
            .rename("annual_growth")
        )
        cycle = self.cycle_assessment().reset_index(level="TIME_PERIOD")
        cycle = cycle.rename(columns={"TIME_PERIOD": "latest_quarter"})
        quarterly_values = []
        for country, row in cycle.iterrows():
            period = row["latest_quarter"]
            values = self.quarterly_panel.loc[(country, period)]
            quarterly_values.append(
                {
                    "REF_AREA": country,
                    "quarterly_growth": values["NGDP_R_YOY_PCH"],
                    "quarterly_inflation": values["PCPI_YOY_PCH"],
                }
            )
        current = pd.DataFrame(quarterly_values).set_index("REF_AREA")
        return annual_growth.to_frame().join(current, how="outer").join(cycle)

    def risk_dashboard(self) -> pd.DataFrame:
        """Combine structural WEO risks with timely quarterly financial risks."""
        annual_concepts = [
            concept
            for concept in ("GGXWDG_NGDP", "GGXCNL_NGDP", "BCA_NGDPD")
            if concept in self.annual_panel
        ]
        quarterly_concepts = [
            concept
            for concept in feature_profile("financial_conditions")
            if concept in self.quarterly_panel
        ]
        annual = self.annual_panel[annual_concepts].groupby(level="REF_AREA").last()
        quarterly = (
            self.quarterly_panel[quarterly_concepts].groupby(level="REF_AREA").last()
        )
        return annual.join(quarterly, how="outer")

    @staticmethod
    def _validate_panel(panel: pd.DataFrame, label: str) -> None:
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError(f"{label} panel must use (REF_AREA, TIME_PERIOD) index.")

    @staticmethod
    def _require(panel: pd.DataFrame, concepts: list[str], label: str) -> None:
        missing = [concept for concept in concepts if concept not in panel]
        if missing:
            raise ValueError(f"{label} panel is missing concepts: {missing}")
