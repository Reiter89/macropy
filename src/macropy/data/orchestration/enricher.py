"""Panel enrichment helpers for multi-source economic datasets."""

from __future__ import annotations

from collections.abc import Mapping
from logging import getLogger as setup_logger

import pandas as pd

from macropy.analysis.transformation.derived import DerivedIndicators
from macropy.config.data.config_source_metadata import EconomicSourceConfig

__all__ = ["PanelEnricher"]

logger = setup_logger(__name__)


class PanelEnricher:
    """Join source panels and add standard derived features."""

    def __init__(self, base_panel: pd.DataFrame) -> None:
        self._base_panel = base_panel

    def build(
        self,
        source_panels: Mapping[str, pd.DataFrame],
        source_configs: Mapping[str, EconomicSourceConfig],
    ) -> pd.DataFrame:
        """Return the full enriched panel.

        The first step enriches the base panel with IMF-style features.  Each
        additional source panel is then joined and processed according to its
        source metadata.
        """
        enriched = self._add_standard_features(
            self._base_panel.copy(),
            source_configs["IMF"],
            add_yoy=True,
        )

        for source_name, panel in source_panels.items():
            if source_name == "IMF":
                continue
            config = source_configs[source_name]
            if panel.empty:
                logger.info("PanelEnricher: no %s data to join.", source_name)
                continue

            enriched = enriched.join(
                panel.set_index(["REF_AREA", "TIME_PERIOD"]),
                how="left",
            )
            enriched = self._add_standard_features(enriched, config)
            if config.derived_signal_concepts:
                enriched = DerivedIndicators(enriched).add_yield_signals().build()

            logger.info(
                "PanelEnricher: %s enriched - %d rows, %d columns.",
                source_name,
                len(enriched),
                len(enriched.columns),
            )

        logger.info(
            "PanelEnricher: final panel - %d rows, %d columns.",
            len(enriched),
            len(enriched.columns),
        )
        return enriched

    @staticmethod
    def _add_standard_features(
        panel: pd.DataFrame,
        config: EconomicSourceConfig,
        add_yoy: bool = False,
    ) -> pd.DataFrame:
        concepts = [c for c in config.concepts if c in panel.columns]
        level_concepts = [c for c in config.level_concepts if c in panel.columns]

        derived = (
            DerivedIndicators(panel)
            .add_lags(concepts, lags=[1])
            .add_rolling_mean(concepts, window=5)
            .add_zscore(concepts, across="time")
        )
        if add_yoy:
            derived = derived.add_yoy(level_concepts)
        return derived.add_hp_cycle(level_concepts).build()
