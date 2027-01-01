"""Map provider fetcher frames to the canonical indicator-observation shape."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from macropy.data.core.periods import normalise_periods

OBSERVATION_COLUMNS = (
    "source_name",
    "frequency",
    "concept",
    "ref_area",
    "time_period",
    "value",
    "is_forecast",
)


class ProviderMapper:
    """Normalize one provider's wide fetcher output to canonical observations."""

    source_name: str
    frequency: str | None = None

    def map(
        self,
        frame: pd.DataFrame,
        *,
        frequency: str | None = None,
        concepts: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        selected_frequency = (frequency or self.frequency or "A").upper()
        if self.frequency is not None and selected_frequency != self.frequency:
            raise ValueError(
                f"{type(self).__name__} only maps {self.frequency} observations."
            )
        required = {"REF_AREA", "TIME_PERIOD"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"Provider frame is missing required columns: {sorted(missing)}"
            )
        excluded = required | {"is_forecast"}
        available = [str(column) for column in frame.columns if column not in excluded]
        selected = list(concepts) if concepts is not None else available
        absent = [concept for concept in selected if concept not in available]
        if not selected:
            return pd.DataFrame(columns=OBSERVATION_COLUMNS)

        # Providers may omit a series column entirely when that indicator has
        # no observations in the requested areas/period. Preserve the other
        # series and let orchestration report the missing coverage.
        data = frame[["REF_AREA", "TIME_PERIOD", *available]].copy()
        for concept in absent:
            data[concept] = pd.NA
        data = data[["REF_AREA", "TIME_PERIOD", *selected]]
        data["REF_AREA"] = data["REF_AREA"].astype(str).str.upper()
        data["TIME_PERIOD"] = normalise_periods(data["TIME_PERIOD"], selected_frequency)
        data["is_forecast"] = (
            frame.get("is_forecast", pd.Series(False, index=frame.index))
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
        observations = data.melt(
            id_vars=["REF_AREA", "TIME_PERIOD", "is_forecast"],
            value_vars=selected,
            var_name="concept",
            value_name="value",
        )
        observations = observations.loc[observations["value"].notna()].copy()
        observations["source_name"] = self.source_name
        observations["frequency"] = selected_frequency
        observations = observations.rename(
            columns={"REF_AREA": "ref_area", "TIME_PERIOD": "time_period"}
        )
        return observations.loc[:, list(OBSERVATION_COLUMNS)].reset_index(drop=True)

    def to_panel(self, observations: pd.DataFrame) -> pd.DataFrame:
        """Convert mapped observations to the canonical wide panel store format."""
        if observations.empty:
            return pd.DataFrame(columns=["REF_AREA", "TIME_PERIOD"])
        panel = observations.pivot(
            index=["ref_area", "time_period"], columns="concept", values="value"
        ).reset_index()
        panel = panel.rename(
            columns={"ref_area": "REF_AREA", "time_period": "TIME_PERIOD"}
        )
        forecast = observations.groupby(["ref_area", "time_period"])[
            "is_forecast"
        ].max()
        panel["is_forecast"] = [
            bool(forecast.get((area, period), False))
            for area, period in zip(
                panel["REF_AREA"], panel["TIME_PERIOD"], strict=False
            )
        ]
        return panel


__all__ = ["OBSERVATION_COLUMNS", "ProviderMapper"]
