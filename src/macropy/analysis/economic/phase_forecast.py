"""PhaseForecast — translate any IMF forecast panel into phase labels.

Takes the output of ``ARIMAForecast.fit_predict()``, ``VARForecast.fit_predict()``,
or ``BVARForecast.fit_predict()`` and converts each (country, future-year)
row into a business-cycle phase label by passing the forecast values through
``RegimeDetector.detect_multivariate()``.

The class handles the three different column schemas automatically:

* **ARIMA** — columns ``forecast``, ``lower_ci``, ``upper_ci`` (single indicator).
  The caller must specify which indicator the ARIMA forecast represents via the
  ``arima_indicator`` parameter so the values can be slotted into the correct
  column of the combined panel.
* **VAR / BVAR** — columns ``{indicator}``, ``{indicator}_lower*``,
  ``{indicator}_upper*``.  The point-forecast columns (no suffix) are extracted
  automatically.

The actuals panel is prepended to the forecast panel so the ``RegimeDetector``
has full historical context when applying the rule-set.  Only the forecast-
horizon rows are returned in the output.

Example
-------
>>> from macropy.analysis.economic.phase_forecast import PhaseForecast
>>> from macropy.analysis.economic.regime import RegimeDetector
>>>
>>> detector = RegimeDetector(actuals_panel)
>>> pf = PhaseForecast(
...     actuals_panel=actuals_panel,
...     forecast_panel=vf.fit_predict(),
...     detector=detector,
... )
>>> labels = pf.classify()
>>> labels.columns
Index(['phase_label', 'phase_prob'])
"""

from __future__ import annotations

import re
from logging import getLogger as setup_logger
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from macropy.config.analysis.config_schema import PANEL_SCHEMA

__all__ = ["PhaseForecast"]

logger = setup_logger(__name__)

_AREA = PANEL_SCHEMA["area_col"]
_TIME = PANEL_SCHEMA["time_col"]

# Regex patterns that identify CI / uncertainty columns — these are stripped
# when extracting point-forecast columns from VAR / BVAR output.
_CI_PATTERN = re.compile(
    r"_(lower|upper|lower\d+|upper\d+|ci|lower_ci|upper_ci)$", re.IGNORECASE
)

# All phase labels emitted by RegimeDetector.detect_multivariate().
_PHASE_LABELS: Tuple[str, ...] = (
    "expansion",
    "overheating",
    "stagflation",
    "recession",
    "recovery",
    "unknown",
)


class PhaseForecast:
    """Translate a forecast panel into business-cycle phase labels.

    Parameters
    ----------
    actuals_panel:
        Canonical wide MultiIndex ``(REF_AREA, TIME_PERIOD)`` panel of
        historical actuals.  Used to provide historical context so the
        regime detector can evaluate lag-based rules (e.g. the unemployment
        change signal in ``detect_multivariate``).
    forecast_panel:
        Output of ``ARIMAForecast.fit_predict()``,
        ``VARForecast.fit_predict()``, or ``BVARForecast.fit_predict()``.
        Must have the same ``(REF_AREA, TIME_PERIOD)`` MultiIndex.
    detector:
        A *configured* ``RegimeDetector`` instance.  The instance carries the
        ``growth_col`` and ``threshold`` settings; ``detect_multivariate``
        is called on the combined (actuals + forecast) panel.
    arima_indicator:
        Required when *forecast_panel* is ARIMA output (columns ``forecast``,
        ``lower_ci``, ``upper_ci``).  Specifies which IMF indicator the
        ``forecast`` column represents (e.g. ``"NGDP_RPCH"``).  Ignored for
        VAR/BVAR output.
    inflation_col:
        Column name for the inflation indicator passed to
        ``detect_multivariate`` (default ``"PCPIPCH"``).
    unemployment_col:
        Column name for the unemployment indicator (default ``"LUR"``).
        Pass ``None`` to disable the unemployment signal.
    """

    def __init__(
        self,
        actuals_panel: pd.DataFrame,
        forecast_panel: pd.DataFrame,
        detector: "RegimeDetector",  # noqa: F821
        arima_indicator: Optional[str] = None,
        inflation_col: str = "PCPIPCH",
        unemployment_col: Optional[str] = "LUR",
    ) -> None:
        if not isinstance(forecast_panel.index, pd.MultiIndex):
            raise ValueError(
                "forecast_panel must have a (REF_AREA, TIME_PERIOD) MultiIndex."
            )
        if not isinstance(actuals_panel.index, pd.MultiIndex):
            raise ValueError(
                "actuals_panel must have a (REF_AREA, TIME_PERIOD) MultiIndex."
            )

        self._actuals = actuals_panel
        self._raw_forecast = forecast_panel
        self._detector = detector
        self._arima_indicator = arima_indicator
        self._inflation_col = inflation_col
        self._unemployment_col = unemployment_col

        self._point_forecast: Optional[pd.DataFrame] = None  # set on first classify()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self) -> pd.DataFrame:
        """Return phase labels for every (country, forecast year).

        Returns
        -------
        pandas.DataFrame
            Index: ``(REF_AREA, TIME_PERIOD)`` — forecast horizon only.
            Columns:

            * ``phase_label`` — string regime name from
              ``RegimeDetector.detect_multivariate()``.
            * ``phase_prob``  — ``NaN`` (deterministic call).
              Use :meth:`classify_probs` for a full probability distribution.
        """
        point_fc = self._extract_point_forecast()
        self._point_forecast = point_fc

        self._build_combined_panel(point_fc)

        regimes = self._detector.detect_multivariate(
            inflation_col=self._inflation_col,
            unemployment_col=self._unemployment_col,
        )

        # Keep only forecast-horizon rows (years not in actuals).
        forecast_years = point_fc.index.get_level_values(1).unique()
        mask = regimes.index.get_level_values(1).isin(forecast_years)
        fc_regimes = regimes[mask]

        result = fc_regimes.rename("phase_label").to_frame()
        result["phase_prob"] = np.nan
        return result

    @property
    def point_forecast(self) -> Optional[pd.DataFrame]:
        """The extracted point-forecast panel (set after calling ``classify()``)."""
        return self._point_forecast

    def classify_probs(
        self,
        n_samples: int = 500,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Monte-Carlo phase-probability distribution by sampling CI bands.

        For each indicator with available lower/upper CI columns, draws
        ``n_samples`` realisations from
        :math:`\\mathcal{N}(\\text{point\\_forecast},\\,\\sigma)` where
        :math:`\\sigma = (\\text{upper} - \\text{lower}) / (2 \\times 1.96)`,
        classifies each realisation, and counts phase frequencies.

        When no CI columns are present, all samples are identical to the
        point forecast, so ``phase_prob`` equals 1.0 for the deterministic
        phase.

        Parameters
        ----------
        n_samples:
            Number of Monte-Carlo draws per indicator-year.  Default 500.
        seed:
            Random seed for reproducibility.  Default 42.

        Returns
        -------
        pandas.DataFrame
            Index: ``(REF_AREA, TIME_PERIOD)`` — forecast horizon only.
            Columns:

            * ``phase_label``      — mode phase across all samples.
            * ``phase_prob``       — fraction of samples in the mode phase.
            * ``expansion_prob``   — fraction of samples classified
              ``"expansion"``.
            * ``overheating_prob`` — likewise for ``"overheating"``.
            * ``stagflation_prob`` — likewise for ``"stagflation"``.
            * ``recession_prob``   — likewise for ``"recession"``.
            * ``recovery_prob``    — likewise for ``"recovery"``.
            * ``unknown_prob``     — likewise for ``"unknown"``.
        """
        point_fc = self._extract_point_forecast()
        self._point_forecast = point_fc
        sigmas = self._extract_ci_sigmas()

        # Build baseline combined panel so detector panel is set correctly.
        combined_base = self._build_combined_panel(point_fc)
        forecast_years = point_fc.index.get_level_values(1).unique()

        rng = np.random.default_rng(seed)
        # {(REF_AREA, TIME_PERIOD): {phase: count}}
        phase_counts: Dict[Any, Dict[str, int]] = {}

        for _ in range(n_samples):
            if sigmas:
                perturbed = point_fc.copy()
                for ind, sigma in sigmas.items():
                    if ind in perturbed.columns:
                        noise = rng.standard_normal(size=len(sigma)) * sigma.values
                        perturbed[ind] = (perturbed[ind] + noise).values
            else:
                perturbed = point_fc

            self._build_combined_panel(perturbed)
            labels = self._detector.detect_multivariate(
                inflation_col=self._inflation_col,
                unemployment_col=self._unemployment_col,
            )
            mask = labels.index.get_level_values(1).isin(forecast_years)
            for idx, lbl in labels[mask].items():
                bucket = phase_counts.setdefault(idx, {p: 0 for p in _PHASE_LABELS})
                bucket[str(lbl)] = bucket.get(str(lbl), 0) + 1

        # Restore the point-forecast combined panel.
        self._detector._panel = combined_base

        # Build output DataFrame.
        indices: List[Any] = sorted(phase_counts.keys())
        rows: List[Dict[str, Any]] = []
        for idx in indices:
            counts = phase_counts[idx]
            total = max(sum(counts.values()), 1)
            phase_label = max(counts, key=counts.__getitem__)
            row: Dict[str, Any] = {
                "phase_label": phase_label,
                "phase_prob": round(counts[phase_label] / total, 4),
            }
            for p in _PHASE_LABELS:
                row[f"{p}_prob"] = round(counts.get(p, 0) / total, 4)
            rows.append(row)

        mi = pd.MultiIndex.from_tuples(indices, names=[_AREA, _TIME])
        return pd.DataFrame(rows, index=mi)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_point_forecast(self) -> pd.DataFrame:
        """Extract point-forecast columns from the raw forecaster output.

        Returns a DataFrame with the same columns as the actuals panel
        (filling missing indicators with NaN).
        """
        raw = self._raw_forecast
        cols = list(raw.columns)

        # ---- ARIMA schema: has a 'forecast' column ----
        if "forecast" in cols:
            if self._arima_indicator is None:
                raise ValueError(
                    "arima_indicator must be specified when using ARIMA forecast output "
                    "(which has a 'forecast' column instead of named indicator columns)."
                )
            point = raw[["forecast"]].rename(
                columns={"forecast": self._arima_indicator}
            )

        # ---- VAR / BVAR schema: named indicator columns + CI suffixes ----
        else:
            point_cols = [c for c in cols if not _CI_PATTERN.search(c)]
            if not point_cols:
                raise ValueError(
                    "Could not identify point-forecast columns in forecast_panel. "
                    f"Available columns: {cols}"
                )
            point = raw[point_cols]

        # Align to actuals schema (fill missing columns with NaN)
        for col in self._actuals.columns:
            if col not in point.columns:
                point = point.copy()
                point[col] = np.nan

        return point[list(self._actuals.columns)]

    def _extract_ci_sigmas(self) -> Dict[str, pd.Series]:
        """Return ``{indicator: sigma_series}`` for each indicator with CI columns.

        Sigma is derived as ``(upper - lower) / (2 * 1.96)``, clipped to ≥ 0.
        """
        raw = self._raw_forecast
        cols = list(raw.columns)
        result: Dict[str, pd.Series] = {}

        if "forecast" in cols:
            # ARIMA schema.
            if "lower_ci" in cols and "upper_ci" in cols:
                sigma = ((raw["upper_ci"] - raw["lower_ci"]) / (2 * 1.96)).clip(lower=0)
                ind = self._arima_indicator or "_arima"
                result[ind] = sigma
        else:
            # VAR / BVAR schema: match per-indicator CI pairs.
            point_cols = [c for c in cols if not _CI_PATTERN.search(c)]
            for ind in point_cols:
                prefix = ind + "_"
                lowers = [
                    c
                    for c in cols
                    if c.startswith(prefix) and re.search(r"lower", c, re.IGNORECASE)
                ]
                uppers = [
                    c
                    for c in cols
                    if c.startswith(prefix) and re.search(r"upper", c, re.IGNORECASE)
                ]
                if lowers and uppers:
                    sigma = ((raw[uppers[0]] - raw[lowers[0]]) / (2 * 1.96)).clip(
                        lower=0
                    )
                    result[ind] = sigma
        return result

    def _build_combined_panel(self, point_fc: pd.DataFrame) -> pd.DataFrame:
        """Concatenate actuals + point forecast, update the detector's panel."""
        combined = pd.concat([self._actuals, point_fc]).sort_index()
        # Rebuild the detector on the combined panel so detect_multivariate
        # has full historical context including the forecast rows.
        self._detector._panel = combined
        return combined
