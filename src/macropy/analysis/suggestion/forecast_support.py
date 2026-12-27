"""Forecast aggregation and confidence helpers for cycle suggestions."""

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from macropy.analysis.suggestion.cycle_phases import BLEND_PHASES, allocation_phase
from macropy.config.analysis.config_analysis import VAR_DEFAULT_INDICATORS
from macropy.config.analysis.config_regions import (
    COUNTRY_TO_ETF_REGION,
    ETF_REGION_MEMBERS,
)


def _region_suggestions_from_forecast(
    panel: pd.DataFrame,
    forecast: pd.DataFrame,
    requested: Sequence[str],
    countries: Sequence[str],
    gdp_column: str,
    quality: Mapping[str, tuple[float, tuple[str, ...]]] = {},
) -> pd.DataFrame:
    """Aggregate one country forecast table into region-only suggestions."""
    available = set(panel.index.get_level_values("REF_AREA"))
    weights, weighting_method = _regional_weights(panel, countries, gdp_column)
    probability_columns = [f"{phase}_prob" for phase in BLEND_PHASES]
    rows: List[Dict] = []
    for region in requested:
        members = [
            country for country in ETF_REGION_MEMBERS[region] if country in available
        ]
        if not members:
            continue
        regional = forecast.loc[
            forecast.index.get_level_values("REF_AREA").isin(members)
        ]
        for period, period_rows in regional.groupby(level="TIME_PERIOD"):
            active = list(period_rows.index.get_level_values("REF_AREA"))
            active_weights = _normalise_weights(weights, active)
            probabilities = {
                column: _weighted_mean(period_rows[column], active_weights)
                for column in probability_columns
                if column in period_rows
            }
            phase_label = max(probabilities, key=probabilities.get).removesuffix(
                "_prob"
            )
            phase_confidence = probabilities[f"{phase_label}_prob"]
            regional_tilt = _weighted_mean(
                period_rows[f"region_{region}"], active_weights
            )
            model_confidence = _weighted_mean(period_rows["confidence"], active_weights)
            historical_confidence = _weighted_mean(
                period_rows.get(
                    "historical_confidence",
                    pd.Series(1.0, index=period_rows.index),
                ),
                active_weights,
            )
            data_confidence = _weighted_quality(quality, active_weights)
            uncertainty = _weighted_mean(
                period_rows["allocation_uncertainty"].fillna(0.0), active_weights
            )
            scenarios = _phase_scenarios(probabilities, phase_label)
            suggestion_confidence = _suggestion_confidence(
                phase_confidence,
                model_confidence * data_confidence * historical_confidence,
                uncertainty,
            )
            rows.append(
                {
                    "region": region,
                    "TIME_PERIOD": period,
                    "phase_label": phase_label,
                    "allocation_phase": allocation_phase(phase_label),
                    "phase_confidence_pct": round(phase_confidence * 100.0, 1),
                    "regional_tilt": regional_tilt,
                    "suggestion": _tilt_label(regional_tilt),
                    "suggestion_confidence_pct": suggestion_confidence,
                    "data_confidence_pct": round(data_confidence * 100.0, 1),
                    "historical_confidence_pct": round(
                        historical_confidence * 100.0, 1
                    ),
                    "constituent_countries": tuple(active),
                    "weighting_method": weighting_method,
                    "confidence_reasons": _region_confidence_reasons(
                        region, members, active, weighting_method, phase_confidence
                    )
                    + _quality_reasons(quality, active)
                    + _historical_reasons(period_rows),
                    **scenarios,
                    **_allocation_instruction(regional_tilt, suggestion_confidence),
                    **probabilities,
                }
            )
    return pd.DataFrame(rows).set_index(["region", "TIME_PERIOD"])


def _country_sector_suggestions_from_forecast(
    forecast: pd.DataFrame,
    quality: Mapping[str, tuple[float, tuple[str, ...]]] = {},
) -> pd.DataFrame:
    """Convert one country forecast table into long-form sector suggestions."""
    sector_columns = sorted(
        column for column in forecast.columns if column.startswith("sector_")
    )
    rows: List[Dict] = []
    for (country, period), record in forecast.iterrows():
        region = COUNTRY_TO_ETF_REGION.get(str(country), "")
        country_tilt = record.get(f"region_{region}", np.nan) if region else np.nan
        phase_confidence = _finite_float(record.get("phase_prob"))
        if phase_confidence is None:
            phase_confidence = _finite_float(record.get("confidence")) or 0.0
        uncertainty = _finite_float(record.get("allocation_uncertainty")) or 0.0
        data_confidence, quality_reasons = quality.get(str(country), (1.0, ()))
        historical_confidence = (
            _finite_float(record.get("historical_confidence")) or 1.0
        )
        historical_reason = record.get("historical_confidence_reason", "")
        suggestion_confidence = _suggestion_confidence(
            phase_confidence,
            (_finite_float(record.get("confidence")) or 0.0)
            * data_confidence
            * historical_confidence,
            uncertainty,
        )
        reasons = _confidence_reasons(record, uncertainty) + quality_reasons
        if historical_reason:
            reasons = reasons + (str(historical_reason),)
        scenarios = _phase_scenarios_from_record(record)
        for column in sector_columns:
            tilt = float(record[column])
            instruction = _allocation_instruction(tilt, suggestion_confidence)
            rows.append(
                {
                    "REF_AREA": country,
                    "TIME_PERIOD": period,
                    "region": region,
                    "phase_label": record.get("phase_label"),
                    "allocation_phase": record.get("allocation_phase"),
                    "phase_confidence_pct": round(phase_confidence * 100.0, 1),
                    "country_tilt": country_tilt,
                    "sector": column.removeprefix("sector_"),
                    "sector_tilt": tilt,
                    "suggestion": _tilt_label(tilt),
                    "suggestion_confidence_pct": suggestion_confidence,
                    "data_confidence_pct": round(data_confidence * 100.0, 1),
                    "historical_confidence_pct": round(
                        historical_confidence * 100.0, 1
                    ),
                    "confidence_reasons": reasons,
                    **scenarios,
                    **instruction,
                }
            )
    return pd.DataFrame(rows).set_index(["REF_AREA", "TIME_PERIOD", "sector"])


def _sector_suggestions_from_forecast(
    panel: pd.DataFrame,
    forecast: pd.DataFrame,
    countries: Sequence[str],
    gdp_column: str,
    quality: Mapping[str, tuple[float, tuple[str, ...]]] = {},
) -> pd.DataFrame:
    """Aggregate country sector tilts into a sector-only macro view."""
    weights, weighting_method = _regional_weights(panel, countries, gdp_column)
    probability_columns = [f"{phase}_prob" for phase in BLEND_PHASES]
    sector_columns = sorted(
        column for column in forecast.columns if column.startswith("sector_")
    )
    rows: List[Dict] = []
    for period, period_rows in forecast.groupby(level="TIME_PERIOD"):
        active = list(period_rows.index.get_level_values("REF_AREA"))
        active_weights = _normalise_weights(weights, active)
        probabilities = {
            column: _weighted_mean(period_rows[column], active_weights)
            for column in probability_columns
            if column in period_rows
        }
        phase_label = max(probabilities, key=probabilities.get).removesuffix("_prob")
        phase_confidence = probabilities[f"{phase_label}_prob"]
        model_confidence = _weighted_mean(period_rows["confidence"], active_weights)
        historical_confidence = _weighted_mean(
            period_rows.get(
                "historical_confidence",
                pd.Series(1.0, index=period_rows.index),
            ),
            active_weights,
        )
        data_confidence = _weighted_quality(quality, active_weights)
        scenarios = _phase_scenarios(probabilities, phase_label)
        for column in sector_columns:
            sector_tilt = _weighted_mean(period_rows[column], active_weights)
            disagreement = _weighted_std(period_rows[column], active_weights)
            reasons = [
                (
                    "Countries are weighted by latest nominal GDP."
                    if weighting_method == "nominal_gdp"
                    else "Equal country weights used because nominal GDP was unavailable."
                )
            ]
            if phase_confidence < 0.60:
                reasons.append("Country forecasts do not establish a dominant phase.")
            values = [
                value
                for value in (_finite_float(item) for item in period_rows[column])
                if value is not None
            ]
            if values and min(values) < 0.0 < max(values):
                reasons.append("Countries have conflicting sector tilts.")
            elif disagreement >= 0.50:
                reasons.append("Country sector tilts differ materially.")
            suggestion_confidence = round(
                _suggestion_confidence(
                    phase_confidence,
                    model_confidence * historical_confidence,
                    0.0,
                )
                * data_confidence
                * max(0.0, 1.0 - min(disagreement, 2.0) / 2.0),
                1,
            )
            rows.append(
                {
                    "TIME_PERIOD": period,
                    "phase_label": phase_label,
                    "allocation_phase": allocation_phase(phase_label),
                    "phase_confidence_pct": round(phase_confidence * 100.0, 1),
                    "sector": column.removeprefix("sector_"),
                    "sector_tilt": sector_tilt,
                    "suggestion": _tilt_label(sector_tilt),
                    "suggestion_confidence_pct": suggestion_confidence,
                    "constituent_countries": tuple(active),
                    "weighting_method": weighting_method,
                    "data_confidence_pct": round(data_confidence * 100.0, 1),
                    "historical_confidence_pct": round(
                        historical_confidence * 100.0, 1
                    ),
                    "confidence_reasons": (
                        tuple(reasons)
                        + _quality_reasons(quality, active)
                        + _historical_reasons(period_rows)
                    ),
                    **scenarios,
                    **_allocation_instruction(sector_tilt, suggestion_confidence),
                    **probabilities,
                }
            )
    return pd.DataFrame(rows).set_index(["TIME_PERIOD", "sector"])


def _region_sector_suggestions_from_forecast(
    panel: pd.DataFrame,
    forecast: pd.DataFrame,
    regional: pd.DataFrame,
    requested: Sequence[str],
    countries: Sequence[str],
    gdp_column: str,
    quality: Mapping[str, tuple[float, tuple[str, ...]]] = {},
) -> pd.DataFrame:
    """Build regional-sector tables from the same country forecast result."""
    available = set(panel.index.get_level_values("REF_AREA"))
    weights, _ = _regional_weights(panel, countries, gdp_column)
    sector_columns = sorted(
        column for column in forecast.columns if column.startswith("sector_")
    )
    rows: List[Dict] = []
    for region in requested:
        members = [
            country for country in ETF_REGION_MEMBERS[region] if country in available
        ]
        regional_forecast = forecast.loc[
            forecast.index.get_level_values("REF_AREA").isin(members)
        ]
        for period, period_rows in regional_forecast.groupby(level="TIME_PERIOD"):
            region_row = regional.loc[(region, period)]
            active = list(period_rows.index.get_level_values("REF_AREA"))
            active_weights = _normalise_weights(weights, active)
            for column in sector_columns:
                sector_tilt = _weighted_mean(period_rows[column], active_weights)
                disagreement = _weighted_std(period_rows[column], active_weights)
                regional_tilt = float(region_row["regional_tilt"])
                combined_view = _combined_view(regional_tilt, sector_tilt)
                combined_tilt = round((regional_tilt + sector_tilt) / 2.0, 4)
                suggestion_confidence = round(
                    float(region_row["suggestion_confidence_pct"])
                    * max(0.0, 1.0 - min(disagreement, 2.0) / 2.0),
                    1,
                )
                reasons = list(region_row["confidence_reasons"])
                if combined_view == "mixed":
                    reasons.append("Regional and sector tilts conflict.")
                elif combined_view == "sector_preference_only":
                    reasons.append(
                        "Broad regional view is neutral; this is a sector-only preference."
                    )
                rows.append(
                    {
                        "region": region,
                        "TIME_PERIOD": period,
                        "phase_label": region_row["phase_label"],
                        "allocation_phase": region_row["allocation_phase"],
                        "phase_confidence_pct": region_row["phase_confidence_pct"],
                        "regional_tilt": regional_tilt,
                        "sector": column.removeprefix("sector_"),
                        "sector_tilt": sector_tilt,
                        "combined_tilt": combined_tilt,
                        "combined_view": combined_view,
                        "suggestion_confidence_pct": suggestion_confidence,
                        "historical_confidence_pct": region_row[
                            "historical_confidence_pct"
                        ],
                        "constituent_countries": region_row["constituent_countries"],
                        "weighting_method": region_row["weighting_method"],
                        "confidence_reasons": tuple(reasons),
                        "upside_phase": region_row["upside_phase"],
                        "upside_probability_pct": region_row["upside_probability_pct"],
                        "downside_phase": region_row["downside_phase"],
                        "downside_probability_pct": region_row[
                            "downside_probability_pct"
                        ],
                        "alternative_phase": region_row["alternative_phase"],
                        "alternative_probability_pct": region_row[
                            "alternative_probability_pct"
                        ],
                        "invalidation_trigger": region_row["invalidation_trigger"],
                        **_allocation_instruction(combined_tilt, suggestion_confidence),
                    }
                )
    return pd.DataFrame(rows).set_index(["region", "TIME_PERIOD", "sector"])


def _finite_float(value: object) -> Optional[float]:
    """Return a finite float or ``None`` for missing/non-numeric values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _phase_scenarios(
    probabilities: Mapping[str, float],
    base_phase: str,
) -> Dict[str, object]:
    """Build traceable upside/downside scenarios and an invalidation trigger."""
    phase_probabilities = {
        key.removesuffix("_prob"): float(value)
        for key, value in probabilities.items()
        if key.endswith("_prob") and _finite_float(value) is not None
    }
    upside = max(
        (phase for phase in ("expansion", "recovery") if phase in phase_probabilities),
        key=phase_probabilities.get,
        default=base_phase,
    )
    downside = max(
        (
            phase
            for phase in ("recession", "stagflation")
            if phase in phase_probabilities
        ),
        key=phase_probabilities.get,
        default=base_phase,
    )
    alternatives = {
        phase: probability
        for phase, probability in phase_probabilities.items()
        if phase != base_phase
    }
    alternative = max(alternatives, key=alternatives.get, default=base_phase)
    base_probability = phase_probabilities.get(base_phase, 0.0)
    return {
        "upside_phase": upside,
        "upside_probability_pct": round(
            phase_probabilities.get(upside, 0.0) * 100.0, 1
        ),
        "downside_phase": downside,
        "downside_probability_pct": round(
            phase_probabilities.get(downside, 0.0) * 100.0, 1
        ),
        "alternative_phase": alternative,
        "alternative_probability_pct": round(
            alternatives.get(alternative, 0.0) * 100.0, 1
        ),
        "invalidation_trigger": (
            f"Review this view if {alternative} probability overtakes "
            f"the {base_phase} base case ({base_probability:.0%})."
        ),
    }


def _phase_scenarios_from_record(record: pd.Series) -> Dict[str, object]:
    """Build scenario fields from one country forecast record."""
    probabilities = {
        f"{phase}_prob": _finite_float(record.get(f"{phase}_prob")) or 0.0
        for phase in BLEND_PHASES
    }
    base_phase = str(record.get("phase_label", "unknown"))
    return _phase_scenarios(probabilities, base_phase)


def _allocation_instruction(tilt: float, confidence_pct: float) -> Dict[str, str]:
    """Translate a relative macro tilt into an instrument-agnostic action."""
    if tilt >= 0.25:
        action = "increase_allocation"
    elif tilt <= -0.25:
        action = "reduce_allocation"
    else:
        action = "hold_benchmark"

    magnitude = abs(tilt)
    if action == "hold_benchmark":
        strength = "neutral"
    elif confidence_pct < 40.0:
        strength = "watchlist"
    elif magnitude >= 1.0 and confidence_pct >= 70.0:
        strength = "strong"
    elif magnitude >= 0.50 and confidence_pct >= 55.0:
        strength = "moderate"
    else:
        strength = "small"

    return {
        "allocation_instruction": action,
        "position_strength": strength,
        "instruction_summary": (
            f"{action.replace('_', ' ')} with {strength} conviction."
        ),
    }


def _with_historical_calibration(
    forecast: pd.DataFrame,
    backtest_result: object | None,
    horizon: int,
) -> pd.DataFrame:
    """Attach optional walk-forward calibration evidence to each forecast row."""
    enriched = forecast.copy()
    factors, reasons = _historical_calibration_by_country(backtest_result, horizon)
    countries = enriched.index.get_level_values("REF_AREA")
    enriched["historical_confidence"] = [
        factors.get(str(country), 1.0) for country in countries
    ]
    enriched["historical_confidence_reason"] = [
        reasons.get(str(country), "") for country in countries
    ]
    return enriched


def _historical_calibration_by_country(
    backtest_result: object | None,
    horizon: int,
    minimum_observations: int = 5,
) -> tuple[Dict[str, float], Dict[str, str]]:
    """Return confidence factors from an optional PipelineBacktest result.

    Only historical *overconfidence* lowers confidence.  The factor is the
    ratio of realised phase accuracy to stated confidence, clipped to avoid a
    single weak backtest eliminating an otherwise valid current suggestion.
    """
    table = getattr(backtest_result, "by_country_horizon", None)
    if not isinstance(table, pd.DataFrame) or table.empty:
        return {}, {}
    horizon_column = next(
        (column for column in ("years_ahead", "periods_ahead") if column in table),
        None,
    )
    required = {
        "REF_AREA",
        "phase_accuracy",
        "mean_predicted_confidence",
        "n_obs",
    }
    if horizon_column is None or not required.issubset(table.columns):
        return {}, {}

    factors: Dict[str, float] = {}
    reasons: Dict[str, str] = {}
    for _, row in table.loc[table[horizon_column] == horizon].iterrows():
        country = str(row["REF_AREA"])
        n_obs = _finite_float(row["n_obs"]) or 0.0
        accuracy = _finite_float(row["phase_accuracy"])
        stated = _finite_float(row["mean_predicted_confidence"])
        if n_obs < minimum_observations or accuracy is None or stated is None:
            factors[country] = 0.85
            reasons[country] = (
                f"Historical calibration uses fewer than {minimum_observations} "
                f"matching horizon observations (n={int(n_obs)})."
            )
            continue
        factor = min(1.0, max(0.50, accuracy / max(stated, 0.01)))
        factors[country] = factor
        if factor < 1.0:
            reasons[country] = (
                "Historical phase accuracy "
                f"({accuracy:.0%}) was below stated confidence ({stated:.0%}) "
                f"at horizon {horizon}; confidence adjusted downward."
            )
        else:
            reasons[country] = (
                f"Historical phase calibration was not overconfident at horizon {horizon} "
                f"(accuracy {accuracy:.0%}, stated confidence {stated:.0%})."
            )
    return factors, reasons


def _historical_reasons(forecast: pd.DataFrame) -> tuple[str, ...]:
    """Return unique calibration explanations attached to a forecast slice."""
    if "historical_confidence_reason" not in forecast:
        return ()
    return tuple(
        dict.fromkeys(
            str(reason) for reason in forecast["historical_confidence_reason"] if reason
        )
    )


def _quality_by_country(
    quality_report: object | None,
) -> Dict[str, tuple[float, tuple[str, ...]]]:
    """Extract transparent confidence penalties from a data-quality report."""
    countries = getattr(quality_report, "countries", None)
    if not isinstance(countries, pd.DataFrame) or countries.empty:
        return {}
    results: Dict[str, tuple[float, tuple[str, ...]]] = {}
    for _, row in countries.iterrows():
        country = str(row.get("REF_AREA", ""))
        if not country:
            continue
        failed = tuple(row.get("failed_concepts", ()) or ())
        missing = tuple(row.get("missing_concepts", ()) or ())
        ready = bool(row.get("is_ready", True))
        factor = 1.0 if ready else 0.70
        factor *= 0.90 ** len(failed)
        factor *= 0.85 ** len(missing)
        reasons: List[str] = []
        if not ready:
            reasons.append("Data-quality contract is not fully met.")
        if failed:
            reasons.append("Quality failures: " + ", ".join(map(str, failed)) + ".")
        if missing:
            reasons.append("Missing inputs: " + ", ".join(map(str, missing)) + ".")
        results[country] = (max(0.25, factor), tuple(reasons))
    return results


def _forecast_readiness(
    panel: pd.DataFrame,
    countries: Sequence[str],
    method: str,
    horizon: int,
    forecast: pd.DataFrame,
    min_observations: int = 15,
) -> pd.DataFrame:
    """Describe per-country input availability for the current VAR/BVAR run."""
    indicators = tuple(VAR_DEFAULT_INDICATORS)
    rows: List[Dict] = []
    forecasted = set(forecast.index.get_level_values("REF_AREA"))
    for country in countries:
        country_panel = (
            panel.loc[country]
            if country in panel.index.get_level_values("REF_AREA")
            else pd.DataFrame()
        )
        available = tuple(
            indicator
            for indicator in indicators
            if indicator in country_panel and country_panel[indicator].notna().any()
        )
        missing = tuple(
            indicator for indicator in indicators if indicator not in available
        )
        complete = (
            int(country_panel[list(available)].dropna().shape[0])
            if available and not country_panel.empty
            else 0
        )
        reasons: List[str] = []
        if len(available) < 2:
            reasons.append(
                "Fewer than two default VAR predictors are usable for this country."
            )
        if missing:
            reasons.append("Missing predictors: " + ", ".join(missing) + ".")
        if complete < min_observations:
            reasons.append(
                f"Complete observations {complete} < required {min_observations}."
            )
        if country not in forecasted:
            reasons.append("No forecast rows were returned for this country.")
        rows.append(
            {
                "REF_AREA": country,
                "method": method,
                "horizon": horizon,
                "required_indicators": indicators,
                "available_indicators": available,
                "missing_indicators": missing,
                "complete_observations": complete,
                "minimum_observations": min_observations,
                "forecast_available": country in forecasted,
                "is_ready": (
                    len(available) >= 2
                    and complete >= min_observations
                    and country in forecasted
                ),
                "readiness_reasons": tuple(reasons),
            }
        )
    return pd.DataFrame(rows).set_index("REF_AREA")


def _weighted_quality(
    quality: Mapping[str, tuple[float, tuple[str, ...]]],
    weights: Mapping[str, float],
) -> float:
    """Return weighted data confidence; countries without a report are neutral."""
    if not weights:
        return 1.0
    return sum(
        weights[country] * quality.get(country, (1.0, ()))[0] for country in weights
    )


def _quality_reasons(
    quality: Mapping[str, tuple[float, tuple[str, ...]]],
    countries: Sequence[str],
) -> tuple[str, ...]:
    """Deduplicate country-level quality limitations for aggregate views."""
    return tuple(
        dict.fromkeys(
            reason
            for country in countries
            for reason in quality.get(country, (1.0, ()))[1]
        )
    )


def _suggestion_confidence(
    phase_confidence: float,
    model_confidence: float,
    allocation_uncertainty: float,
) -> float:
    """Combine phase certainty, signal support, and tilt dispersion as a percent."""
    certainty = max(0.0, 1.0 - min(max(allocation_uncertainty, 0.0), 2.0) / 2.0)
    return round(
        max(0.0, min(1.0, phase_confidence))
        * max(0.0, min(1.0, model_confidence))
        * certainty
        * 100.0,
        1,
    )


def _tilt_label(tilt: float) -> str:
    """Translate the common -2 to +2 tilt convention into an ETF action."""
    if tilt >= 0.75:
        return "overweight"
    if tilt >= 0.25:
        return "mild_overweight"
    if tilt <= -0.75:
        return "underweight"
    if tilt <= -0.25:
        return "mild_underweight"
    return "neutral"


def _confidence_reasons(record: pd.Series, uncertainty: float) -> tuple[str, ...]:
    """Describe the factors that reduce or support a country-sector view."""
    reasons = list(record.get("notes", ()) or ())
    phase_probability = _finite_float(record.get("phase_prob"))
    if phase_probability is not None and phase_probability < 0.60:
        reasons.append("Phase probabilities are dispersed across outcomes.")
    if uncertainty >= 0.50:
        reasons.append("Sector tilts differ materially across plausible phases.")
    if not reasons:
        reasons.append("Forecast is based on the available macro panel.")
    return tuple(reasons)


def _regional_weights(
    panel: pd.DataFrame,
    countries: Sequence[str],
    gdp_column: str,
) -> tuple[Dict[str, float], str]:
    """Return latest nominal-GDP weights, with explicit equal-weight fallback."""
    if gdp_column in panel.columns:
        latest = (
            panel.loc[
                panel.index.get_level_values("REF_AREA").isin(countries), gdp_column
            ]
            .groupby(level="REF_AREA")
            .last()
        )
        values = {country: _finite_float(latest.get(country)) for country in countries}
        if all(value is not None and value > 0.0 for value in values.values()):
            return {
                country: float(value) for country, value in values.items()
            }, "nominal_gdp"
    return {country: 1.0 for country in countries}, "equal"


def _normalise_weights(
    weights: Dict[str, float], countries: Sequence[str]
) -> Dict[str, float]:
    """Restrict weights to active forecast countries and normalise them."""
    selected = {
        country: max(0.0, float(weights.get(country, 0.0))) for country in countries
    }
    total = sum(selected.values())
    if total <= 0.0:
        return (
            {country: 1.0 / len(selected) for country in selected} if selected else {}
        )
    return {country: value / total for country, value in selected.items()}


def _weighted_mean(series: pd.Series, weights: Dict[str, float]) -> float:
    """Calculate a country-keyed weighted mean while tolerating missing values."""
    values: List[tuple[float, float]] = []
    for index, value in series.items():
        country = index[0] if isinstance(index, tuple) else index
        number = _finite_float(value)
        weight = weights.get(str(country), 0.0)
        if number is not None and weight > 0.0:
            values.append((number, weight))
    denominator = sum(weight for _, weight in values)
    return (
        sum(value * weight for value, weight in values) / denominator
        if denominator
        else 0.0
    )


def _weighted_std(series: pd.Series, weights: Dict[str, float]) -> float:
    """Return weighted cross-country dispersion for one regional sector tilt."""
    mean = _weighted_mean(series, weights)
    values: List[tuple[float, float]] = []
    for index, value in series.items():
        country = index[0] if isinstance(index, tuple) else index
        number = _finite_float(value)
        weight = weights.get(str(country), 0.0)
        if number is not None and weight > 0.0:
            values.append((number, weight))
    denominator = sum(weight for _, weight in values)
    variance = (
        sum(weight * (value - mean) ** 2 for value, weight in values) / denominator
        if denominator
        else 0.0
    )
    return variance**0.5


def _combined_view(regional_tilt: float, sector_tilt: float) -> str:
    """Describe agreement or conflict between a regional and sector view."""
    regional = _tilt_label(regional_tilt)
    sector = _tilt_label(sector_tilt)
    if regional == "neutral":
        return "sector_preference_only" if sector != "neutral" else "neutral"
    if sector == "neutral":
        return "regional_preference_only"
    if regional_tilt * sector_tilt < 0.0:
        return "mixed"
    if regional_tilt > 0.0:
        return "overweight"
    return "underweight"


def _region_confidence_reasons(
    region: str,
    members: Sequence[str],
    active: Sequence[str],
    weighting_method: str,
    phase_confidence: float,
) -> tuple[str, ...]:
    """Explain regional coverage, weighting, and phase-agreement limitations."""
    reasons = []
    missing = sorted(set(members).difference(active))
    if missing:
        reasons.append(f"No forecast was available for: {', '.join(missing)}.")
    if weighting_method == "equal":
        reasons.append(
            "Equal country weights used because nominal GDP was unavailable."
        )
    else:
        reasons.append("Constituent countries are weighted by latest nominal GDP.")
    if phase_confidence < 0.60:
        reasons.append(
            "Constituent forecasts do not establish a dominant regional phase."
        )
    if not reasons:
        reasons.append(
            f"Regional ETF view is derived from {region} constituent forecasts."
        )
    return tuple(reasons)


# ---------------------------------------------------------------------------
# Justification note builder
# ---------------------------------------------------------------------------


def _build_notes(position, signals) -> List[str]:
    """Generate human-readable strings explaining the key signals."""
    notes = []

    phase = position.economic_phase
    notes.append(
        f"Economic phase: {phase.upper()} "
        f"(growth z={position.growth_zscore:+.2f}, "
        f"inflation z={position.inflation_zscore:+.2f}, "
        f"confidence={position.confidence:.0%})"
    )

    if signals.yield_curve_slope is not None:
        slope_desc = "inverted" if signals.yield_curve_slope < 0 else "normal"
        notes.append(
            f"Yield curve: {slope_desc} (slope={signals.yield_curve_slope:+.2f} pp)"
        )

    if signals.real_yield_lt is not None:
        notes.append(f"Real long-term yield: {signals.real_yield_lt:+.2f} %")

    if signals.credit_gap is not None:
        notes.append(f"Credit gap: {signals.credit_gap:+.2f} pp")

    if signals.fci is not None:
        condition = "tight" if signals.fci > 0 else "loose"
        notes.append(f"Synthetic FCI: {condition} ({signals.fci:+.2f})")

    if position.rate_environment != "neutral":
        notes.append(f"Rate environment: {position.rate_environment}")

    comm_parts = []
    for label, trend in [
        ("energy", signals.energy_trend),
        ("metals", signals.metals_trend),
        ("food", signals.food_trend),
    ]:
        if trend and trend != "neutral":
            comm_parts.append(f"{label} {trend}")
    if comm_parts:
        notes.append("Commodity trends: " + ", ".join(comm_parts))

    return notes
