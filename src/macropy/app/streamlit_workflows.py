"""Streamlit renderers for existing notebook-backed MacroPy workflows."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from macropy import build_macro_decision
from macropy.analysis.evaluation import (
    ANNUAL_BASELINE_SPEC,
    QUARTERLY_BASELINE_SPEC,
    compare_annual_quarterly,
    panel_coverage,
    run_backtests,
)
from macropy.analysis.modelling.forecasting import VARForecast
from macropy.analysis.modelling.supervised import PanelReg
from macropy.analysis.suggestion import CycleSuggestionEngine, SyntheticFCI
from macropy.app.area_selectors import (
    country_multiselect,
    country_selectbox,
    group_selectbox,
)
from macropy.config.analysis.config_regions import ETF_REGION_MEMBERS
from macropy.config.data.config_group_helpers import resolve_areas
from macropy.data import (
    DataQualityContract,
    IndicatorQualityRequirement,
    evaluate_data_quality,
)
from macropy.data.core.contracts import AnnualDataRequest, QuarterlyDataRequest
from macropy.data.orchestration.fetcher_annual import AnnualFetcher
from macropy.data.orchestration.fetcher_quarterly import QuarterlyFetcher

__all__ = [
    "render_econometric_research",
    "render_forecast_comparison",
    "render_investment_decision",
    "render_macro_allocation",
]


def _show_figure(figure: Any) -> None:
    """Render and close a Matplotlib figure after its Streamlit display."""
    import matplotlib.pyplot as plt

    st.pyplot(figure, width="stretch")
    plt.close(figure)


def render_forecast_comparison(cache: Any) -> None:
    """Run the notebook's annual versus quarterly baseline experiment."""
    st.subheader("Forecast comparison")
    st.caption(
        "Runs the existing one-year-ahead expanding-window comparison on matched "
        "annual and quarterly targets."
    )
    with st.form("forecast_comparison_request"):
        countries = country_multiselect(
            "Countries", default=("US", "DE", "JP"), key="forecast_countries"
        )
        start_year = st.number_input(
            "Start year", min_value=1950, max_value=2100, value=2000
        )
        use_financial_sources = st.checkbox("Include BIS and OECD data", value=True)
        run = st.form_submit_button("Run forecast comparison")
    if run:
        try:
            if not countries:
                raise ValueError("Select at least one country.")
            annual_request = AnnualDataRequest(
                groups=countries,
                indicators=("NGDP_RPCH", "PCPIPCH", "LUR"),
                start=str(start_year),
                use_source_cache=True,
            )
            quarterly_request = QuarterlyDataRequest(
                groups=countries,
                indicators=("NGDP_R", "PCPI", "LUR"),
                start=f"{start_year}Q1",
                use_source_cache=True,
            )
            with st.spinner(
                "Loading stored provider series and running expanding-window backtests…"
            ):
                annual = AnnualFetcher(
                    annual_request,
                    skip_bis=not use_financial_sources,
                    skip_oecd=not use_financial_sources,
                    cache=cache,
                )
                quarterly = QuarterlyFetcher(
                    quarterly_request,
                    skip_bis=not use_financial_sources,
                    skip_oecd=not use_financial_sources,
                    cache=cache,
                )
                annual_panel = annual.enriched
                quarterly_panel = quarterly.enriched
                annual_model = ANNUAL_BASELINE_SPEC.forecaster(
                    annual_panel, eligibility_policy="skip"
                )
                quarterly_model = QUARTERLY_BASELINE_SPEC.forecaster(
                    quarterly_panel, eligibility_policy="skip"
                )
                backtest = run_backtests(
                    ((annual_model, annual_panel), (quarterly_model, quarterly_panel))
                )
                annual_predictions = backtest.predictions_for(annual_model.dataset)
                quarterly_predictions = backtest.predictions_for(
                    quarterly_model.dataset
                )
                comparison = compare_annual_quarterly(
                    annual_predictions, quarterly_predictions
                )
                latest = pd.concat(
                    [
                        annual_model.latest(annual_panel),
                        quarterly_model.latest(quarterly_panel),
                    ],
                    ignore_index=True,
                )
            st.session_state["annual_fetcher"] = annual
            st.session_state["quarterly_fetcher"] = quarterly
            st.session_state["forecast_comparison"] = {
                "backtest": backtest,
                "comparison": comparison,
                "latest": latest,
            }
        except Exception as error:
            st.error(f"Forecast comparison could not run: {error}")

    result = st.session_state.get("forecast_comparison")
    if result is None:
        return
    comparison = result["comparison"]
    if comparison.aggregate.empty:
        st.warning(
            "The selected data did not produce eligible out-of-sample forecasts."
        )
        st.dataframe(result["backtest"].eligibility, width="stretch", hide_index=True)
        return
    st.markdown("#### Data coverage")
    annual = st.session_state["annual_fetcher"]
    quarterly = st.session_state["quarterly_fetcher"]
    coverage = pd.concat(
        [
            panel_coverage(
                annual.enriched,
                ANNUAL_BASELINE_SPEC.target,
                dataset=ANNUAL_BASELINE_SPEC.dataset,
            ),
            panel_coverage(
                quarterly.enriched,
                QUARTERLY_BASELINE_SPEC.target,
                dataset=QUARTERLY_BASELINE_SPEC.dataset,
            ),
        ],
        ignore_index=True,
    )
    st.dataframe(coverage, width="stretch", hide_index=True)
    st.markdown("#### Matched year-end comparison")
    st.dataframe(comparison.by_country.round(3), width="stretch")
    st.dataframe(comparison.aggregate.round(3), width="stretch")
    if (
        ANNUAL_BASELINE_SPEC.dataset in comparison.aggregate.index
        and len(comparison.aggregate) >= 2
    ):
        st.dataframe(
            comparison.decisions(ANNUAL_BASELINE_SPEC.dataset).round(3),
            width="stretch",
        )
    if not comparison.sample.empty:
        from macropy.plots import plot_forecast_metrics, plot_prediction_accuracy

        _show_figure(
            plot_forecast_metrics(
                comparison.by_country,
                metric="RMSE",
                title="One-year-ahead real GDP growth RMSE",
            )
        )
        _show_figure(plot_prediction_accuracy(comparison.sample))
    st.markdown("#### Latest one-year-ahead predictions")
    st.dataframe(result["latest"].round(2), width="stretch", hide_index=True)
    st.markdown("#### Backtest eligibility")
    st.dataframe(result["backtest"].eligibility, width="stretch", hide_index=True)


def render_econometric_research(cache: Any) -> None:
    """Run the notebook's PCA, fixed-effects, and VAR research sections."""
    st.subheader("Econometric research")
    st.caption(
        "Runs the current notebook's exploratory PCA, fixed-effects associations, "
        "and VAR diagnostics. Advanced PMG, GMM, and VECM sections remain opt-in."
    )
    with st.form("econometric_research_request"):
        group = group_selectbox(
            "Country group", default="G7", key="research_country_group"
        )
        focus_country = country_selectbox(
            "Focus country", group=group, default="US", key="research_focus_country"
        )
        start_year = st.number_input(
            "Start year", min_value=1950, max_value=2100, value=1980
        )
        run = st.form_submit_button("Run econometric research")
    if run:
        try:
            request = AnnualDataRequest(
                groups=group,
                start=str(start_year),
                use_source_cache=True,
            )
            with st.spinner("Loading annual IMF data and fitting research models…"):
                annual = AnnualFetcher(
                    request, skip_bis=True, skip_oecd=True, cache=cache
                )
                panel = annual.store.actuals
                features = [
                    "NGDP_RPCH",
                    "PCPIPCH",
                    "LUR",
                    "GGXWDG_NGDP",
                    "BCA_NGDPD",
                ]
                available = [feature for feature in features if feature in panel]
                pca_panel = panel[available].dropna()
                if len(available) < 2 or pca_panel.empty:
                    raise ValueError("Not enough complete macro indicators for PCA.")
                from sklearn.decomposition import PCA
                from sklearn.preprocessing import StandardScaler

                pca = PCA().fit(StandardScaler().fit_transform(pca_panel))
                loadings = pd.DataFrame(
                    pca.components_.T,
                    index=available,
                    columns=[f"PC{index + 1}" for index in range(len(pca.components_))],
                )
                variance = pd.Series(
                    pca.explained_variance_ratio_,
                    index=loadings.columns,
                    name="explained_variance",
                )
                entity = PanelReg(
                    panel,
                    dependent="NGDP_RPCH",
                    regressors=[
                        name
                        for name in ("PCPIPCH", "GGXWDG_NGDP", "LUR")
                        if name in panel
                    ],
                    effects="entity",
                ).fit()
                twoway = PanelReg(
                    panel,
                    dependent="NGDP_RPCH",
                    regressors=[
                        name for name in ("PCPIPCH", "GGXWDG_NGDP") if name in panel
                    ],
                    effects="twoway",
                ).fit()
                var = VARForecast(
                    panel,
                    indicators=[
                        name
                        for name in ("NGDP_RPCH", "PCPIPCH", "LUR")
                        if name in panel
                    ],
                    horizon=3,
                    maxlags=2,
                    min_obs=20,
                    ic="aic",
                )
                forecasts = var.fit_predict()
                granger_rows = []
                if (
                    focus_country in var.fitted_countries
                    and "NGDP_RPCH" in var.indicators
                ):
                    for causing in ("PCPIPCH", "LUR"):
                        if causing in var.indicators:
                            granger_rows.append(
                                {
                                    "causing": causing,
                                    **var.granger_causality(
                                        country=focus_country,
                                        caused="NGDP_RPCH",
                                        causing=causing,
                                    ),
                                }
                            )
            st.session_state["research_result"] = {
                "annual": annual,
                "variance": variance.to_frame(),
                "loadings": loadings.iloc[:, :3],
                "entity": entity,
                "twoway": twoway,
                "var_summary": var.summary(),
                "forecasts": forecasts,
                "granger": pd.DataFrame(granger_rows),
            }
        except Exception as error:
            st.error(f"Econometric research could not run: {error}")

    result = st.session_state.get("research_result")
    if result is None:
        return
    st.dataframe(result["annual"].result.status_table(), width="stretch")
    pca_tab, fixed_tab, var_tab = st.tabs(["PCA", "Fixed effects", "VAR"])
    with pca_tab:
        st.dataframe(result["variance"].round(3), width="stretch")
        st.dataframe(result["loadings"].round(3), width="stretch")
    with fixed_tab:
        st.markdown(f"**Entity fixed effects · R² {result['entity'].r_squared():.3f}**")
        st.dataframe(result["entity"].coefficients().round(4), width="stretch")
        st.markdown(
            f"**Two-way fixed effects · R² {result['twoway'].r_squared():.3f}**"
        )
        st.dataframe(result["twoway"].coefficients().round(4), width="stretch")
        from macropy.plots import plot_panelreg_coefs

        _show_figure(
            plot_panelreg_coefs(result["entity"], title="Entity fixed effects")
        )
    with var_tab:
        st.dataframe(result["var_summary"].round(3), width="stretch")
        st.dataframe(result["forecasts"].tail(30), width="stretch")
        if not result["granger"].empty:
            st.dataframe(
                result["granger"].set_index("causing").round(4),
                width="stretch",
            )


def render_macro_allocation(cache: Any) -> None:
    """Run the notebook's synthetic-FCI and cycle-suggestion workflow."""
    st.subheader("Macro scenario allocation")
    with st.form("macro_allocation_request"):
        group = group_selectbox(
            "Country group", default="G7", key="allocation_country_group"
        )
        focus_country = country_selectbox(
            "Focus country", group=group, default="US", key="allocation_focus_country"
        )
        start_year = st.number_input(
            "Start year", min_value=1950, max_value=2100, value=1980
        )
        run = st.form_submit_button("Run macro allocation")
    if run:
        try:
            request = AnnualDataRequest(
                groups=group,
                start=str(start_year),
                use_source_cache=True,
            )
            with st.spinner("Loading macro data and building cycle suggestions…"):
                annual = AnnualFetcher(request, cache=cache)
                panel = annual.enriched
                fci_engine = SyntheticFCI(method="equal")
                panel_fci = fci_engine.fit_transform(panel)
                engine = CycleSuggestionEngine(
                    compute_fci=False, areas=resolve_areas(group)
                )
                outputs = engine.run(panel_fci)
                suggestions = engine.to_dataframe(outputs)
                latest_year = int(
                    suggestions.index.get_level_values("TIME_PERIOD").max()
                )
                latest = suggestions.xs(latest_year, level="TIME_PERIOD")
            st.session_state["allocation_result"] = {
                "annual": annual,
                "coverage": pd.Series(
                    fci_engine.component_coverage(panel), name="coverage"
                ),
                "suggestions": suggestions,
                "panel_fci": panel_fci,
                "latest": latest,
                "latest_year": latest_year,
                "focus_country": focus_country,
            }
        except Exception as error:
            st.error(f"Macro allocation could not run: {error}")
    result = st.session_state.get("allocation_result")
    if result is None:
        return
    st.dataframe(result["annual"].result.status_table(), width="stretch")
    st.markdown("#### Financial-conditions component coverage")
    st.dataframe(
        result["coverage"].to_frame().sort_values("coverage", ascending=False),
        width="stretch",
    )
    from macropy.plots import (
        plot_asset_class_tilts,
        plot_fci_heatmap,
        plot_fci_timeseries,
    )

    _show_figure(
        plot_fci_timeseries(
            result["panel_fci"],
            countries=resolve_areas(result["focus_country"]),
        )
    )
    try:
        _show_figure(plot_fci_heatmap(result["panel_fci"]))
    except ValueError as error:
        st.info(f"FCI heatmap is unavailable for this coverage: {error}")
    scenario_columns = [
        name
        for name in (
            "economic_phase",
            "financial_phase",
            "rate_environment",
            "confidence",
        )
        if name in result["latest"]
    ]
    st.markdown(f"#### Latest scenarios · {result['latest_year']}")
    st.dataframe(
        (
            result["latest"][scenario_columns].sort_values(
                "confidence", ascending=False
            )
            if "confidence" in scenario_columns
            else result["latest"][scenario_columns]
        ),
        width="stretch",
    )
    tilt_columns = [
        name for name in result["latest"] if name.startswith(("ac__", "geo__"))
    ]
    asset_columns = [name for name in result["latest"] if name.startswith("ac__")]
    if tilt_columns:
        st.markdown("#### Asset-class and geographic tilts")
        st.dataframe(result["latest"][tilt_columns].round(2), width="stretch")
        if asset_columns:
            _show_figure(plot_asset_class_tilts(result["suggestions"]))
    focus = result["focus_country"]
    if focus in result["latest"].index:
        st.markdown(f"#### {focus} sector and industry tilts")
        st.dataframe(result["latest"].loc[[focus]], width="stretch")
    st.markdown("#### All historical suggestions")
    st.dataframe(result["suggestions"].tail(100), width="stretch")


def render_investment_decision(cache: Any) -> None:
    """Run the notebook's quality-aware traceable investment decision flow."""
    st.subheader("Traceable investment decision")
    region_options = list(ETF_REGION_MEMBERS)
    with st.form("investment_decision_request"):
        group = group_selectbox(
            "Country group", default="G7", key="investment_country_group"
        )
        countries = country_multiselect(
            "Decision countries",
            default=("US", "CA", "DE", "FR", "GB", "JP", "IT"),
            key="investment_countries",
        )
        regions = st.multiselect(
            "Decision regions",
            region_options,
            default=["north_america", "europe_devel", "japan"],
        )
        start_year = st.number_input(
            "Start year", min_value=1950, max_value=2100, value=1980
        )
        horizon = st.number_input("Horizon (years)", min_value=1, max_value=5, value=1)
        run = st.form_submit_button("Build investment decision")
    if run:
        try:
            if not countries:
                raise ValueError("Select at least one country for the decision.")
            request = AnnualDataRequest(
                groups=group,
                start=str(start_year),
                use_source_cache=True,
            )
            with st.spinner(
                "Loading data, checking readiness, and building decisions…"
            ):
                annual = AnnualFetcher(request, cache=cache)
                panel = annual.enriched
                quality_contract = DataQualityContract(
                    name="annual_macro_allocation",
                    frequency="A",
                    indicators=(
                        IndicatorQualityRequirement(
                            "NGDP_RPCH", min_observations=15, min_coverage_ratio=0.6
                        ),
                        IndicatorQualityRequirement(
                            "PCPIPCH", min_observations=15, min_coverage_ratio=0.6
                        ),
                        IndicatorQualityRequirement(
                            "LUR", min_observations=10, min_coverage_ratio=0.4
                        ),
                    ),
                    min_complete_periods=15,
                )
                quality = evaluate_data_quality(panel, quality_contract)
                decision = build_macro_decision(
                    panel,
                    countries=countries,
                    regions=regions,
                    horizon=int(horizon),
                    quality_report=quality,
                )
            st.session_state["decision_result"] = {
                "annual": annual,
                "quality": quality,
                "decision": decision,
            }
        except Exception as error:
            st.error(f"Investment decision could not be built: {error}")
    result = st.session_state.get("decision_result")
    if result is None:
        return
    st.dataframe(result["annual"].result.status_table(), width="stretch")
    quality = result["quality"]
    st.markdown("#### Data quality")
    st.dataframe(quality.countries, width="stretch", hide_index=True)
    failures = quality.failures()
    if not failures.empty:
        with st.expander("Indicator-level quality failures"):
            st.dataframe(failures, width="stretch", hide_index=True)
    decision = result["decision"]
    review_columns = [
        "decision_scope",
        "REF_AREA",
        "region",
        "sector",
        "allocation_instruction",
        "position_strength",
        "suggestion_confidence_pct",
        "data_confidence_pct",
        "historical_confidence_pct",
        "phase_label",
        "upside_phase",
        "downside_phase",
        "invalidation_trigger",
    ]
    available = [
        column for column in review_columns if column in decision.decision_table
    ]
    st.markdown("#### Decision table")
    st.dataframe(decision.decision_table[available], width="stretch", hide_index=True)
    with st.expander("Ranked allocation views"):
        st.markdown("**Country sectors**")
        st.dataframe(decision.report.ranked_country_sectors().head(20), width="stretch")
        st.markdown("**Regions**")
        st.dataframe(decision.report.ranked_regions(), width="stretch")
        st.markdown("**Sectors**")
        st.dataframe(decision.report.ranked_sectors(), width="stretch")
        st.markdown("**Region sectors**")
        st.dataframe(decision.report.ranked_region_sectors().head(20), width="stretch")
    st.markdown("#### Decision readiness")
    st.dataframe(decision.report.readiness, width="stretch")
