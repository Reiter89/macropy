# Architecture

MacroPy is a standalone economic research package with a local application.

Configuration and paths underpin data acquisition, transformations and analysis.
Modelling and evaluation build on those contracts. Suggestions and decision tables
compose research outputs. Presentation, plots and notebooks consume those results.
Core computations must not import plots. No sibling application is a dependency.

The source tree separates `app/`, `config/`, `data/`, `analysis/`, and `plots/`.
Data configuration is kept under `config/data/`: canonical series and source
definitions live beside provider-specific request settings in
`config/data/fetchers/{imf,bis,oecd}/`.

An explicit Data-tab update follows this path:

```text
app/streamlit_data.py
  -> data/orchestration/provider_updates.py
  -> data/catalog/registry.py reads config/data/config_*.py
  -> data/storage/sqlite_cache.py checks the persistent response cache
  -> data/fetchers/<provider>/fetcher_<provider>*.py on a cache miss
  -> data/mapping/<provider>/mapper_<provider>*.py
  -> data/storage/series_store.py writes canonical observations
```

Each provider fetcher is independent. `update_all_providers` coordinates
separate provider updates; no provider fetcher calls another. The response
cache stores fetched panels separately from indicator databases. Analysis uses
a read-only `ProviderIndicatorStore` and does not fetch provider data.

The remaining source groups are `analysis/economic/`, `analysis/modelling/`,
`analysis/evaluation/`, `analysis/indicators/`, `analysis/suggestion/`, and
`analysis/transformation/`; plotters are grouped under `plots/economic/` and
`plots/models/`.

The stable root API is lazy; specialist modules have explicit imports. The
`analysis.indicators.MacroeconomicAnalyzer` operates on supplied indicator values and is
independent of the panel workflow. Its heuristics are exploratory; confidence
scores are not calibrated probabilities. Its migration tests compare two synthetic
scenarios against recorded outputs from before extraction.

For the provider pipeline, series ownership, and data workflow checks, see the
[data pipeline guide](development/data-pipeline.md). The detailed quarterly
provider inventory and milestone tracker remain in the
[quarterly data roadmap](development/quarterly-data-roadmap.md).

`data.readers.EconomicDataReader` preserves the secondary economic-series reader,
including its memory cache, retry defaults and request throttling. Its cache is
separate from panel Parquet persistence, as before. App provider response caching
is separate from normalized provider indicator databases. Provider behavior is
tested with mocked responses, not live services.

Model dependencies retain Statsmodels 0.14 because the existing Granger-causality
wrapper uses an API removed in 0.15. Updating that boundary is a separate change.
