# Architecture

MacroPy is a standalone economic research package.

Configuration and paths underpin data acquisition, transformations and analysis.
Modelling and evaluation build on those contracts. Suggestions and decision tables
compose research outputs. Presentation, plots and notebooks consume those results.
Core computations must not import plots. No sibling application is a dependency.

The stable root API is lazy; specialist modules have explicit imports. The
`indicators.MacroeconomicAnalyzer` operates on supplied indicator values and is
independent of the panel workflow. Its heuristics are exploratory; confidence
scores are not calibrated probabilities. Its migration tests compare two synthetic
scenarios against recorded outputs from before extraction.

`data.readers.EconomicDataReader` preserves the secondary economic-series reader,
including its memory cache, retry defaults and request throttling. Its cache is
separate from panel Parquet persistence, as before. No additional cache is layered
on top. Provider behavior is tested with mocked responses, not live services.

Model dependencies retain Statsmodels 0.14 because the existing Granger-causality
wrapper uses an API removed in 0.15. Updating that boundary is a separate change.
