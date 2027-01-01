# Data pipeline

This document describes the runtime path for provider data and the rules that
keep provider series distinct. The [quarterly data roadmap](quarterly-data-roadmap.md)
is the source of truth for indicator ownership, provider keys, coverage findings,
and milestone status. The [architecture overview](../architecture.md) covers the
whole application.

## Runtime path

The Data tab is the only application workflow that starts provider requests.
The quarterly path is:

```text
Data tab
  -> data/orchestration/provider_updates.py
  -> data/catalog/registry.py + config/data/
  -> data/storage/sqlite_cache.py (exact request cache)
  -> data/fetchers/{imf,oecd}/ (provider response)
  -> data/mapping/{imf,oecd}/ (canonical observation contract)
  -> data/storage/series_store.py (normalized provider database)
```

The catalog and provider configs define what can be requested. Fetchers only
know how to query and parse their provider. Mappers attach canonical concept
metadata and normalize observations. Orchestration owns selection, cache use,
partial-result handling, and persistence. Analysis reads the normalized store;
it does not make network requests.

## Series ownership and frequency

- Each analytical concept has one canonical provider owner. Provider variants
  that differ in price basis, adjustment, units, or method stay separately
  named and do not overwrite the canonical series.
- The IMF quarterly catalog and OECD quarterly catalog are independent. OECD
  GDP is an alternate validation series, not a second value in the canonical
  IMF GDP column.
- BIS quarterly updates remain paused. IMF or OECD series used to fill a
  temporarily unavailable BIS concept retain IMF/OECD names and provenance.
- Quarterly requests preserve native quarterly observations. Monthly source
  series are aggregated only where the catalog specifies it: flow sums, mean
  for rates/indexes/survey balances, and quarter-end for stocks and point-in-
  time indexes. The aggregation rule is stored with series metadata.
- Store provider-published regional aggregates as their own provider areas.
  Country groups are selection conveniences and are not synthesized aggregates.

The catalog records provider, dataset/dataflow, selector, canonical concept,
role, units, price basis, seasonal adjustment, transformation, native frequency,
and aggregation method. See the generated
[quarterly indicator catalog](data/quarterly-indicator-catalog.csv) and the detailed
[ownership map](quarterly-data-roadmap.md#provider-ownership-map-quarterly).
Coverage and structure sweeps are indexed in the
[provider data reports](data/README.md).

## Provider layout convention

IMF and OECD should have the same high-level layout, organized first by
provider and then by frequency:

```text
config/data/fetchers/<provider>/
  config_<provider>_annual.py
  config_<provider>_areas.py
  config_<provider>_quarterly.py

data/fetchers/<provider>/
  fetcher_<provider>_annual.py
  fetcher_<provider>_quarterly.py
```

Keep provider-specific datasets and SDMX details in their provider modules.
Extract dataset-level modules when a frequency module becomes difficult to
navigate, but keep those modules under the same provider/frequency boundary.
Common helpers belong in a provider-local common module only when both
frequencies use the same behavior. Do not merge IMF and OECD settings into one
generic config layer.

IMF already follows this convention. OECD has concrete annual and quarterly
fetcher entry points, matching frequency-scoped source configurations, and
shared provider mechanics in a named base module. Dataset-specific request
implementations and selectors live with their matching frequency fetcher.
OECD area mappings now live in `config_oecd_areas.py`, and the former
`quarterly_series` config has been folded into `config_oecd_quarterly.py`.
`config_oecd_common.py` remains for cross-frequency source metadata and shared
provider settings.

## Requests, retries, and cache

IMF and OECD quarterly fetches use SDMX endpoints. IMF fetchers support the
provider's SDMX 3.0 JSON and SDMX 2.1 XML responses; a small number of legacy
IMF datasets use the SDMX 2.1 flow. OECD uses its SDMX REST API. Annual IMF
DataMapper supplements are outside the quarterly pipeline.

The shared HTTP helper applies provider-level request pacing, bounded retries
for transient failures, and the provider's `Retry-After` cooldown. Provider
fetchers record successful query provenance and per-query errors. A cache entry
is keyed by source, frequency, area set, concept set, and period range; cached
provider panels are separate from normalized indicator databases. Force refresh
is explicit in the Data workflow.

## Development checks

Install the dev extra once, then run focused formatting and lint checks:

```powershell
python -m pip install -e ".[dev]"
python -m ruff check src/macropy/data tests/data
python -m black --check src/macropy/data tests/data
python -m isort --check-only src/macropy/data tests/data
python -m mypy src/macropy/data
python -m pytest tests/data --cov=src/macropy/data --cov=src/macropy/config/data --cov-report=term:skip-covered
```

Pipeline tests under `tests/data` mirror the production package: `core`,
`fetchers` (with provider subpackages), `mapping`, `orchestration`, `readers`,
`storage`, and `integration` for workflows that cross module boundaries.
Coverage sources use filesystem directory paths deliberately: importable module
targets such as `--cov=macropy.data` trigger a NumPy duplicate-load error in this
Windows environment, while directory targets collect coverage successfully.

Ruff checks correctness, import order, common bug patterns, and function
complexity (maximum McCabe complexity 15). Black and isort remain the formatting
authorities. Fix findings in the touched module first; avoid broad formatting
churn in unrelated application and analysis code. Provider behavior should use
mocked responses and temporary stores; live-provider sweeps are explicit
maintenance scripts, not normal validation.

The local pass on 2026-12-30 found Ruff, isort, and Black clean across the data
package, data configuration, scripts, and data tests. `mypy src/macropy/data
src/macropy/config/data` also passes across all 69 source files now that pandas
stubs are installed.

## Current cleanup boundary

The provider interface is consolidated at the catalog, canonical mapping, and
store contracts, while IMF and OECD request/response logic stays provider
specific. The orchestration layer shares one provider-selection path across
annual and quarterly updates. OECD now has frequency-specific entry points,
configs, dataset dispatch, and dataflow helpers. Common rate handling, SDMX
parsing, HTTP, and provenance stay in the provider facade. Provider
implementations should retain their existing public import APIs.

## Market benchmark prices

Daily market prices use a separate Yahoo Finance adapter and SQLite database;
they do not enter the annual or quarterly macro indicator contract. The catalog
contains global and regional equity benchmarks, all eleven US sector ETF
proxies, and global, US, UK, Canadian, Japanese, Chinese, and Australian bond
ETF proxies. It begins with `IWDA.AS`, matching FinancePy's
default benchmark symbol. Catalog entries include area, region, sector or bond
segment, credit quality, maturity, quote currency, hedge status, and underlying
index where applicable. The Data tab lets users update selected catalog
symbols.

The fetcher requests Yahoo's adjusted daily history (`auto_adjust=True`) and
stores the close, provider symbol, date, and volume when available. Equity
index closes are provider index-point levels; ETF closes are adjusted market
prices, so the two instrument types must be identified when comparing series.
ETF prices are useful tradable proxies for broad area, sector, and bond
performance, but are not the same as provider index levels or bond yields.

The live catalog sweep for 2026 is recorded in
`docs/development/data/yahoo-market-coverage.csv`. Three initially proposed
entries were excluded from the active catalog after the sweep: Yahoo returned
no history for `^TOPX` and `IEGA.L`, while `000300.SS` returned only one daily
observation. `^N225` and `000001.SS` provide Japan and China index coverage in
the meantime. The active bond catalog has global aggregate exposure, but no
direct euro sovereign ETF until a Yahoo symbol passes the same coverage check.
The coverage script marks fewer than ten observations as `insufficient_data`
so isolated provider rows do not pass as usable history.

The market response cache follows FinancePy's benchmark settings: exact symbol
and date-range entries have a 12-hour TTL, the fetcher keeps at most 128 recent
requests in memory, and provider calls are separated by five seconds. MacroPy
also persists successful response panels under `data/cache/market/` so the
same range can be reused after an app restart. The database is created only
after a nonempty successful fetch and upserts by `(symbol, date)`. Incremental
updates refresh the last stored week to pick up recent corrections; full
refetches bypass both caches and fetch from the selected start date. Existing
database content is backed up before an upsert.

Daily observations remain the stored source. The Data tab also exposes a
derived quarterly view: last available trading-day close per quarter and simple
quarter-on-quarter percentage returns. A return is blank when the previous
calendar quarter is absent; the derivation never overwrites daily data.
