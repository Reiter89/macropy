# MacroPy

Private, independent Python toolkit for economic data, cycles, forecasts and research signals.

Use Python 3.12 and a dedicated pip/venv environment:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m ipykernel install --user --name macropy
.venv/Scripts/python -m pytest
```

The package uses `src/macropy/` with `data`, `transformation`, `analysis`,
`modelling`, `evaluation`, `suggestion`, `presentation`, `plots`, and `config`.
`indicators` contains the standalone indicator and business-cycle calculations.
Start with [economic analysis](docs/guides/economic-analysis.md).

Local datasets and caches live under `data/economic/`; set `MACROPY_DATA_DIR`
to use another data root. Data is private and ignored by Git. Library imports do
not configure file logging. Configure Python logging in the caller when needed.
The default test suite is offline and uses synthetic data.

## Local Streamlit app

Install the app extra into the active MacroPy environment and launch it from
the repository root:

```powershell
python -m pip install -e ".[app,notebooks]"
streamlit run app.py
```

The app is local and single-user. Select a MacroPy home in **Settings**, or set
`MACROPY_HOME` before launch. The home contains `user/settings.json`,
`data/databases/`, `data/cache/`, and `logs/`. The highest-level tabs are
**Data**, **Analysis**, and **Settings**, matching FinancePy. Analysis contains
Overview, Economy, Forecasts & Research, and Allocation & Decisions.

Use **Data** to update IMF, BIS, and OECD annual and quarterly series
individually or together. A matching provider response is reused from the
separate persistent cache for up to 12 hours; the force-refresh option requests
new data. Analysis reads normalized indicator-series rows from the provider
databases and does not fetch from providers. No data is fetched on startup.
The response cache is stored under `data/cache/provider_panels/`; provider
databases store indicator series by source, frequency, concept, country, and
period. Provider history companions sit beside their databases, and up to
three app-created database backups are kept under each provider's `backups/`
folder. The app does not read or import old Parquet panels.
Databases created by the first MacroPy app version can be migrated from Data;
the existing database is backed up before conversion. Data also validates and
installs uploaded MacroPy indicator databases, backing up the installed file
and clearing response-cache entries that could otherwise repopulate old values.

Index data and new analysis features are outside this first app milestone.

For supplied indicator values, use `macropy.analysis.indicators.MacroeconomicAnalyzer`.
For the secondary economic-series reader, use
`macropy.data.readers.EconomicDataReader("fred")`; this uses its existing memory
cache and reader retry defaults. Provider credentials, data paths and logging
are local to this application. Live provider availability is not checked by the
offline test suite.

## Source layout

`src/macropy/` separates `app/`, `config/`, `data/`, `analysis/`, and `plots/`.
Provider adapters live under `data/fetchers/{imf,bis,oecd}/` and use names such
as `fetcher_imf_annual.py` and `fetcher_bis.py`. Data definitions are in
`config/data/`. Update orchestration is under `data/orchestration/`, canonical
provider mapping is under `data/mapping/`, and storage adapters are under
`data/storage/`. Economic analysis modules are under
`analysis/economic/`; modelling, evaluation, indicators, suggestions, and
transformations are grouped under `analysis/`. Plot modules are split between
`plots/economic/` and `plots/models/`.
