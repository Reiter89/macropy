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
`data/databases/`, and `logs/`. The highest-level tabs are **Data**,
**Analysis**, and **Settings**, matching FinancePy. Analysis contains Overview,
Economy, Forecasts & Research, and Allocation & Decisions. Each analysis
workflow loads the provider data it needs when you request an update. An
analysis update reuses matching SQLite cache entries for up to 12 hours and
fetches missing or expired entries automatically. Replacing a cached entry
backs up that provider database first. No old Parquet cache is read or imported.
Successful source panels are stored in provider-specific SQLite databases for
IMF, BIS, and OECD.
Each provider's history companion is stored beside its database, and up to
three app-created database backups are kept under that provider's `backups/`
folder. SQL database import can be added later under Data maintenance.

Index data and new analysis features are outside this first app milestone.

For supplied indicator values, use `macropy.indicators.MacroeconomicAnalyzer`.
For the secondary economic-series reader, use
`macropy.data.readers.EconomicDataReader("fred")`; this uses its existing memory
cache and reader retry defaults. Provider credentials, data paths and logging
are local to this application. Live provider availability is not checked by the
offline test suite.
