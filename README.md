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

For supplied indicator values, use `macropy.indicators.MacroeconomicAnalyzer`.
For the secondary economic-series reader, use
`macropy.data.readers.EconomicDataReader("fred")`; this uses its existing memory
cache and reader retry defaults. Provider credentials, data paths and logging
are local to this application. Live provider availability is not checked by the
offline test suite.
