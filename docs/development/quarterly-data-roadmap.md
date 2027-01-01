# Quarterly provider data roadmap

## Goal

Build a broad quarterly macroeconomic panel from IMF and OECD data. BIS stays
disabled until it is available again. Store provider observations with their
original dataset, concept, dimensions, units, adjustment, and native frequency.
Use one canonical owner per analytical concept while retaining useful provider
variants as separately named series. Missing country-series combinations are
normal and must not prevent other observations from being stored.

## Decisions

- Use IMF QNEA as the canonical source for GDP and national-accounts components.
- Use IMF topic datasets for labor, prices, industrial production, fiscal,
  balance of payments, trade, exchange rates, monetary statistics, and
  commodities.
- Use OECD CLI/KEI for confidence, leading indicators, and selected short-term
  indicators; OECD FINMARK for rates and equity prices; OECD AHPI for house
  prices and housing valuation ratios; OECD QSA for quarterly sector accounts.
- Do not merge OECD GDP into the canonical IMF GDP columns. Store OECD QNA GDP
  only as a separately named validation/alternate series if enabled.
- Select source dimensions per series. SA and NSA, real/volume and
  nominal/current price, average and end-of-period, and alternative units are
  distinct series variants, not global provider settings.
- Prefer source levels and raw ratios over provider-computed growth rates when
  both exist. Keep additional transformations only when they add source
  information or are needed because no raw level is published.
- For monthly inputs: preserve monthly raw data where practical and store the
  quarterly aggregation method. Use sums for flows, means for rates/indexes/
  survey balances, and quarter-end for stocks or point-in-time indexes.
- Build country groups from ISO area members. Store provider-published regional
  aggregates as separate areas; do not synthesize weighted regions at ingest.

## Roadmap and status

### 1. Inventory provider datasets and dimensions — complete

- [x] Identify current MacroPy IMF and OECD quarterly dataflows.
- [x] Identify candidate IMF replacement dataflows for temporarily unavailable
  BIS concepts.
- [x] Separate current provider ownership from legacy/paused BIS concepts.
- [x] Document configured dataset ownership and keep GDP variants separate.
- [x] Query current IMF and OECD SDMX structures for codes, dimension values,
  units, adjustment options, and frequency. The live inventory covers all 25
  configured dataflows and 143 ordered dimensions. All 119 configured
  non-area selector sets match provider codelist values; the 24 unselected
  country/area dimensions are request placeholders. The inventory records
  complete codelist values, versions, and counts in
  [provider structure inventory](data/provider-structure-inventory.csv).
- [x] Record which datasets have real quarterly observations for target
  countries; distinguish no coverage from request/mapping failures.
  - [x] OECD: checked all 23 configured quarterly concepts against all 62
    configured ISO-2 areas from 2015-Q1 onward. The coverage matrix contains
    757 observed, 519 provider no-data, and 150 `not_in_fetcher_area_set`
    concept/area results; there were no HTTP or transport failures. The 150
    excluded results are concentrated in member-only rates, CLI, and share
    prices. Monthly series are recorded at their source frequency, before
    quarterly aggregation. See
    [OECD coverage matrix](data/quarterly-oecd-coverage-2015q1.csv).
  - [x] IMF: used grouped dimension selectors to check all 252 configured
    concepts across the 56-country focus union of North America, Europe,
    Asia-Pacific, Latin America-major, and G20 groups. The sweep returned
    4,458 observed and 3,714 provider no-data concept/area results, with no
    HTTP or transport failures or unresolved unit-key mappings. Global PCPS
    concepts were checked once at provider area G001. FSIC/FSIBSIS series were
    queried even where unit metadata was not preconfigured because unit is not
    a request-key dimension in those flows. See the
    [IMF coverage matrix](data/quarterly-imf-coverage-2015q1.csv).
- [x] Mark configured series as canonical, alternate/validation, or optional
  in the indicator registry. GDP variants link to their canonical concept, and
  OECD QNA GDP links to IMF `NGDP_R` as its validation alternate. The generated
  [quarterly indicator catalog](data/quarterly-indicator-catalog.csv) lists all 275
  configured quarterly concepts with provider, dataflow, key template,
  transformations, aggregation, role, and canonical concept.

### Catalog findings so far

The IMF's former IFS series are now distributed among topic datasets. The
following dataset families advertise quarterly frequency and are relevant to
the initial panel:

| Provider dataset | Candidate scope | Current MacroPy coverage |
|---|---|---|
| IMF QNEA | GDP and demand-side national accounts | GDP variants and expenditure components, including optional household consumption |
| IMF LS | Employment, unemployment, participation, wage rates | Employment, unemployment, labor-force, and unemployed-person counts; optional raw wage-rate index in 22/52 target areas |
| IMF CPI | Headline and COICOP component indexes | Headline CPI plus 12 raw component indexes |
| IMF PPI | Producer and wholesale prices | Raw PPI/WPI indexes plus optional provider PPI YoY change |
| IMF PI | Industrial production | Aggregate index plus optional manufacturing, construction, electricity, and mining indexes |
| IMF QGFS | Government operations and balance sheet | Aggregate revenue, spending, balance, debt; optional flow components and balance-sheet stocks |
| IMF BOP | Current, capital, and financial account transactions | Current account plus goods/services and primary/secondary income balances; optional capital and financial account balances |
| IMF ITG | Goods trade | Goods imports and exports |
| IMF EER / ER | Effective and bilateral exchange rates | REER and currency/USD rate |
| IMF MFS_IR | Interest rates, including policy-related rates | `CB_POLICY_RATE` added using MFS166; sparse country coverage expected |
| IMF MFS_MA | Monetary aggregates | `BROAD_MONEY` from `BM_MAI`, raw quarterly level; USD for US and XDC for non-US focus areas, observed in 28/56 focus countries since 2015-Q1 |
| IMF MFS_CBS | Central-bank balance sheet | `IMF_CENTRAL_BANK_TOTAL_ASSETS_XDC`, raw domestic-currency stock; observed in 4/8 sampled areas |
| IMF MFS_ODC / MFS_FC | Depository and financial-corporation sector balance sheets and financial linkages | `IMF_ODC_PRIVATE_CLAIMS_XDC` from MFS_ODC claims on private sector, observed in 4/8 sampled areas; the explicit ODC credit series and MFS_FC aggregate credit candidate returned no observations in the 8-area check |
| IMF FSIC / FSIBSIS | Financial soundness indicators and underlying balance-sheet, income-statement, and memorandum series | FSIC has quarterly household-debt stocks (14/52 areas), corporate debt/equity stocks (10/52), and optional ratios (27/52 and 22/52); FSIBSIS adds selected sector asset/liability stocks and financial-asset instruments |
| IMF PCPS | Commodity prices | 79 raw USD price levels plus 29 composite provider indexes; Brent and copper are default |
| OECD KEI | Short-term accounts, output, prices, labor, rates, external indicators, monetary aggregates | Retail volume and passenger-car registration monthly indexes; quarterly dwelling-permit index; optional M1/M3 stock-derived indexes aggregated to quarter-end |
| OECD Productivity / ULC | Quarterly unit labour costs and productivity indicators | Optional employment-based unit labour cost index and GDP per person employed index; each observed in 31/52 target areas in the target-country scan and 33/62 areas in the all-area sweep |
| OECD QNA | Detailed quarterly national accounts | `OECD_QNA_GDP_REAL_SA_XDC` separately named as a non-default validation series |
| OECD QSA | Quarterly sector accounts and financial balance sheets | Household/NPISH disposable income, gross saving, and net lending from T0801; other sector additions remain unconfigured after sparse-coverage checks |
| OECD quarterly financial balance sheets | End-period financial asset/liability stocks by sector and instrument | `DF_T710R_Q` and `DF_T720R_Q` were checked; populated household/corporate series in the sample ended by 2018-Q1, so none is enabled. IMF FSIC/FSIBSIS owns the active stock mappings. |
| OECD AHPI | Real/nominal house prices, rents, valuation ratios | Added to quarterly config/fetcher |
| OECD CLI / FINMARK | Confidence, leading indicators, rates, share prices | Quarterly PA rates; monthly CLI/confidence index means and share-price quarter-end index |

Current OECD dataset identifiers and dimensional breadth have been checked
against the provider's Data Explorer. KEI is
`OECD.SDD.STES,DSD_KEI@DF_KEI,4.0`; it publishes monthly and quarterly
national accounts, industrial production, leading indicators, surveys,
retail, consumer and producer prices, earnings, labor, interest rates, money,
exchange rates, trade, and balance of payments. This makes KEI a useful
candidate for gaps, but its many dimensions and country-specific definitions
mean we should only add measures absent from the designated IMF owner (or
explicitly label a validation series). QSA is
`OECD.SDD.NAD,DSD_NASEC1@DF_QSA,1.1`; its structure includes frequency,
adjustment, reference area, sector/counterparty, accounting entry, transaction,
financial instrument/non-financial asset, unit, price base, and transformation.
QSA should add sector detail, not a second canonical GDP source. Provider
structure pages: [OECD KEI](https://data-explorer.oecd.org/vis?df%5Bag%5D=OECD.SDD.STES&df%5Bds%5D=dsDisseminateFinalDMZ&df%5Bid%5D=DSD_KEI%40DF_KEI&df%5Bvs%5D=4.0),
[OECD QSA](https://data-explorer.oecd.org/vis?df%5Bag%5D=OECD.SDD.NAD&df%5Bds%5D=dsDisseminateFinalDMZ&df%5Bid%5D=DSD_NASEC1%40DF_QSA&df%5Bvs%5D=1.1).
These checks establish dataset scope and structure, not country-level
observations or the validity of every selected key.

Sectoral national-account candidates were also checked before adding more
flows. IMF QNEA `P51G_S11`, `P51G_S13`, and `P51G_S14` returned no observations
for the US, Germany, UK, Japan, or China. OECD QSA requests for S11 and S12
returned `NoRecordsFound` across the same five areas. S13 produced intermittent
observations across a wider nine-area sample, with no consistent country
coverage; it remains unconfigured alongside IMF QGFS's government owner.

This is a candidate inventory, not yet a validated per-country availability
matrix. Dataset-level quarterly frequency does not imply every indicator is
available quarterly for every country.

The KEI availability structure has a measure-specific frequency set; a measure
appearing in the catalogue does not guarantee data in every frequency or area.
The selected additions use `TOCAPA` (passenger-car registrations) at monthly
frequency, `IX` unit, `G45` activity, calendar and seasonally adjusted, with no
provider growth transformation; monthly index levels are averaged into
quarters. `NODW` (dwelling permits) uses the native quarterly `IX` series,
`F41` activity, calendar and seasonally adjusted, and no provider growth
transformation. In the 2015-Q1 onward representative-area check, TOCAPA had
data in 7/8 areas and NODW in 3/8. Both are optional activity indicators; they
do not replace IMF GDP, and dwelling permits remain sparse.

The IMF CPI structure uses `COUNTRY`, `INDEX_TYPE`, `COICOP_1999`,
`TYPE_OF_TRANSFORMATION`, and `FREQUENCY`. Twelve quarterly item indexes
(`CP01`–`CP12`) were added as raw `IX` levels, distinct from headline `PCPI`.
Each has observations in the 2015Q1 onward window for US, Germany, UK, and
India; Switzerland, Japan, China, and Australia returned no observations. The
CPI dataflow does not expose a seasonal-adjustment dimension, so the component
series are not labeled SA or NSA. These are optional components and are not
added to the default selection.

The IMF QGFS structure uses `COUNTRY`, `ACCOUNTS`, `SECTOR`, `INDICATOR`, and
`FREQUENCY`. Fourteen optional general-government statement-of-operations
series were added from accrual-basis transaction indicators: tax and other
revenue categories, expense components, and operating/primary balances. Their
live grouped query returned non-null quarterly observations for US, Germany,
UK, and Australia (3/8 areas for some revenue/expense components); China,
Japan, Switzerland, and India did not return observations. The keys use
`SOO.S13` and XDC; cash-basis `TCB` variants are excluded. Existing `GGX` is
the provider's expenditure indicator (`G2M`), while new `QGFS_EXPENSE_XDC` is
expense (`G2`), so the two remain distinct rather than being treated as
duplicates.

QGFS also provides balance-sheet stock positions through `BS.S13`. Five
optional stocks were added: debt securities liabilities, loan liabilities,
financial assets, total liabilities, and nonfinancial assets. All are in
domestic currency; four have observations for five of eight sampled areas,
and nonfinancial assets for four. They complement the existing gross-debt
total but are not interchangeable with it or each other.

The IMF BOP structure uses `COUNTRY`, `BOP_ACCOUNTING_ENTRY`, `INDICATOR`,
`UNIT`, and `FREQUENCY`. Added optional goods, services, primary-income, and
secondary-income balances use `NETCD_T` (credits less debits), USD, and native
quarterly values. A grouped live query found all four for all eight sampled
areas. These BOP component balances remain separate from customs goods imports
and exports in IMF ITG; they are different accounting measures.

Added optional capital and financial account balances to complete the broad
BOP account view. Capital account balance uses `NETCD_T.KAB` (credits less
debits); financial account balance uses `NNAFANIL_T.FAB` (net acquisition of
financial assets less net incurrence of liabilities). Both are raw quarterly
USD flows with no seasonal-adjustment dimension. Live IMF queries returned
observations for all eight sampled areas (US, DE, GB, CH, JP, CN, AU, CA), with
1,426 capital-account and 1,438 financial-account country-quarter observations
from 2015-Q1 onward. The regular MacroPy IMF fetcher also returned data for all
16 concept/area checks with no errors. These concepts are optional and remain
outside the default set; KAB is distinct from the current-account CAB, and FAB
is a balance measure rather than either gross asset or liability flow.

The IMF EER structure uses `COUNTRY`, `INDICATOR`, and `FREQUENCY`. Added
`NEER_IX` uses the nominal effective index with the same 2010 reference base
and all-country weighting convention as the existing CPI-adjusted `REER_IX`.
It returned observations for seven of the eight sampled areas; India had none.
The nominal and real effective indexes are kept separate and both are raw
provider indexes.

The IMF LS dataflow provides labor-force (`LF`) and unemployed-person (`UP`)
counts in persons. Both new quarterly raw levels have observations for seven
of eight sampled areas. The IMF PI dataflow provides manufacturing (`C`),
construction (`F`), electricity (`D`), mining and quarrying (`B`), and mining
crude oil (`B06`) indexes. These component keys only return the raw `IX`
transformation; the all-industry aggregate separately offers `SA_IX`, so the
component indexes are not labeled seasonally adjusted. Coverage ranges from
one area for crude-oil mining to seven for manufacturing and broad mining.
The IMF PPI dataflow also offers a raw wholesale price index (`WPI`, `IX`),
which was observed for four of the eight areas and remains distinct from the
producer price index (`PPI`).

The IMF PCPS structure uses `COUNTRY`, `INDICATOR`, `DATA_TRANSFORMATION`, and
`FREQUENCY`. The catalog requests `USD` levels for 79 individual commodity
prices and `INDEX` values for 29 composite or basket indexes, including the
low- and middle-income index. It omits `INDEX_PCH` and `INDEX_PCHY` because
growth rates can be derived from stored levels. All 108 series returned
quarterly observations for the global area. Quote quantity varies by the IMF
indicator definition; basket indexes retain their provider base year. Brent
crude and copper remain the two default commodity series.

The current ITG trade mappings use the provider's native quarterly goods
imports (`MG`, CIF, domestic currency) and exports (`XG`, FOB, domestic
currency). The live mapping report found these only for the US in the sampled
eight areas. A follow-up IMF request that wildcarded
`TYPE_OF_TRANSFORMATION` still returned no series for Germany, the UK, Japan,
China, or Australia. The keys are valid; these are currently provider
coverage gaps, not grounds to add a second provider series under the same
canonical names. Revisit only if a distinct OECD trade measure is explicitly
catalogued as a separate validation/alternate series.

### Provider ownership map (quarterly)

This is the ownership rule for the quarterly pipeline. A provider column is
not canonical merely because its name resembles an IMF or BIS concept; the
dataset and source dimensions below define what it contains.

| Analytical concept | Owner and dataset | Configured output(s) | Duplicate/variant rule |
|---|---|---|---|
| GDP level | IMF QNEA | `NGDP`, `NGDP_NSA`, `NGDP_R`, `NGDP_R_NSA` | One IMF dataset owns GDP. Current-price/constant-price and SA/NSA are explicitly different variants. |
| GDP validation | OECD QNA | `OECD_QNA_GDP_REAL_SA_XDC` | Alternate only: chain-linked volume, SA, national currency, non-transformed, T0102. It never writes to IMF `NGDP_R`. |
| National-accounts demand components | IMF QNEA | `QNEA_*_REAL_SA`, `QNEA_*_REAL_NSA`, `QNEA_*_NOMINAL_SA`, `QNEA_*_NOMINAL_NSA`, including household consumption (`P3_S14`) | Keep price basis and seasonal adjustment in the output identity. Total, private, household, and government consumption are distinct source definitions; do not merge them or merge with OECD QNA. |
| CPI | IMF CPI | `PCPI`, `PCPI_CP01`–`PCPI_CP12` | Keep the headline index and each raw COICOP item index distinct. Components use `INDEX_TYPE=CPI`, `TYPE_OF_TRANSFORMATION=IX`, quarterly frequency, and no seasonal-adjustment dimension; the component mappings are optional because coverage is 4/8 sampled areas. |
| PPI and wholesale prices | IMF PPI | `PPI_INDEX`, optional `PPI_YOY`, `WPI_INDEX` | Keep the raw producer and wholesale indexes separate; provider PPI growth remains optional. |
| Government finance | IMF QGFS | `GGR`, `GGX`, `GGXCNL`, `GG_DEBT_GROSS_XDC`, optional `QGFS_*_XDC` flows and stocks | Keep revenue, expenditure, expense, balance, and each balance-sheet stock separate. New flows use `SOO.S13`; new stocks use `BS.S13`; both are XDC, with no cash-basis `TCB` variants. Expense (`G2`) is distinct from expenditure (`G2M`), and the new liability/instrument stocks do not replace gross debt. |
| Industrial production | IMF PI | `PRODUCTION_INDEX`, optional manufacturing/construction/electricity/mining indexes | Aggregate all-industry index uses provider SA `SA_IX`; components use raw `IX` because SA variants are not available for those keys. |
| Labor and productivity | IMF LS / OECD PDB ULC | `LUR`, `LE`, `LABOR_FORCE_PERSONS`, `UNEMPLOYED_PERSONS`, `IMF_WAGE_RATE_INDEX`, `OECD_UNIT_LABOUR_COST_INDEX`, `OECD_GDP_PER_PERSON_EMPLOYED_INDEX` | Keep unemployment rate, employment/labor-force counts, wage indexes, unit labour costs, and output per employed person distinct. OECD ULC complements IMF's wage-rate index and OECD manufacturing hourly earnings; GDP per employed person adds a direct labor-productivity measure. |
| Goods trade | IMF ITG | `MG`, `XG`, `IMPORT_GOODS_VOLUME_INDEX`, `EXPORT_GOODS_VOLUME_INDEX`, `IMPORT_GOODS_PRICE_INDEX`, `EXPORT_GOODS_PRICE_INDEX` | Keep nominal import/export values distinct from quarterly volume and trade-price indexes; CIF imports and FOB exports retain their provider valuation keys. |
| Balance of payments | IMF BOP | `BCA_USD`, capital/financial balances, goods/services/primary/secondary income, `D1` compensation, and `SC`-`SL` service balances | Keep account totals and distinct components separate; values are quarterly net USD flows. No direct-investment/portfolio/reserve component series are exposed in the checked indicator list. |
| Exchange rates | IMF EER / ER | `REER_IX`, `REER_ULC_IX`, `NEER_IX`, `FX_XDC_USD` | Keep CPI- and ULC-adjusted effective-rate indexes distinct; the bilateral period-average rate remains separate. |
| Commodities | IMF PCPS | 79 raw USD price levels and 29 composite provider indexes; Brent and copper default | Global provider series are not country observations. Use USD levels for individual prices and INDEX for baskets; derive growth locally instead of requesting provider percent changes. |
| House prices and housing ratios | OECD DF_HOUSE_PRICES | `OECD_HOUSE_PRICE_NOMINAL`, `OECD_HOUSE_PRICE_REAL`, `OECD_RENT_PRICE_INDEX`, `OECD_HOUSE_PRICE_TO_RENT`, `OECD_HOUSE_PRICE_TO_INCOME` | OECD is current owner while BIS is paused. Price indexes and published ratios stay separate; no local recomputation at ingest. |
| Short-term rates, confidence, CLI, share prices | OECD DF_FINMARK / DF_CLI | `GOV_BOND_YIELD_LT`, `MONEY_MARKET_RATE`, `OECD_CLI`, `BUSINESS_CONFIDENCE`, `CONSUMER_CONFIDENCE`, `SHARE_PRICE_INDEX` | Quarterly native rates where available; monthly CLI/survey/share observations are aggregated using per-series rules and must retain that provenance. |
| Retail volume and hourly earnings | OECD DF_KEI / DF_HOU_EAR | `OECD_RETAIL_TRADE_VOLUME`, `OECD_HOURLY_EARNINGS_MANUFACTURING` | Use KEI monthly raw retail-volume index (TOVM, G47, IX, calendar and seasonally adjusted, no provider transformation) averaged to quarters; use native quarterly hourly-earnings index (EAR, manufacturing, total-economy sector, IX, calendar and seasonally adjusted). |
| Household sector accounts | OECD DF_QSA | `OECD_QSA_HH_NPISH_DISPOSABLE_INCOME_GROSS_XDC`, `OECD_QSA_HH_NPISH_GROSS_SAVING_XDC`, `OECD_QSA_HH_NPISH_NET_LENDING_XDC` | T0801, households plus NPISH (S1M), quarterly, calendar and seasonally adjusted, current-price national-currency values, non-transformed. Gross income/saving use revenue entry C; net lending uses expenditure entry D. Keep these as sector flows; the current quarterly table does not provide household credit/debt stocks. |
| Household debt-service ratio | IMF FSIC | Optional `IMF_HOUSEHOLD_DEBT_SERVICE_TO_INCOME_PCT` | Provider-reported household debt service and principal payments as a share of income; sparse country coverage, distinct from household debt/GDP and raw debt stocks. No usable current broad private-sector credit series was found in IMF FSIC or OECD; IMF MFS ODC claims remain the narrower raw credit measure. |
| Central-bank policy-related rate | IMF MFS_IR | `CB_POLICY_RATE` (`MFS166_RT_PT_A_PT`, quarterly, percent per annum) | IMF owns the canonical quarterly column. OECD market rates remain separately named market rates. BIS stays paused and must not overwrite this owner if re-enabled. |
| Monetary aggregates and financial balance sheets | IMF MFS_MA / MFS_ODC / MFS_CBS / FSIBSIS; OECD KEI | `BROAD_MONEY`, `OECD_MONEY_M1_INDEX`, `OECD_MONEY_M3_INDEX`, `IMF_ODC_PRIVATE_CLAIMS_XDC`, `IMF_CENTRAL_BANK_TOTAL_ASSETS_XDC`, and optional household/NFC liability and asset stocks | IMF broad money and OECD M3 remain separately named provider series. OECD M1 and M3 are 2015-based, seasonally/calendar-adjusted provider indexes from national stock series, not currency amounts; take the last month of each quarter. FSIBSIS debt is not separately mapped because it matches FSIC debt in overlap. Do not relabel ODC claims as total-economy credit or copy paused BIS credit-to-GDP outputs. |

**GDP resolution:** IMF QNEA remains the canonical GDP source. OECD QNA is
available as the non-default `OECD_QNA_GDP_REAL_SA_XDC` validation column; it
cannot write to IMF `NGDP` / `NGDP_R`. Annual IMF WEO GDP is outside this
quarterly path.

**Provider transformation policy:** request published levels/indexes and raw
ratios where available. Retain provider-produced rates only as explicitly
named optional series when they add a useful published measure or no source
level is available. Quarter aggregation of monthly sources is a MacroPy
operation and must be recorded separately from the provider's transformation.

### Downstream quarterly derivations

These are generated by `QuarterlyDerivedIndicators` after source panels are
combined. They must not be requested as if they were provider observations.

| Derived output | Inputs and operation |
|---|---|
| `NGDP_R_QOQ_PCH`, `NGDP_R_YOY_PCH` | IMF QNEA real, SA GDP; percentage changes over 1 and 4 quarters. |
| `NGDP_QOQ_PCH`, `NGDP_YOY_PCH` | IMF QNEA nominal, SA GDP; percentage changes over 1 and 4 quarters when `NGDP` is present. |
| `PCPI_QOQ_PCH`, `PCPI_YOY_PCH` | IMF CPI index; percentage changes over 1 and 4 quarters. |
| `REER_YOY_PCH` | IMF REER index; percentage change over 4 quarters. |
| `BCA_NGDP_PCT` | IMF current account in USD, IMF period-average domestic-currency/USD rate, and nominal GDP NSA. |
| `GG_DEBT_GROSS_NGDP_PCT` | IMF gross debt stock divided by trailing four-quarter nominal GDP NSA. |
| `YIELD_CURVE_SLOPE` | OECD long-term yield minus policy rate when present, otherwise minus money-market rate. |
| `REAL_YIELD_LT`, `REAL_SHORT_RATE`, `REAL_POLICY_RATE` | Nominal OECD/BIS rates minus derived CPI YoY inflation. Availability depends on their inputs; BIS is currently paused. |
| `EQUITY_RETURN_QOQ`, `EQUITY_DRAWDOWN_1Y`, `EQUITY_VOLATILITY_1Y` | OECD share-price index; quarterly return, rolling four-quarter drawdown, and rolling four-quarter return volatility. |

IMF values in domestic currency are not converted to common currency by these
derivations except for the explicit current-account/GDP calculation, which
converts current account USD to domestic currency with `FX_XDC_USD`. Ratios
using different accounting periods or incompatible source definitions should
be treated as unavailable until the source metadata supports the calculation.

### 2. Define explicit quarterly series catalog

- [x] Represent provider, dataset/dataflow, provider concept/selector, canonical
  concept, exact provider key template (selected dimensions), unit, price basis,
  adjustment, native frequency, quarterly aggregation, and canonical/alternate/
  optional role in `INDICATOR_REGISTRY` and the quarterly Data catalog.
- [x] Add variant selection per series so SA/NSA and other dimensions can be
  selected independently.
- [x] Keep IMF WEO annual data out of the quarterly request path.
- [x] Include broad but optional indicators; do not make uneven-coverage series
  mandatory for every country/model. The quarterly registry contains 230
  optional IMF concepts alongside canonical and alternate series; sparse
  provider coverage remains recorded in the per-concept notes below.

### 3. Implement IMF quarterly fetch coverage

- [x] Expand QNEA to GDP expenditure components, real/nominal and SA/NSA
  variants with explicit output names.
  - [x] Add optional household final consumption (`P3_S14`) as four separate
    real/nominal and SA/NSA variants. A live IMF QNEA check at five-second
    pacing found quarterly data for the US, UK, and Japan; Germany and China
    returned no observations. The series stays optional and does not replace
    total (`P3`) or private (`P3_PS`) consumption.
- [x] Screen and validate additional IMF LS, CPI/PPI, PI, BOP, ITG, and
  EER/ER codes. Distinct usable additions are documented below; non-overlapping codes with no focus-area observations, stale history, or only provider growth rates were left unmapped.
  - [x] Add and report 12 IMF CPI component indexes; coverage is 4/8 sampled
    areas, so keep them optional.
  - [x] Add and report 24 QGFS accrual-basis revenue, expense, and balance
    components; coverage is 3-4/8 sampled areas, so keep them optional. The
    ten added after the provider-code screen cover payroll, property and
    international-trade taxes, grants received and paid, consumption of fixed
    capital, subsidies, nonfinancial investment, and financial asset/liability
    transaction aggregates. The standard grouped mapping check returned data
    for 33/80 concept-area pairs in the eight-area sample (1,488 observations)
    and for 298 pairs across the provider's 192 available-area codes. The
    per-area results are in `docs/development/data/qgfs-additional-quarterly-coverage.csv`.
  - [x] Screen remaining LS, CPI, PPI, and PI provider codes. LS has only
    the five configured indicator codes; PPI has only PPI/WPI. CPI codes
    CP13 and CP14 returned no observations for the eight focus areas since
    2015-Q1. PI code G47 is retail trade, already covered by OECD KEI retail
    volume, so it was not added as a second provider for that concept.
  - [x] Add IMF ITG quarterly import/export goods volume and price indexes.
    Raw index levels use `MG_VI.CIF_IX`, `XG_VI.FOB_IX`, `MPI.CIF_IX`, and
    `EPI.FOB_IX`; the flow has no seasonal-adjustment dimension. The grouped
    check from 2015-Q1 found volume indexes in 8/8 focus areas (348 nonmissing
    values each), import prices in 7/8 (272 values), and export prices in 6/8
    (190 values). Latest available focus-area periods were 2026-Q2 for volume,
    2026-Q3 for import prices, and 2026-Q2 for export prices; histories vary.
    The normal IMF fetcher returned 350 panel rows with 32 provenance records
    and zero query errors. See
    `docs/development/data/imf-itg-volume-price-coverage.csv`.
  - [x] Add BOP compensation of employees (`D1`) and ten service-balance
    details (`SC`-`SL`) beneath the existing primary-income and service
    aggregates. These are distinct net USD flows using `NETCD_T`, native
    quarterly values, and no seasonal-adjustment dimension. The grouped
    check found all 11 in 8/8 focus areas (4,059 observations total) and
    142-149/192 provider-area codes per concept. The normal fetcher validated
    D1 with 369 observations, eight provenance records, and no errors. Tested
    D4/D41-D44 and D5-D8 candidates had no focus-area values; D9 capital
    transfers were stale or sparse. See
    `docs/development/data/imf-bop-detailed-coverage.csv`.
    The BOP indicator list exposes no direct-investment, portfolio-investment, or reserve-asset component series; `FAB` remains the financial-account aggregate.
  - [x] Add and report BOP goods, services, primary-income, and
    secondary-income balances; all four have data in the 8-area sample.
  - [x] Add and report five QGFS balance-sheet stocks; coverage is 4â€“5/8
    sampled areas, distinct from gross debt.
  - [x] Review remaining EER/ER codes. The alternate annual-export-weighted
    NEER is a weighting variant of `NEER_IX`; provider YoY codes are growth
    transformations, and ER candidates are reciprocal or alternate-currency
    bilateral rates. Only the ULC-adjusted real index adds a distinct measure.
  - [x] Add optional IMF ULC-adjusted real effective exchange-rate index
    (`REER_IX_RY2010_AEW_RULC`) as `REER_ULC_IX`, separate from the CPI-based
    `REER_IX`. The provider describes it as a 2010-based index adjusted by
    relative unit labor costs and limited to advanced economies. Coverage is
    6/8 focus areas and 24/192 provider-area codes; the normal fetcher returned
    282 nonmissing values through 2026-Q3 with no query errors. AEW-weighted
    nominal exchange-rate code was not added because it duplicates `NEER_IX`.
  - [x] Add and report nominal effective exchange-rate index beside the
    CPI-adjusted real index; coverage is 7/8 sampled areas.
  - [x] Add and report labor-force/unemployed counts, raw production
    subindexes, and wholesale prices with provider-specific adjustment and
    coverage recorded.
  - [x] Add optional IMF LS wage-rate index (`WR.IX.Q`) as a raw quarterly
    index instead of provider growth rates. A batched scan found observations
    in 22/52 target areas. Most histories are older: New Zealand reaches
    2025-Q3, Australia 2022-Q1, Korea and Poland 2022-Q1, and many European
    histories end earlier. The dataflow has no seasonal-adjustment dimension;
    keep this distinct from OECD's manufacturing hourly-earnings index. The
    normal IMF fetcher returned data for AU, JP, and NZ and a no-data result
    for GB, with no request errors.
  - [x] Expand PCPS to all validated raw-price and basket-index series while
    keeping provider growth transformations out of the catalog.
  - [x] Review the 28 remaining PCPS indicator codelist values before adding
    more commodity coverage. The 16 `T*EREP`/`T111ESN` values are exchange-rate
    measures rather than commodity prices; existing IMF ER owns bilateral
    domestic-currency/USD rates. The other 12 values are eight additional raw
    USD prices and four product PPI indexes. The eight raw-price candidates
    returned no records in any of the 56 focus countries or G001 at quarterly
    or monthly frequency since 2015-Q1. The four PPIs also returned no records
    in their provider-country spot checks (FRA/USA) at Q or M. No new PCPS
    series were added from this codelist-only list.
  - [x] Screen additional QGFS accrual indicators from the provider codelist
    using one grouped live quarterly request (2015-Q1 onward) for USA, DEU,
    GBR, CHE, JPN, CHN, AUS, and IND. Distinct candidates with observations
    were G112 (payroll taxes), G113 (property taxes), G115 (international
    trade taxes), G13 (grants received), G23 (consumption of fixed capital),
    G25 (subsidies), G26 (grants payable), G31_A (investment in nonfinancial
    assets), G32 (net acquisition of financial assets), and G33 (net
    incurrence of liabilities). Coverage was 3/8 for most categories and 4/8
    for G23, G25, and G31_A. `GNLB_T_XDC` is already mapped as `GGXCNL` and
    was excluded as a duplicate. All ten are now configured as optional
    quarterly IMF series with exact QGFS keys and catalog metadata. Grouped
    validation found data for 33/80 focus-area pairs; complete provider-area
    results are recorded in `docs/development/data/qgfs-additional-quarterly-coverage.csv`.
- [x] Add quarterly MFS_IR policy rate, MFS_MA broad money, MFS_ODC private
  claims, and MFS_CBS total central-bank assets with exact tested dimensions.
  - [x] Check broader MFS_FC credit (`S12R_A_CT_PS`) and MFS_ODC private
    credit (`ODCORP_A_CT_PS_ODCS`) at quarterly XDC; both returned no
    observations for the eight representative areas, so retain the narrower
    claims measure and label it clearly.
- [x] Preserve source dimensions and metadata in provider panel cache and
  normalized series storage. Cache provenance now includes the full registry
  definition per selected concept alongside the exact provider query key and
  dimensions. Normalized provenance rows retain that query record and store
  the matching concept metadata for each concept-area request.
- [x] Isolate errors per dataflow/concept/area so sparse coverage does not
  discard successful series. IMF quarterly failures are tracked per concept and
  area; OECD failures include flow, concepts, queried areas, exact request key,
  URL, and error. A failed batched OECD request retries each area independently,
  preserving successful country results. Both fetchers continue with other
  series/dataflows. Partial update results show the errors, and error provenance
  is retained in cache and normalized provenance when the update also returns
  observations.

### 4. Implement OECD quarterly additions

- [x] Add KEI retail volume, passenger-car registration, and dwelling-permit
  indexes where they add concepts not owned by IMF. Car registrations use
  monthly SA index levels averaged to quarters; dwelling permits use native
  quarterly SA index levels. Coverage is 7/8 and 3/8 representative areas.
- [x] Add AHPI quarterly nominal/real house prices, rent, price-to-rent, and
  price-to-income measures.
- [x] Add QSA household/NPISH disposable income, gross saving, and net lending
  with explicit sector, accounting-entry, unit, price, and adjustment choices.
- [x] Add optional employment-based unit labour costs from OECD PDB ULC,
  `OECD.SDD.TPS,DSD_PDB@DF_PDB_ULC_Q,1.0`. The selected raw quarterly index
  key uses `MEASURE=ULCE`, total activity (`_T`), `UNIT_MEASURE=IX`,
  current-price base (`V`), transformation not applicable (`_Z`), seasonal
  adjustment without calendar adjustment (`S`), and not converted (`NC`).
  A live check found observations in 31/52 target areas, with 1,422 quarterly
  values from 2015-Q1 through 2026-Q3. The normal fetcher retrieved all 31
  areas in five batches without request errors. Keep it optional and separate
  from the IMF wage-rate and OECD manufacturing hourly-earnings indexes; unit
  labour costs also reflect productivity.
- [x] Add optional OECD GDP per person employed from the same PDB flow. The
  selected quarterly key uses `MEASURE=GDPEMP`, total activity (`_T`), index
  units (`IX`), constant-price base (`Q`), transformation not applicable
  (`_Z`), seasonal adjustment without calendar adjustment (`S`), and not
  converted (`NC`). `BASE_PER=2015`; retain the provider index with native
  quarterly observations. A live 52-area query found 1,424 observations in
  31/52 target areas from 2015-Q1 through 2026-Q3. The completed checker across
  all 62 configured OECD areas found both PDB series in 33/62 areas; its
  representative-area run found both for US, DE, GB, CH, JP, and AU, with no
  data for CN and IN. The normal fetcher returned 279 rows for both concepts
  across those eight areas with zero query errors and two provenance records.
  GDP-per-hour (`GDPHRS`) and GVA-per-person/hour candidates returned no
  quarterly observations in the same 52-area query.
- [x] Add optional OECD KEI M1 and M3 monetary aggregate indexes, separately
  named from each other and from IMF `BROAD_MONEY`. The selected keys use
  `UNIT_MEASURE=IX`, total activity not applicable (`_Z`), calendar and
  seasonal adjustment (`Y`), and no transformation (`_Z`). OECD computes the
  index from national stock series with 2015 as base; no national-currency
  stock variant was available in the checked observations. Aggregate the
  monthly index by taking the last available observation in each quarter.
  The eight-area variant scan returned OECD index and growth-rate variants but
  no national-currency stock values, so the index is the least transformed
  available series there. Both measures have observations in 22/52 target
  areas. Normal fetcher
  validation returned 780 quarterly M1 and 700 quarterly M3 observations;
  histories vary, with some ending in 2018 and many current through 2026-Q3.
  The latest monthly source observations reach October 2026, so 2026-Q4 values
  use a partial quarter until later months are published. Keep both optional;
  M1 is a distinct narrower money aggregate, while M3 is an OECD provider-index
  alternate to IMF broad money.
- [x] Screen the remaining 46 OECD KEI measure codes for quarterly or
  monthly availability in US, DE, GB, CH, JP, CN, AU, and IN. No additional
  distinct raw indicator was promoted: `PRVM` production-volume keys map to
  industry/manufacturing/construction already owned by IMF PI; `H_EARN` is
  manufacturing earnings already represented by OECD DF_HOU_EAR; `IM`/`EX`
  duplicate IMF merchandise trade; and the QNA GDP/expenditure candidates
  expose growth-rate transformations (`G1`/`GY`) without a raw level. `RS`
  is another monthly GDP reference series and `CA_GDP` is a ratio, not a raw
  current-account series. The remaining available measures overlap existing
  CLI, FINMARK, PDB, CPI/PPI, or exchange-rate concepts; remaining survey
  measures had no Q/M availability in the focus-area scan (21/46 codes had
  no available area/frequency pair). The reusable availability matrix is
  `docs/development/data/oecd-kei-measure-availability.csv` (46 measures, 8 areas,
  Q and M).
  (46 measures, 8 areas, Q and M).
  Q and M).
- [x] Identify OECD quarterly financial balance-sheet dataflows outside DF_QSA:
  `OECD.SDD.NAD,DSD_NASEC20@DF_T710R_Q,1.1` (consolidated) and
  `OECD.SDD.NAD,DSD_NASEC20@DF_T720R_Q,1.1` (non-consolidated). The existing
  `DF_QSA` quarterly flow remains limited to non-financial accounts.
- [x] Validate usable coverage for household (S14) and non-financial-corporate
  (S11) stocks across target countries. A focused live check of the
  non-consolidated flow found some household loans in DEU, GBR, and CHE, and
  household/corporate loans or corporate debt securities in several sampled
  areas; USA households and both
  sectors in CHN returned no nonzero loans or debt securities. However, all
  nonzero values in the populated sampled series ended by 2018-Q1, so this
  OECD flow is not suitable as a current default without evidence of a newer
  usable series. The consolidated flow returned no household/corporate loan
  or debt-security series in the same six-area sample. A successful HTTP 200
  can contain no observations, so coverage must be counted from actual values.
  Candidate raw settings: quarterly, end-period stock (`TRANSACTION=LE`),
  unadjusted (`ADJUSTMENT=N`), current-price national currency
  (`PRICE_BASE=V`, `UNIT_MEASURE=XDC`), non-transformed (`TRANSFORMATION=N`),
  with explicit `ACCOUNTING_ENTRY=A` or `L` and `CONSOLIDATION=C` or `N`.
  Prioritize household and non-financial-corporate loans (F4) and debt
  securities (F3); retain government debt under the existing IMF QGFS owner
  unless an OECD series is explicitly designated as validation only. No OECD
  balance-sheet series is enabled because the sampled observations end in
  2018-Q1; the IMF FSIC raw component series are the current addition.
- [x] Inspect and validate quarterly IMF FSIBSIS balance-sheet stocks. Its
  dimensions include country, sector, indicator, and frequency, with `S14`
  households, `S11` non-financial corporations, and quarterly `Q`. A batched
  SDMX 2.1 scan over the 52 target areas found raw total-liability series in
  14 household and 10 corporate areas; a 2015-onward overlap check with FSIC
  found FSIBSIS `DEBT_L_XDC` exactly matched FSIC debt at every common quarter
  in the observed post-2015 overlap. Korea's corporate series is older
  (2008-Q4 through 2013-Q4), and its FSIBSIS total-liability and debt values
  are also identical throughout. `TL_L_XDC` differs from the FSIC debt
  component in at least one common period for household areas AUS, CAN, KOR,
  LTU, POL, ROU, SWE and corporate areas AUS, IDN, LTU, NOR, ROU, SWE.
  Norway's corporate history has only two observations since 2015, so map
  total liabilities for seven household areas and five corporate areas. Keep
  the raw provider `OBS_VALUE` and `SCALE` (observed scale is 6 in every
  populated series in the 52-area scan); do not map the duplicate FSIBSIS debt
  series.
- [x] Add non-financial-corporate loan and debt-security liability components
  from FSIBSIS (`F4_L_XDC` and `F3_L_XDC`) for areas with sustained quarterly
  data. They are distinct from the existing total-debt stock in all checked
  common periods; the two components do not consistently sum to reported debt,
  so keep them as separate instrument-level stocks rather than replacements
  for total debt. Household `F4_L_XDC` exactly duplicates household debt in
  every observed quarter for KOR, POL, ROU, and THA, and in 42 of 44 quarters
  for LTU; those mappings are excluded. It differs from household debt for
  AUS, CAN, GBR, NOR, and SWE, so map those five as optional loan-liability
  stocks. Household `F3_L_XDC` had no observations and is not mapped.
  The normal IMF fetcher returned data for all 11 configured corporate
  instrument mappings and all five household-loan mappings with
  `startPeriod=2020-Q1`; some series begin later. The latest checked values
  extend through 2026-Q2.
- [x] Add the distinct FSIBSIS total-liability stocks as optional IMF concepts
  using dataflow version `18.0.0` and the SDMX 2.1 XML endpoint. The normal
  `ImfQuarterlyFetcher` returned data for all 12 configured area/concept
  mappings from 2020-Q1 onward, with latest observations between 2025-Q4 and
  2026-Q3. The series remain outside the default fetch list.
- [x] Add optional FSIBSIS asset-side stocks: total, financial, and
  nonfinancial assets for S14 households and S11 non-financial corporations.
  A 52-area live scan found household coverage in 10/9/6 areas for
  total/financial/nonfinancial assets and corporate coverage in 8/8/7 areas.
  Exclude Thailand's single household-assets observation and Norway's two
  corporate-assets observations from configured mappings. Total assets equal
  financial plus nonfinancial assets in most common quarters, so retain the
  provider levels as separate selectable concepts and avoid adding a duplicate
  net-worth concept: IMF `NW_XDC` matched total assets minus total liabilities
  in nearly every checked S14 observation. All populated asset series reported
  `SCALE=6`; values remain unchanged and the scale metadata is retained. The
  regular IMF fetcher returned all six configured asset concepts for Australia
  without errors through 2026-Q1.
- [x] Add optional FSIBSIS financial-asset components by instrument. For S14,
  household currency/deposits, debt securities, equity/fund shares, and other
  financial assets are available in nine areas each; loans receivable are
  available in five. For S11, currency/deposits are available in six areas,
  debt-security assets in four, equity/fund shares in five, and other
  financial assets in five; no corporate loan-asset series was returned.
  Exclude Norway's two corporate quarters and Romania's one corporate
  debt-security quarter. Provider `SCALE=6` throughout. These are separate
  instrument stocks under the aggregate financial-assets total, not duplicate
  measures of total debt. The normal IMF fetcher returned all 13 configured
  instrument mappings for Australia and Korea with `startPeriod=2020-Q1` and no
  errors; latest observations extend through 2026-Q2.
- [x] Add verified quarterly IMF FSIC aggregate components through the SDMX
  2.1 endpoint: `IMF_HOUSEHOLD_DEBT_STOCK_XDC` from
  `FSI179_S14DEBT_XDC` (S14); `IMF_NFC_DEBT_STOCK_XDC` from
  `FSI637_TDEBT_XDC` (S11); and `IMF_NFC_EQUITY_STOCK_XDC` from
  `FSI637_F51_XDC` (S11). Use raw XDC levels and native quarterly observations;
  store the API `OBS_VALUE` unchanged and retain provider `SCALE` and observation
  derivation metadata. A batched scan of the current 52-country union of the
  EUROPE, ASIA_PACIFIC, NORTH_AMERICA, and LATAM_MAJOR groups found household
  debt in 14 areas: AUS, BRA, CAN, DNK, GBR, IDN, KOR, LTU, MEX, NOR, POL, ROU,
  SWE, and THA. Non-financial-corporate debt and equity were both available in
  10: AUS, CAN, GBR, IDN, KOR, LTU, NOR, POL, ROU, and SWE. Some histories are
  short or stale: Mexico household debt ends 2021-Q1, Brazil 2021-Q3, Denmark
  2022-Q2, and Korea corporate debt/equity 2013-Q4; most other populated series
  extend into 2025 or 2026.
- [x] Add optional quarterly IMF FSIC ratio series: household debt/GDP
  (`FSI179_AFSI_PT`, observed in 27 of the 52 checked areas) and
  non-financial-corporate debt/equity (`FSI637_AFSI_PT`, observed in 22). Keep
  these provider ratios distinct from raw amounts and do not treat them as
  stock units. The ratio series extend coverage in countries where raw
  components are missing, although some histories are incomplete.
- [x] Add optional IMF FSIC household debt-service and principal payments to
  income (`FSI85_AFSI_PT`) as a provider-reported percentage ratio. A 52-area
  batch found quarterly data in 10 areas: AUS, BRA, DEU, FRA, ITA, NOR, PRT,
  ROU, SWE, and USA. Most histories extend to 2025-Q4 or 2026-Q1/Q2; Brazil
  ends 2021-Q2, while Romania begins 2023-Q2. The series uses S14, unit PT,
  frequency Q, and the raw provider observation values. It is a household
  debt-service measure and does not fill the broader private-sector
  credit-to-GDP gap.
- [x] Inventory IMF FSIC private-credit candidates and test their coverage.
  The dataflow-specific `CL_FSIC_INDICATOR` codelist contains
  `FSI709_AFSI` and `FSI709_CTPS` credit-growth indicators, but no raw CTPS
  credit-level code. A 52-area scan of the private-sector (`PS`) key found no
  observations from 2015-Q1 for `FSI709_CTPS`, `FSI709_CTPS_FSIN`, or
  `FSI709_AFSI_PT`. Candidate `CTPS` and `CTPS_XDC` keys were also empty in
  all 52 areas. Earlier probes of alternate US sectors were empty; monthly
  private-sector keys were empty in the eight-area sample. This resolves the
  current FSIC mapping check, but the broad credit-to-GDP concept remains an
  explicit data gap. Existing MFS ODC private claims are the narrower raw
  credit measure available in the configured panel.
- [x] Check OECD for a distinct quarterly private-sector credit measure.
  OECD KEI's current scope lists monetary aggregates but no broad private
  credit indicator; OECD QSA covers non-financial account flows, not financial
  credit stocks. The separate OECD T710R/T720R financial-account check found
  sampled household/corporate loan and debt-security series only through
  2018-Q1. No current OECD series is mapped as a substitute.
- [x] Reconcile provider ratios with locally derived ratios before using both
  as interchangeable features. The earlier 67.6% value was the US 2026-Q2 FSI
  ratio (confirmed at 67.566%), accidentally labeled as GBR. For GBR 2026-Q2,
  the provider household debt/GDP FSI is 74.706%. The raw household-debt stock
  divided by four times MacroPy's seasonally adjusted IMF QNEA quarterly GDP is
  75.026%, a close comparison. The IMF FSI guide specifies annualized GDP, so
  this check uses latest-quarter GDP multiplied by four; the remaining 0.32
  percentage-point gap may reflect source or vintage differences. Keep provider
  ratios optional and use raw stocks when deriving ratios locally. See the
  [2019 IMF FSI Compilation Guide](https://www.imf.org/en/-/media/files/data/2019/2019-fsi-guide.pdf).
- [x] Check possible duplicate household-debt inputs: `FSI179_S14DEBT_XDC` and
  `FSI157_S14DEBT_XDC` were identical in overlapping GBR observations, so only
  `FSI179_S14DEBT_XDC` is mapped. Government remains owned by IMF QGFS.
- [x] Audit earlier IMF no-data checks after correcting the exploratory IMF
  response header. Repository IMF 3.0 calls use `application/json` or the
  default response format; none used the malformed explicit
  `application/vnd.sdmx.data+json;version=2.0` header. The existing mapping
  report has successful IMF 200 responses, and spot checks with the normal
  header still find the configured MFS claims series while the two tested
  private-credit candidates remain empty. Older IMF no-data findings therefore
  do not need a full rerun. OECD checks did not use this IMF header.
- [x] Expand IMF FSIC coverage checks to the current target-group union and
  add all observed country mappings. The IMF dataset pages document quarterly
  availability for
  [FSIC](https://data.imf.org/Datasets/FSIC) and
  [FSIBSIS](https://data.imf.org/en/datasets/IMF.STA%3AFSIBSIS).
- [ ] Monitor sparse FSIC histories and recheck if target groups or provider
  data change. The four sparse areas were refreshed again on 2026-12-30 with
  five-second shared IMF pacing. Household debt and its provider ratio still
  end at 2021-Q1 for Mexico, 2021-Q3 for Brazil, and 2022-Q2 for Denmark;
  Korea household debt extends through 2026-Q2. Korean corporate debt, equity,
  and debt/equity returned no post-2015 values (the known series histories end
  in 2013-Q4). The 20 checks returned eight observations, three HTTP-200
  no-data results for Korea corporate series, and nine expected `no_unit_mapping`
  cases. Full results are in `docs/development/data/fsic-sparse-refresh-2026-12-30.csv`.
- [x] Keep QNA GDP as a separately named, non-default validation/alternate
  source, not a duplicate canonical GDP column.
- [x] Retain current CLI/FINMARK series with explicit unit, adjustment,
  transformation, methodology, and quarterly aggregation metadata.

### 5. Define regions and country coverage

- [x] Set initial target areas for US/Canada/Mexico; EU-27, UK, Switzerland,
  Norway, and Iceland; Euro area aggregate; Japan, China, Korea, Australia,
  New Zealand, India, Indonesia, Malaysia, Philippines, Singapore, Thailand,
  Vietnam, and Hong Kong.
- [x] Keep country and provider aggregate areas distinct. Country groups and
  `COUNTRY_NAMES` remain ISO-country-only; `area_catalog()` lists both
  countries and provider aggregates with an explicit `area_type` and provider.
  Pass a literal list such as `resolve_areas(["EU"])` to select an OECD area
  code, since plain `"EU"` remains MacroPy's configured EU country group.
  Quarterly IMF global observations now remain under provider area `G001`
  instead of being copied onto each requested country. The observation store
  already keys records by their original `REF_AREA`, so country and aggregate
  observations remain separate.
- [x] Record per-series coverage; do not fail a country update when one concept
  is absent. Stored observations are catalogued by concept and `REF_AREA` with
  first/last period and observation count. Provider updates now preserve
  available series when another selected concept is omitted, and report
  `partial` with the missing concept codes; requests with no observations show
  `no_data` rather than failing the provider update.
- [x] Allow user-defined regional groups without requiring uniform series
  coverage. Data accepts configured group names or custom comma-separated
  area lists (for example, `DE,FR,JP`); reusable named groups can be added to
  `COUNTRY_GROUPS`. Provider observations and coverage remain keyed by each
  concept and area, so a missing series for one member does not block the
  other area-series pairs.

### 6. Integrate and document the Data workflow

- [x] Update quarterly Data controls to select IMF and OECD datasets/concepts
  and clearly show provider, variant, unit, adjustment, frequency, and
  country-period coverage.
  - [x] Add independent IMF/OECD default, all, and custom concept selection;
    show dataset and methodology fields in the quarterly indicator catalog.
  - [x] Show stored country-period coverage for each provider and concept.
- [x] Keep BIS skipped in the quarterly fetch and update workflows while its provider is unavailable.
- [x] Store selected IMF/OECD series in provider databases with per-concept,
  per-area request keys, URLs, and source metadata; response cache entries keep
  the same provenance for cache-hit rebuilds.
- [x] Add the initial data dictionary and ownership/duplicate policy above.
- [x] Extend the quarterly Data catalog with full provider flow IDs, source key
  templates, canonical concepts, ownership roles, and quarterly aggregation.

Successful fetch provenance is stored in the provider database's
`provider_provenance` table and alongside the provider response cache entry.
Each row links a concept and provider area to its exact SDMX request key and
URL, request parameters, frequency, aggregation, and response/retrieval time.
Existing databases acquire this additive table when the next provider update
is saved; older cache entries without provenance remain readable.

### 7. Verify implementation

- [x] Add mocked IMF/OECD SDMX structure/data tests for quarterly mappings and
  selected provider variants.
- [x] Verify monthly-to-quarterly aggregation with synthetic observations,
  covering monthly means and quarter-end values.
- [x] Verify overlapping IMF/OECD concepts remain separate and canonical
  ownership is unambiguous.
- [x] Verify sparse country coverage is retained without cross-country or
  cross-series filling.
- [x] Run focused offline tests: 98 passed across the quarterly provider,
  registry, catalog, and public API checks. A prior non-temporary full-suite
  run passed (838 passed, 1 skipped) after updating stale test expectations for
  current dataset IDs and paused BIS quarterly ownership; later changes were
  rerun in the focused suites.
- [x] Run the full offline suite including filesystem/cache tests. On
  2026-12-29, pytest's standard basetemp handling failed because the Windows
  sandbox denied directory scans with `WinError 5`. Reran the full suite with
  pytest's `tmp_path` fixture supplied by a temporary external runner plugin;
  it created fresh per-test directories directly under the OS temp directory,
  avoiding basetemp scans. Result: 869 passed, 1 skipped. No product or test
  source files were changed for this runner workaround.
- [x] Keep live provider checks opt-in and report actual availability separately
  from parser correctness.

### 8. Consolidate and maintain the pipeline — in progress

- [x] Remove duplicated annual/quarterly provider selection branches from
  `provider_updates.py` while preserving IMF-specific and OECD custom-selection
  behavior.
- [x] Consolidate the runtime architecture and ownership explanation into
  [data-pipeline.md](data-pipeline.md), keeping this roadmap as the detailed
  provider inventory and milestone tracker.
- [x] Add Ruff rules for correctness, import order, common bug patterns, and
  McCabe complexity (maximum 15), alongside the existing Black/isort policy.
- [x] Run Ruff, isort, and Black checks across the data package, data
  configuration, scripts, and data tests; all pass.
- [x] Resolve the data-scope Ruff findings, including a reference to an
  undefined OECD request client in the hourly-earnings error path.
- [x] Finish package-wide mypy cleanup. After adding pandas stubs, the full
  `mypy src/macropy/data src/macropy/config/data` run passes across all 69
  source files.
- [x] Add OECD annual and quarterly fetcher entry points and frequency-scoped
  source configs; route annual and quarterly workflows through their matching
  entry points under the same frequency-first organization as IMF.
- [x] Move annual and quarterly dataset dispatch into their matching fetcher
  modules and make each frequency fetcher a concrete class over the shared
  provider base.
- [x] Move quarterly dataflow request and parse helpers plus selector metadata
  into OECD quarterly modules; move the annual DataMapper supplement into the
  annual module. Keep common rate handling, SDMX parsing, HTTP, and provenance
  shared in the provider base.
- [x] Align OECD config layout with IMF: add `config_oecd_areas.py`, fold
  `config_oecd_quarterly_series.py` into `config_oecd_quarterly.py`, and keep
  only cross-frequency metadata and settings in `config_oecd_common.py`.
- [x] Add public-fetch-path mocked tests for OECD QNA GDP, native quarterly
  KEI, QSA household saving, PDB unit labour costs, AHPI house prices, and
  quarterly hourly earnings. Also cover CLI monthly-to-quarterly aggregation,
  KEI HTTP errors, QSA batched-request fallback and SDMX 3 structures, PDB
  area chunking, QNA and QSA request failures, and CLI HTTP errors. OECD
  quarterly fetcher coverage is 84% across 62 provider and integration tests;
  the focused pipeline suite passes 354 tests. Coverage is collected with
  source-directory paths to avoid the local Windows/NumPy module-target
  collision documented in [data-pipeline.md](data-pipeline.md).
- [ ] Continue provider-fetcher coverage by targeting the remaining quarterly
  dataflow dispatchers and failure branches; keep live provider calls outside
  the normal test suite.

### 9. Make app area selection easier — in progress

- [x] Replace typed country-group and code fields with configured group
  dropdowns. Show readable group names and member counts while preserving the
  configured country expansion used by provider requests.
- [x] Use country-name selectors for focus countries and workflows that need a
  custom country set; keep ISO codes as internal request values.
- [x] Show one combined provider/frequency update-results table, with request
  errors and missing concepts in expandable diagnostics.
- [x] Label concept availability counts as panel-wide and list concepts with no
  observations anywhere, so `partial` is distinguishable from country-level
  coverage gaps.
- [x] Summarize stored coverage by concept and frequency. Keep raw response-cache
  details in an expandable diagnostic section.
- [x] Show one fixed indicator glossary with IMF/OECD/BIS frequencies,
  datasets, provider mappings, units, adjustments, transformations, and defaults.
- [x] Group Data-tab settings, provider update/recheck actions, results,
  glossary, and provider database contents into clear sections.
- [x] Hide previous update results behind an earlier-selection note when the
  current area, date, indicator, or cache settings differ from the request that
  produced them.
- [x] Show a live single-line update item with provider, frequency, current IMF
  annual batch or quarterly concept / OECD dataflow, period range, and area
  count. Report cache loading, response-cache saving, and indicator-database
  writing as distinct steps.
- [x] Explain in the Data tab that provider response cache entries are raw
  responses; normalized observations are written to the provider database after
  mapping each completed range.
- [x] Batch IMF quarterly area selectors in groups of up to 50, splitting
  different provider units and parsing each returned area dimension back to its
  ISO-2 area. Keep global aggregates on their separate provider-area key.
- [x] Version quarterly coverage records and require explicit concept and area
  lists in provenance, so legacy per-area provenance cannot mark unrelated
  concept-area combinations as checked after an interrupted run.
- [ ] Visually review the Data tab in a running browser session.

### 10. Expand history and minimize repeat provider requests — implemented

- [x] Set the Data tab's default area to configured world coverage, annual
  history start to 1900, quarterly history start to 1900-Q1, and both provider
  indicator sets to all configured indicators.
- [x] Keep the selected start and optional end in provider request/cache
  identities. The UI defaults to 1900 or 1900-Q1, and later starts remain
  selectable.
- [x] Persist successful coverage checks by provider, frequency, concept, area,
  and checked interval. Provider no-data results count as checked; failures do
  not, so failed ranges remain eligible for retry.
- [x] On first load, plan the selected history window through the current
  period. Later updates subtract stored observations and successful checks,
  then coalesce remaining gaps into compatible provider requests. Planned
  requests use explicit period ends, including the current period, so their
  response-cache identities remain stable and bounded.
- [x] Reuse fresh exact-range response-cache entries. Refresh the most recent
  four annual or quarterly periods on every update to capture provider
  revisions and newly published values without a full-history request.
- [x] Recheck recent no-data windows after 30 days so sparse/newly published
  series can become available without querying known-empty history every run.
- [x] Refine update status and stored-coverage presentation; see roadmap item 9.
- [x] Record IMF WEO annual batch outcomes, including valid empty responses,
  and surface HTTP or parse failures separately. Empty batches now feed the
  coverage ledger rather than being retried as unknown gaps on every update.
- [x] Coalesce a provider/frequency's first update without a trustworthy
  coverage ledger into one selected-window plan. Existing stored observations
  remain intact while the update establishes checked and no-data ranges.
- [x] Add per-provider Update/Recheck controls plus global Update all/Recheck
  all controls. Recheck covers selected annual and quarterly history, clears
  only matching coverage markers, bypasses matching response-cache entries,
  and upserts into existing databases.
- [x] Show a consolidated indicator/frequency glossary before provider database
  details, independent of current request selections and including paused-provider
  status.
- [x] Replace stored request-layer table with compact metrics for request layers,
  indicator layers, areas, and stored rows.
- [x] Version provider coverage checks and automatically refetch selected
  annual and quarterly history when an older request version is detected. The
  update action bypasses matching response-cache entries for that one-time
  recheck, then resumes gap and recent-revision updates.
- [ ] Visually review the Data tab in a running browser session.

## Initial target coverage

Target country/area codes are a starting request set, not required coverage:

- North America: US, CA, MX.
- Europe: EU member countries plus GB, CH, NO, IS; preserve EA as a distinct
  provider-published aggregate where available.
- Asia Pacific: JP, CN, KR, AU, NZ, IN, ID, MY, PH, SG, TH, VN, HK.
- Add other countries returned by configured datasets when coverage is useful.

## Current implementation notes

- `scripts/check_quarterly_mappings.py` is the explicit live-provider checker
  for configured IMF and OECD quarterly keys. It makes one mapping attempt per
  configured concept/area, records successful observations separately from
  empty results and request failures, and writes provider metadata plus the
  exact request key to CSV. By default it checks all configured concepts in a
  representative US/Europe/Asia-Pacific set; `--all-areas` expands to every
  area code in each provider's current ISO mapping. Run it explicitly, for
  example: `python scripts/check_quarterly_mappings.py --no-proxy --areas US,DE,GB,CH,JP,CN,AU,IN`.
- `scripts/check_imf_quarterly_coverage.py` is the grouped IMF coverage sweep.
  It unions configured values within each SDMX key dimension, sends one
  rate-limited request per IMF dataflow, and matches returned series back to
  exact configured concept/area keys. It parses both IMF SDMX 3.0 JSON and
  SDMX 2.1 XML; unmatched Cartesian combinations do not count as coverage.
- `scripts/inventory_quarterly_structures.py` reads current IMF/OECD dataflow
  structures and descendant codelists, then checks configured selectors against
  provider values. IMF DSDs omit some dimension-to-codelist references, so the
  report labels those checks as value-membership matches; OECD references are
  direct. Run the inventory with `python scripts/inventory_quarterly_structures.py --no-proxy`.
- This workspace sets proxy variables to `127.0.0.1:9`; direct IMF and OECD
  HTTPS requests succeed when the script is run with `--no-proxy`. The latest
  full OECD sweep is retained as
  `docs/development/data/quarterly-oecd-coverage-2015q1.csv`.
  `ImfQuarterlyFetcher` also uses a direct session for both IMF SDMX endpoints
  because the inherited proxy is unavailable in this workspace.
- An earlier representative sweep recorded 1,148 checks: 996 IMF rows (695
  with observations and 301 without) and 152 OECD rows (105 with observations,
  35 without, and 12 outside configured area coverage). Its CSV is not present
  in the current workspace; the new full OECD sweep is retained separately.
  A no-data result is not proof that a key is invalid.
- IMF and OECD data fetches and `scripts/check_quarterly_mappings.py` now share
  a process-wide, per-provider request gate modeled on FinancePy's five-second
  inter-request pacing. Transient 429/5xx responses and request exceptions use
  bounded exponential retries; 429 `Retry-After` values pause all callers for
  that provider. The checker defaults to five seconds and supports an explicit
  `--delay` override. Full sweeps therefore take longer, but no longer issue
  bursts of requests through multiple fetcher instances.
- KEI structure dimensions are
  `REF_AREA.FREQ.MEASURE.UNIT_MEASURE.ACTIVITY.ADJUSTMENT.TRANSFORMATION`.
  The verified retail key is TOVM / IX / G47 / Y / `_Z`: index level, retail
  trade except motor vehicles, calendar and seasonally adjusted, monthly, then
  averaged to quarters. It returned observations for US, DE, GB, CH, and JP
  from 2015-Q1 onward; CN, AU, and IN had no observations. KEI hourly earnings
  was less consistent, so the canonical manufacturing earnings index uses
  OECD `DF_HOU_EAR` instead: EAR / IX / Y / C / S1 / Q, with native quarterly
  observations for US, DE, GB, JP, and AU. CH, CN, and IN had no observations.
- OECD QNA dataflow `OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA,1.1` uses quarterly GDP
  transaction `B1GQ`, total-economy sector/counterparty `S1`, `XDC` national
  currency, chain-linked volume (`L`), calendar and seasonally adjusted (`Y`),
  non-transformed (`N`), table `T0102`. The separate output
  `OECD_QNA_GDP_REAL_SA_XDC` returned observations for US, DE, GB, CH, JP, and
  AU (6/8); CN and IN had no observations from 2015-Q1 onward. It is alternate
  validation data and is not part of the default OECD quarterly selection.
- OECD DF_FINMARK (`OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0`) publishes quarterly
  rates in `PA` (percent per annum), with activity, adjustment, transformation,
  horizon, and methodology selected as `_Z,_Z,_Z,_Z,N`; the rate level is not
  provider-transformed and quarterly values are native. Monthly share prices
  use `IX,_Z,_Z,_Z,_Z,N` and the quarter-end monthly observation. OECD DF_CLI
  (`OECD.SDD.STES,DSD_STES@DF_CLI,4.1`) publishes `LI`, `BCICP`, and `CCICP`
  as monthly `IX` indexes with activity `_Z`, amplitude adjustment `AA`, index
  transformation `IX`, not-applicable time horizon, and OECD-harmonised
  methodology `H`; MacroPy averages monthly index levels into quarters.
- QSA dataflow `OECD.SDD.NAD,DSD_NASEC1@DF_QSA,1.1` uses the 14 dimensions
  `FREQ, ADJUSTMENT, REF_AREA, SECTOR, COUNTERPART_SECTOR, ACCOUNTING_ENTRY,
  TRANSACTION, INSTR_ASSET, EXPENDITURE, UNIT_MEASURE, VALUATION, PRICE_BASE,
  TRANSFORMATION, TABLE_IDENTIFIER`. For T0801 the verified key uses Q/Y,
  S1M (households and NPISH), S1 counterpart, XDC, standard SNA/ESA valuation,
  current prices (V), and non-transformed data (N). Gross disposable income
  and gross saving have observations from 2015-Q1 onward for US, DE, GB, and
  AU; household/NPISH net lending is available for GB and AU. The quarterly
  availability constraint exposes T0801, not a financial balance-sheet table,
  so no credit/debt stock is claimed from these mappings.
- Default GDP selection uses `NGDP_R` (real, SA) for cycle analysis and
  `NGDP_NSA` (nominal, NSA) for current-account and debt ratios. `NGDP` (nominal,
  SA) remains selectable as an alternative; only one nominal GDP variant is
  requested by default.
- IMF MFS_MA structure is `COUNTRY.INDICATOR.UNIT.FREQUENCY`; `BM_MAI`
  (Broad Money) was verified at quarterly frequency. A live scan of the
  provider UNIT dimension with focus-country currency candidates returned only
  `USD` and `XDC`: US uses USD and non-US areas use XDC. The mapping now covers
  all 56 focus countries so the fetcher can distinguish provider no-data from
  missing key units. Since 2015-Q1, 28/56 areas have observations; the other 28
  returned no data. Keep the unit in each provider request and provenance
  because nominal levels in different currencies are not directly comparable
  across countries.
- IMF MFS_ODC structure is `COUNTRY.INDICATOR.TYPE_OF_TRANSFORMATION.FREQUENCY`.
  `ODCORP_A_ACO_PS_ODCS` is provider-labeled claims on the private sector;
  `XDC` keeps the raw domestic-currency level. Recent quarterly observations
  were found for Switzerland, Japan, Australia, and India in the 8-area
  sample, with additional live hits for Korea, New Zealand, Hong Kong, Norway,
  Sweden, and Mexico. This remains a partial financial-sector measure, not a
  total-economy credit aggregate.
- The MFS_ODC private-credit indicator `ODCORP_A_CT_PS_ODCS` returned no
  observations at quarterly XDC for USA, DEU, GBR, CHE, JPN, CHN, AUS, or IND
  since 2015-Q1. The MFS_FC financial-corporations survey has the broader
  `S12R_A_CT_PS` (“Credit to Private sector”) indicator, but its quarterly XDC
  query also returned no observations in those eight areas. These candidates
  therefore do not replace or broaden the configured ODC claims series.
- IMF MFS_CBS uses the same four dimensions as MFS_ODC. The total-assets key
  `S121_A_TA_ASEC_CB1SR.XDC.Q` returned recent observations for Switzerland,
  Japan, Australia, and India in the 8-area sample. It remains a separate
  central-bank balance-sheet stock.
- IMF FSIC series use the flow version `13.0.1` on the SDMX 2.1 data endpoint.
  That endpoint returns XML by default; use it for the mapped FSIC concepts and
  preserve series-level `SCALE` plus observation-level derivation attributes.
  The IMF SDMX 3.0 route is not used for these FSIC series.
- `ImfQuarterlyFetcher` queries the topical IMF flows configured in
  `config_imf_quarterly.py`.
- The quarterly IMF catalog now records unit, price basis, seasonal adjustment,
  and provider transformation separately. QNEA expenditure components have
  explicit real/current-price and SA/NSA output variants. Default component
  requests select SA variants; callers can select NSA variants independently.
- IMF PPI now defaults to the raw all-items index (`PPI_INDEX`). The published
  YoY rate remains available as a separately named optional provider series.
- OECD AHPI is now routed through the quarterly OECD fetcher with separate
  output concepts for nominal and real house-price indexes, rent index, and
  provider price-to-rent and price-to-income ratio indexes. These use the
  quarterly provider values and the 2015 index unit; they are not calculated
  from other MacroPy columns.
- IMF QNEA dimension values confirmed during inventory: `V` is current prices,
  `Q` is constant prices; adjustment values include `SA` and `NSA`; output
  variants use domestic currency (`XDC`) and quarterly frequency (`Q`).
- `OecdAnnualFetcher` queries DF_FINMARK and its annual DataMapper
  supplement is annual and is not part of the quarterly plan. Quarterly fetches
  now also query OECD AHPI for nominal/real house-price indexes, rent index,
  and price-to-rent/income indexes. AHPI uses quarterly frequency and the
  2015 index unit; its measures are separately named from BIS concepts.
- `QuarterlyFetcher` merges provider panels by country and quarter. New
  overlapping concepts must use distinct canonical names or explicit
  precedence before merging.
- BIS is intentionally excluded from the roadmap's enabled provider set until
  availability is restored.
- `QuarterlyFetcher` now skips BIS by default; callers may opt in with
  `skip_bis=False` when the source is available.
- Data-tab BIS update buttons are paused, and direct/all-provider update
  orchestration returns an explicit skipped result without contacting BIS.
- Country groups include current Euro area (EU-27 group separately), Europe,
  North America, and Asia Pacific. Provider-reported aggregates still need
  explicit dataflow-area mappings and remain separate from these member lists.
- IMF MFS_IR publishes annual, monthly, and quarterly country-specific rates.
  The legacy policy-rate mapping uses indicator `MFS166_RT_PT_A_PT` and the
  dataflow's country/indicator/frequency key order. It is configured as the
  canonical `CB_POLICY_RATE` at quarterly frequency, percent per annum, with
  no seasonal adjustment; availability is country-specific. The IMF dataflow
  page establishes frequency and national-methodology scope, while the IMF
  crosswalk example maps the indicator key ([MFS_IR](https://data.imf.org/en/datasets/MFS_IR),
  [IMF crosswalk example](https://cran.rstudio.com/web/packages/readimf/vignettes/readimf.html)).
- IMF's official dataset catalog lists QNEA, LS, CPI, QGFS, BOP and MFS
  datasets as quarterly-capable. OECD KEI covers quarterly and monthly short-
  term indicators; QNA, QSA, and AHPI provide additional quarterly families.
