# Provider data reports

CSV artifacts from live provider inventories and coverage checks live here so
the development guide and roadmap stay readable. These files are evidence for
mapping decisions; the provider registry and configuration remain the runtime
source of truth. Full sweeps can be large and should be regenerated only when
provider mappings or coverage need to be revisited.

| Report | Contents | Generator |
|---|---|---|
| [Quarterly indicator catalog](quarterly-indicator-catalog.csv) | Configured concept, dataflow, dimensions, units, adjustment, role, and aggregation | Generated from provider configuration |
| [IMF quarterly coverage](quarterly-imf-coverage-2015q1.csv) | 252 concepts across 56 focus areas, from 2015-Q1 | `scripts/check_imf_quarterly_coverage.py` |
| [OECD quarterly coverage](quarterly-oecd-coverage-2015q1.csv) | Configured OECD concepts across configured ISO-2 areas, from 2015-Q1 | `scripts/check_quarterly_mappings.py --provider oecd --all-areas` |
| [Provider structure inventory](provider-structure-inventory.csv) | IMF/OECD flow structures and selector membership | `scripts/inventory_quarterly_structures.py` |
| [QGFS additional coverage](qgfs-additional-quarterly-coverage.csv) | Government finance candidate concept/area results | Targeted IMF coverage sweep |
| [BOP detailed coverage](imf-bop-detailed-coverage.csv) | Balance-of-payments component screening | Targeted IMF coverage sweep |
| [ITG volume/price coverage](imf-itg-volume-price-coverage.csv) | Goods-trade volume and price indexes | Targeted IMF coverage sweep |
| [REER/ULC coverage](imf-reer-ulc-coverage.csv) | ULC-based real effective exchange rate and OECD ULC | Targeted provider coverage checks |
| [OECD KEI availability](oecd-kei-measure-availability.csv) | Quarterly/monthly measure and area availability | `scripts/check_oecd_kei_measure_availability.py` |
| [FSIC sparse refresh](fsic-sparse-refresh-2026-12-30.csv) | Focused refresh for sparse household/corporate balance-sheet series | Targeted IMF coverage refresh |

The main coverage reports and structure inventory can be regenerated with their
scripts' `--output` option. Defaults write under this directory. Targeted
screening reports are retained as point-in-time research evidence and may need
the exact query parameters from the roadmap to reproduce.
