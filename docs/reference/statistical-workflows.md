# Statistical workflow validation

MacroPy treats forecasting as an out-of-sample experiment, not as evidence
that a model is predictively useful merely because it fits. The shared
evaluation layer provides the supported correctness boundary.

## Validated controls

| Risk | Control and evidence |
|---|---|
| Look-ahead leakage | Expanding-origin samples train only on observations available at the forecast origin. A future-value mutation test proves earlier predictions are unchanged. |
| Publication delay | `information_lag` moves the usable information set back without changing the forecast origin or target horizon. |
| Horizon alignment | Annual integer periods and quarterly `Period` indexes retain their native units; annual and Q4 comparisons use identical country-years. |
| Unequal samples | Model comparisons retain only country-period observations shared with every requested model. |
| Weak benchmark | `NaiveForecaster` supplies a persistence forecast using the latest observable target value. Candidate models must be scored against it on a common sample. |
| Independent implementation | The ridge primitive is reconciled with Scikit-learn and the ARIMA wrapper with a direct Statsmodels forecast. |
| Randomness | Stochastic BVAR bootstrap forecasts accept `random_state` and have a reproducibility test. Pipeline Monte Carlo evaluation records an explicit seed. |
| Probability/interval calibration | Phase-confidence calibration is reported by country and horizon. Forecast intervals can be evaluated with empirical coverage, coverage gap, mean width, and the Gneiting-Raftery interval score. |
| Missing data | Pre-fit eligibility reports exact usable lagged samples and either raises or explicitly skips ineligible countries. |

The standard comparison is therefore:

1. define the target, period frequency, horizon, lags, publication delay, and
   minimum training window;
2. generate expanding-window predictions for both the candidate and
   `NaiveForecaster`;
3. restrict scoring to their common country-period sample;
4. report country-level and equally weighted cross-country errors; and
5. assess interval or confidence calibration when probabilistic output exists.

## Conventions

- Point error is `prediction - actual`.
- MAE and RMSE use unrounded errors in the target's native units.
- Direction accuracy compares the signs of prediction and actual.
- Interval coverage includes observations exactly on either bound.
- `coverage_gap` is empirical minus nominal coverage.
- Forecast horizons are panel periods: one for annual data and four for a
  one-year-ahead quarterly experiment.

## Limitations

- ARIMA, VAR, VECM, and BVAR results depend on stationarity, lag selection,
  parameter stability, and adequate sample size. MacroPy does not make those
  assumptions true automatically.
- Confidence intervals are model-conditional. Good nominal coverage on a
  short backtest does not establish future calibration.
- Cross-country aggregate scores weight countries equally, not by GDP,
  population, or observation count.
- The generic `ModelOptimizer` supports ordinary repeated k-fold validation
  for non-temporal tabular research. It must not be used for economic time
  forecasts; use the expanding or walk-forward workflows instead.
- P-values, in-sample fit, information criteria, and successful execution are
  diagnostics—not proof that a forecast is economically useful.
