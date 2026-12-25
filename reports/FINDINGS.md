# Results — 28-day fixed-origin retail demand backtest

## Key findings
UCI Online Retail II (Chen, 2012, CC BY 4.0) contains 1,067,371 actual lines, of which 933,583 qualified as observed UK merchandise sales after stated filters. 738 calendar days, 4,695 qualifying SKUs and 9,118,358 total units. Saturday averaged only 55.6 recorded units during the initial training period; this is a descriptive recorded-sales pattern, not evidence of a fixed closing schedule.

| Scope | Selected validation model | Validation WAPE | Baseline validation WAPE | Holdout WAPE | Baseline test WAPE | Relative WAPE reduction |
|---|---|---:|---:|---:|---:|---:|
| UK total | Random forest | 28.13% | 37.48% | 17.53% | 26.20% | 33.1% |
| 20 SKU panel | ETS weekly | 109.39% | 124.95% | 83.35% | 115.58% | 27.9% |

Aggregate test dates: 2011-11-11 to 2011-12-08. Actual 606,363 observed units; random forest 536,788 predicted; weekly naïve 679,020. Mean absolute error 3,796.84 units/day; RMSE 6,216.65; signed bias −11.47%; MASE 0.697. The chosen model still underpredicted the busy pre-Christmas period.

20-product panel: 560 product-days, actual 46,149 units; ETS point predictions 44,940.58, baseline 51,676. MAE 68.69 units per SKU-day; RMSE 173.89; signed bias −2.62%; MASE 0.742. WAPE uses daily SKU errors separately, so aggregate bias close to zero does not mean accurate individual forecasts. Panel WAPE is large, despite beating the baseline.

## Uncertainty
Empirical validation residual nominal 80% intervals covered 20/28 aggregate actuals (71.43%) and 410/560 product actuals (73.21%) on holdout. Undercoverage and limited sample are clear limitations. Mean interval widths were 12,659.51 aggregate units/day and 128.32 units/SKU-day. No joint interval is implied.

## Historical after-origin forecasts
Refit selected models through 2011-12-08, forecast 2011-12-09 through 2012-01-05. Total point forecast sum 522,277.82 units; selected 20-product sum 51,219.13 units. Actuals for these complete days are unavailable. These are historical model predictions, not present-day forecasts or recommended order quantities. See forecast CSVs for daily point forecasts and marginal bounds.

## What to do next
Consider updating from actual recent data, investigate per-product errors and potential intermittent/large wholesale spikes, calibrate intervals on multiple nonoverlapping periods, and use inventory availability and transactional promotions for practical forecasting. Do not claim a reduction in stockouts or cost without outcome data and inventory simulation. 
