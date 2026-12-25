# Learning & portfolio guide

## Skills practiced
1. Import a real large workbook with multiple relevant sheets; audit missingness, duplicates and overlapping periods.
2. Define a useful demand proxy, apply explicit product and geography scope, aggregate to a complete calendar.
3. Explore weekly seasonality, trend, spikes and SKU heterogeneity with initial-training data.
4. Implement baseline, ETS, SARIMA, lag and rolling features, recursive ML with Ridge, forest and Poisson boosting.
5. Evaluate fixed-origin expanding-window validation and untouched holdout; understand WAPE/MAE/RMSE/MASE/bias vs MAPE.
6. Estimate empirical marginal forecast intervals, test empirical coverage and assess limitations.
7. Save, hash-check, and reproduce models, use CLI, export charts, write tests and communicate business impact responsibly.

## How to study
Run the notebook from beginning to end, read each output and reproduce the scripts with CLI. Inspect the CSVs against the source workbook. Explain why the earliest training chooses SKUs and why no random split is used. Trace the lag_7 value at forecast day 10: it must come from predicted day 3, never observed test day 3.

## Exercises (do not overwrite original results)
- Compare per-SKU and pooled WAPE; compute the error of summed panel forecasts and explain why it is different.
- Add expanding folds and use a separate final later holdout if additional data exists.
- Add Croston/SBA or TSB for intermittent demand, or compare direct horizon-specific forecasting with recursive ML.
- Explore asymmetric under- vs overforecast costs and recent inventory availability with authorized data.
- Investigate holidays/retailer-specific operating schedule with appropriate historical sources; avoid assuming zero demand.
- Build calibrated joint uncertainty or hierarchical reconciliation without summing marginal bands.

## Portfolio summary (adapt after you understand the code)
Built a reproducible 28-day retail demand forecasting pipeline from 1.07M real UCI transactions. Audited overlaps, modeled 738 daily observations and 20 training-selected SKU series, evaluated statistical and autoregressive ML methods with four fixed-origin folds and untouched 28-day holdout. Random forest achieved 17.53% catalog test WAPE vs 26.20% weekly naïve; ETS achieved 83.35% SKU-panel test WAPE vs 115.58%. Reported underforecast bias, forecast interval undercoverage, and limitations of observed sales as a demand proxy.

## Interview prompts
- Why could aggregate forecasting be significantly easier than SKU forecasting?
- How does recursive forecasting avoid leakage across a 28-day horizon?
- Why is WAPE sometimes greater than 100%?
- Why is the partial final date removed and why are exact repeated rows retained in the sensitivity analysis?
- Why is the selected SKU model statistical rather than ML?
- What additional datasets would you request before using forecasts to manage inventory?
