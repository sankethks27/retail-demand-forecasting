# Data dictionary

## Original UCI workbook
| Column | Meaning |
|---|---|
| Invoice | Invoice ID; C prefix indicates cancellation |
| StockCode | Product/stock identifier (string; non-merchandise codes possible) |
| Description | Product text, can be missing or inconsistent |
| Quantity | Signed transaction units |
| InvoiceDate | Date and time of transaction, historical source clock |
| Price | Unit price (GBP in source) |
| Customer ID | Source customer identifier, missing in some records; unused by models |
| Country | Customer's country |
Source sheet and row identifiers exist transiently for audit, not predictors.

## Derived modeling files
- **daily_uk_merchandise_sales.csv**: date (YYYY-MM-DD, full calendar), units (sum qualifying observed quantities; target), transaction_lines (count), invoices (unique invoices each day), sales_value_gbp (sum Quantity × Price; descriptive), day_of_week (name), has_observed_sales (0/1), split (initial_training, rolling_validation, test).
- **daily_selected_sku_sales.csv**: date, stock_code (string), units (target; zero for no recorded sale), product_name (initial training label), split.
- **daily_all_observed_skus.csv.gz**: date, stock_code, units; sparse observed SKU-day totals, with no explicit rows for zero days. Pandas reads gzip automatically.
- **selected_products.csv**: stock_code, initial_units, selling_days, last_sale, eligible (Boolean), product_name, rank (training selection rank). Initial eligibility/rank detailed in reports.

## Reports
| File | Contents |
|---|---|
| data_quality.json | Counts, dates, hashes, filter and duplicate audit |
| sheet_summary.csv, raw_missingness.csv, overlapping_worksheets.csv | Source audit |
| cleaning_waterfall.csv, cleaning_by_sheet.csv | Dispositions and counts, exclusive |
| duplicate_sensitivity.csv | Primary vs dropping all exact repeats |
| initial_training_product_selection.csv | Training-only eligibility/rank inputs |
| initial_training_weekday_summary.csv | Day-of-week count, mean, median, std, total |
| forecast_origins.csv | stage/fold, history and forecast start/end, history_days, horizon_days |
| validation_forecasts.csv.gz, test_forecasts.csv | scope (aggregate or sku), stage, fold, model, origin (last available day), date, horizon (1-based), stock_code (UK_ALL or SKU), actual units, forecast units, mase_scale (prior seasonal-naïve error) |
| validation_model_comparison.csv | scope/model, observations, actual_units, forecast_units, mae, rmse, wape, bias, mase, smape, selected |
| validation_fold_metrics.csv | same metrics by scope/model/fold |
| test_model_metrics.csv | held-out metrics for selected and benchmark |
| test_metrics_by_sku.csv | held-out metrics per product/model |
| test_metrics_by_horizon_week.csv | held-out metrics by week |
| test_selected_skus_daily_total.csv | Daily summed point forecasts and actuals of 20 products |
| validation_residual_quantiles.csv | scope/model/stock_code/horizon_week, residual_q10, residual_q90, calibration_n |
| test_forecast_intervals.csv | selected test predictions plus interval fields and covered Boolean |
| future_28_day_forecasts.csv | historical after-origin predictions: same scope/model, future_refit stage, origin/date/horizon/stock_code/forecast, residual calibration and lower_80/upper_80; no actual |
| saved_model_forecasts.csv | saved artifact replay, plus product_name |
| test_interval_coverage.csv | scope/horizon_week, observations, fraction covered |
| statistical_fit_notes.csv | scope/stage/fold/model/series/warning/fallback; empty if no fitting warnings |
| model_metrics.json | summary, metrics, selection rule, interval caveats, dates |
| figures/ | 14 charts explained in notebook |
| Retail_Demand_Forecasting.html | executed notebook with full outputs |
| FINDINGS.md, tested_environment.json, test_results.txt | conclusions, environment, verification |
All ratios (WAPE, bias, sMAPE, coverage) are fractions unless explicitly printed as percentages. Forecasts may be fractional expected units. Codes are strings, not numeric values. WAPE pooled over SKU-days does not equal WAPE of aggregate panel totals. Marginal intervals not joint uncertainty.
