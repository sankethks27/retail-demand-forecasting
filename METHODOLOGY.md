# Methodology and modeling protocol

## 1. Target and decisions
Target is observed positive units sold per calendar day. All in-scope UK merchandise contributes to one total, plus a separate panel of 20 active high-volume products. Use units not GBP or unique customers. Keep actual wholesale spikes. Revenue and invoice counts are descriptive only. No source has stockouts or actual availability; no inference of latent demand or business savings.

## 2. Source audit and cleaning
Read both workbook sheets with calamine. Preserve invoice and product IDs as strings. Match exact all-eight-field repeated rows in the overlapping timestamp range, joining on occurrence numbers inside each distinct source-row group. Remove second-sheet matches (22,523); the exact duplicates elsewhere could be genuine because no unique line identifier is supplied. Retain other identical lines in primary case but report a drop-all-exact sensitivity (922,006 lines, 9,085,371 units vs 933,583 lines, 9,118,358 units). Missing customer IDs or description do not remove a qualifying record. Dispositions are assigned mutually exclusively in order: overlapping repeat, terminal partial date, non-UK, cancellation prefix C, nonpositive quantity, nonpositive price, nonmerchandise code (regex ^\d{5,}[A-Za-z]*$). Some valid items might not meet the code pattern; no independent catalog validation. Last date is excluded because source ends 12:50 on 9 December 2011. Calendar completion imposes recorded-sales zero where no qualifying observation, including weekends. It does not establish closures or stock availability. All-day data completeness is assumed for preceding dates; not independently verified.

## 3. Time-based split and SKU choice
Initial 598 days (2009-12-01 to 2011-07-21). SKU eligibility: at least 60 days with observed positive sales and last sale within 28 days of training end; rank by initial units descending, stock code tie-break; select top 20. Name is modal nonmissing initial-training description (alphabetical tie-break). Four 28-day validation folds (2011-07-22 to 2011-08-18, 2011-08-19 to 2011-09-15, 2011-09-16 to 2011-10-13, 2011-10-14 to 2011-11-10). Expand training with only dates strictly before each origin; do not update inside each 28-day forecast. Test 2011-11-11 to 2011-12-08. Never use test observations for selection or interval calibration. All models use the same observations per scope. Refit after holdout for 2011-12-09 through 2012-01-05.

## 4. Candidates
| Model | Design |
|---|---|
| Last value | Last recorded day, repeated |
| Weekly seasonal naïve | Repeat prior 7 days; primary benchmark |
| Four-week weekday mean | Average four preceding occurrences of same weekday |
| Year-aligned naïve | 364-day lag keeps weekdays aligned (not holidays) |
| ETS | Additive damped trend and additive weekly seasonality, per series |
| SARIMA | Aggregate only, (1,0,1)(0,1,1,7), max 70 iterations |
| Ridge | alpha=20; median imputation (incl. missing indicators), standardization, one-hot product, recursive |
| Random forest | 90 trees, max depth 10, min leaf 6, random seed 42; median imputation, one-hot product, recursive |
| Histogram gradient boosting | Poisson deviance, 160 iterations, 15 leaves, min leaf 20, learning rate .06, L2 .5, categorical series, seed 42, recursive |

Train feature matrix within each origin. Day-of-week/month/day-of-month, cyclic weekday and annual terms, elapsed days, series ID; lags 1/7/14/21/28/56/364; shifted rolling means 7/28/56, population SD 7/28, same weekday average prior four weeks. First 56 rows excluded; missing 364 lag until available (median imputer or native missing support). Training features cannot access target day or after. During fixed-origin prediction use actuals available at origin and recursively generated predictions thereafter. No future observed sales, transaction value, inventory or promotions as predictors. Nonnegative clipping for all models. Statistical fitting warnings and fitting fallback logged; nonfinite statistical outputs fall back to four-week weekday mean. No fit notes in this run means no reported fit issues, not statistical assurance.

## 5. Metrics and selection
Let a be observed, f forecast, e=f-a. WAPE = sum |e| / sum a (undefined if denominator zero); MAE=mean |e|; RMSE=sqrt(mean e^2); signed bias=sum e/sum a; MASE=average |e| / series training weekly-naïve absolute-difference scale, undefined if scale zero; sMAPE=mean 2|e|/(a+f), with both-zero terms zero. MAPE unsuitable for zero actual days. WAPE weights aggregate errors by total actual volume, may exceed 100%. SKU WAPE sums daily absolute error across all SKU-days before dividing, not WAPE of panel daily sums. Pool four validation folds and select minimum WAPE independently by scope; ties alphabetical. Predeclare weekly seasonal naïve as test benchmark; do not evaluate all candidates on test to pick after the fact. Hyperparameters fixed in code, no exhaustive search. Report fold and week errors and SKU-specific test metrics.

## 6. Uncertainty
Selected model residual a-f from validation only, 10th/90th quantiles per series and horizon week (four folds × seven days = 28 residuals). Add residual endpoints to point forecast, lower clipped at zero, upper no lower than lower. Evaluate actual marginal coverage in test. Serial correlation, sparse residual sample and changing sales mean this is heuristic, not conformal or guaranteed calibrated. Do not add marginal bounds into a joint interval; sums in JSON are descriptive only. Coverage below 80% in this example. Aggregate and selected panel forecasts are separate, not hierarchically reconciled.

## 7. Saved artifacts and evaluation limits
Two selected holdout models only through 2011-11-10 and two future-refit models through 2011-12-08. Hash-verified joblib with versions recorded; loader regenerates 1–28 days, fixed scope/SKU. Do not deserialize unknown files. Forecasts after 2011-12-08 lack complete test actuals and are strictly historical. Statistical ETS beat ML for SKU scope, despite random forest winning total. High relative SKU error and interval undercoverage, one historical retailer, sales spikes, incomplete target proxies, early product selection, and independent forecasting limit real-world application. Further work needs recent authorized sales with availability, promotions, stock, cost, lead times and operational constraints, and additional rolling test windows. No inventory purchase advice.
