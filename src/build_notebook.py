"""Create, execute and export the project notebook with genuine outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 13 — Retail Demand Forecasting
**Real retail transactions • Python • Time series analysis • Statistical forecasting • Machine learning**

**Business question:** How reliably can a retailer forecast the next 28 days of recorded unit sales, and how much does performance vary between total merchandise sales and individual products?

We use the real [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii), Daqing Chen (2012), [DOI](https://doi.org/10.24432/C5CG6D), CC BY 4.0. The untouched source workbook is included in its original download ZIP. It records transactions at a UK-based online retailer from December 2009 to December 2011. No synthetic transactions. Observed sales are a proxy for demand, not unconstrained demand: stockouts, inventory and unmet demand are unknown.

The project forecasts total UK merchandise units and a separately modeled panel of 20 high-volume products. The exercise is historical, not a current retail forecast."""),
md("""## 1. Import and reproducibility
Run from the project root or notebooks directory. All artifacts can be regenerated offline from the original dataset after installing requirements."""),
code("""from pathlib import Path
import sys, json
import pandas as pd
import numpy as np
from IPython.display import display, Image
ROOT = Path.cwd()
if not (ROOT / 'src').is_dir():
    ROOT = ROOT.parent
assert (ROOT / 'src').is_dir()
sys.path.insert(0, str(ROOT))
from src.prepare import prepare, DATA, REPORTS, MODELS, DATE, SKU, TOTAL, HORIZON
from src.model import (fit_and_save, wide_data, training_features, features_at, BASELINE, measures)
from src.predict import load_forecaster, forecast_saved
from src.visualize import main as make_charts
def report(name, **kwargs):
    return pd.read_csv(REPORTS / name, dtype={'stock_code':str}, **kwargs)
def figure(name):
    display(Image(filename=str(REPORTS / 'figures' / name)))
print('Python', sys.version.split()[0], '| pandas', pd.__version__)
print('Project source archive present:', (ROOT / 'data/original/online_retail_ii.zip').exists())"""),
md("""## 2. Load and audit the original transaction workbook
Two worksheets overlap during 1–9 December 2010. Exact matches are paired across worksheets using all eight fields and occurrence counts; repeat entries from the later sheet are removed only where matched. Other identical lines are retained conservatively because distinct purchases may look identical. A sensitivity analysis shows the consequence of dropping all exact repeats. Missing customer IDs are irrelevant to unit forecasting; missing descriptions do not invalidate a product's stock code."""),
code("""agg, panel, catalog, origins, q = prepare()
display(report('sheet_summary.csv'), report('raw_missingness.csv'))
display(report('overlapping_worksheets.csv'))
display(report('duplicate_sensitivity.csv'))
print('Original transaction rows:', f"{q['source_rows']:,}")
print('Matched overlapping rows removed:', f"{q['cross_sheet_repeat_rows_removed']:,}")"""),
md("""## 3. Scope, calendar and target construction
Filter UK noncancelled positive-quantity, positive-price merchandise lines (numeric-leading stock code heuristic). Exclude the terminal partial day, 9 Dec 2011. Apply mutually exclusive filtering to make totals auditable. Sum quantities to daily units. Complete the daily calendar, recording zero when no qualifying sales appear. These zeros reflect no recorded sales, not confirmed store closures or zero latent demand.

Select 20 products using **only** initial training: minimum 60 selling days, last sale within the final 28 initial-training days, then descending total units. The remaining catalog contributes to total sales but is not individually forecast. Revenue and invoice counts are descriptive, not predictors."""),
code("""display(report('cleaning_waterfall.csv'))
display(agg.head(), panel.head())
display(catalog[['rank','stock_code','product_name','initial_units','selling_days','last_sale']])
print(f"{q['calendar_days']} calendar days | {q['zero_observed_sales_days']} zero-sales days | {q['retained_distinct_skus']} in-scope SKUs")
print(f"{q['retained_sales_lines']:,} sales lines; {q['retained_units']:,} units; {len(panel):,} selected-product daily rows")"""),
md("""## 4. Chronological validation design
Initial training covers 598 days. Four rolling validation origins each predict the following 28 days without observing any target within the horizon. Training grows after each origin. Select the best model **separately for each scope** by pooled validation WAPE, breaking ties alphabetically. The final 28 days are untouched for model selection. Refit the chosen methods on all 738 complete days only after evaluation.

Random splitting is inappropriate for a time-series forecast. The held-out period is 11 Nov–8 Dec 2011, and after-origin date range is 9 Dec 2011–5 Jan 2012."""),
code("""display(origins)
assert (pd.to_datetime(origins.forecast_start) - pd.to_datetime(origins.history_end)).dt.days.eq(1).all()
display(agg.groupby('split', sort=False).agg(days=('date','size'), observed_units=('units','sum')))"""),
md("""## 5. Exploratory analysis and feature engineering
Inspect initial training only for model-development EDA. A trailing 28-day mean smooths lumpy transactions. Weekday patterns are visible; no assumption is made that every Saturday or holiday is closed.

ML uses lags 1/7/14/21/28/56/364 and strictly historical rolling means (7/28/56), standard deviations (7/28), weekday mean from four prior weeks, known date/calendar features, elapsed time, and product identity. The 364-day lag preserves weekdays but does not align moving holidays. Each row's target is excluded from its predictors. In recursive prediction, later steps feed back **predicted** rather than actual units."""),
code("""history = wide_data(agg, panel)['aggregate']
initial = history.loc[:'2011-07-21']
features, target = training_features(initial)
i = 420
inference_features = features_at(initial.iloc[:i].to_numpy(), initial.index[i], initial.index[0])
display(features.iloc[[i-56]].round(2), inference_features.round(2))
np.testing.assert_allclose(features.iloc[i-56].astype(float), inference_features.iloc[0].astype(float), equal_nan=True)
assert target[i-56] == initial.iloc[i,0]
print('Training and recursive inference feature alignment: PASS')
display(report('initial_training_weekday_summary.csv'))"""),
md("""## 6. Fit baselines, statistical methods and machine learning
- Last observed value, weekly seasonal naïve, four-week same-weekday mean, and 364-day weekday-aligned naïve.
- Damped additive trend and weekly seasonality in exponential smoothing (ETS); aggregate-only SARIMA with weekly seasonal differencing.
- Ridge autoregression, random forest autoregression, histogram gradient boosting with Poisson loss. Product identities are encoded and ML learns a pooled model over the panel.
- Statistical fitting warnings and any fallback are logged. Nonfinite forecasts fall back to four-week weekday mean; negative predictions are clipped to zero.

Metrics: **WAPE = sum absolute error / sum actual units**, MAE and RMSE in units per daily prediction, signed bias = net error / sum actual (positive means overforecast), MASE scales errors by each series' prior-history weekly naïve absolute difference. sMAPE defines both-zero terms as zero. Avoid MAPE on zero days. WAPE may exceed 100%; it is an error ratio, not classification accuracy."""),
code("""comparison, fold_metrics, test_metrics, tests, intervals, future, metrics = fit_and_save(agg, panel, origins)
make_charts()
display(comparison[['scope','model','wape','mae','rmse','bias','mase','selected']].round(4))
figure('01_data_cleaning.png')
figure('02_daily_sales_trend.png')
figure('03_weekday_seasonality.png')
figure('04_selected_products.png')
figure('05_forecast_origins.png')"""),
md("""## 7. Model selection strictly on validation
The winning model may differ by scope because total sales smooth heterogeneous SKU-level spikes. Rank by pooled WAPE rather than mean fold-level percentages. Results compare fixed-origin multi-step forecasts, not a one-day rolling prediction with test-day actuals."""),
code("""figure('06_aggregate_model_comparison.png')
figure('07_sku_model_comparison.png')
figure('08_validation_fold_errors.png')
for scope, m in metrics['scopes'].items():
    print(scope, ':', m['selected_model'], '| validation WAPE', f"{m['validation_wape']:.2%}")
display(report('statistical_fit_notes.csv').head(10))"""),
md("""## 8. Untouched 28-day test
Evaluate the preselected methods and predeclared weekly seasonal-naive baseline on the same horizon. Product panel metrics are calculated across all 560 product-days (not after summing product forecasts). Negative bias indicates underforecast. No model selection or feature refitting uses held-out actuals."""),
code("""display(test_metrics[['scope','model','actual_units','forecast_units','wape','mae','rmse','bias','mase','smape']].round(4))
for scope, m in metrics['scopes'].items():
    b=m['test_baseline']['wape'];s=m['test_selected']['wape']
    print(f"{scope}: relative WAPE reduction {(b-s)/b:.1%}; signed bias {m['test_selected']['bias']:.2%}")
figure('09_holdout_aggregate.png')
figure('10_holdout_sku_examples.png')
figure('11_holdout_product_errors.png')"""),
md("""## 9. Forecast uncertainty and error by horizon
Estimate empirical 10th and 90th percentiles of actual-minus-forecast residuals for each series and each horizon week using **only validation** predictions (28 residuals per bucket). Add those to the point forecast and clip nonnegative. Nominal 80% marginal intervals are heuristic, not guaranteed calibrated, and do not constitute an 80% interval for the sum of products or dates. Actual test coverage, shown below, is the honest check. Wide intervals and low SKU reliability limit operational use."""),
code("""display(report('validation_residual_quantiles.csv').head(8))
display(report('test_interval_coverage.csv').round(4))
for scope,m in metrics['scopes'].items():
    print(scope, 'actual test coverage:', f"{m['validation_residual_80_interval_test_coverage']:.2%}")
figure('12_horizon_error_coverage.png')"""),
md("""## 10. Refit after the holdout and generate historical forecasts
The final model artifacts use all complete days through 8 December 2011. Forecasts cover 9 December 2011 to 5 January 2012. The original data contains only a partial 9 December, intentionally excluded; no complete post-origin actuals are available. These results are not evaluated and are not forecasts for today. Point forecasts can be fractional expected units, not order quantities or purchasing recommendations."""),
code("""saved = forecast_saved()
saved.to_csv(REPORTS / 'saved_model_forecasts.csv', index=False, date_format='%Y-%m-%d', float_format='%.10g')
display(saved[saved.scope.eq('aggregate')][['date','forecast','lower_80','upper_80']].head(10).round(1))
display(saved[saved.scope.eq('sku') & saved.stock_code.eq(catalog.iloc[0].stock_code)][['date','stock_code','product_name','forecast','lower_80','upper_80']].head(10).round(1))
display(saved.groupby('scope').forecast.sum().rename('28-day point forecast units').round(1))
figure('13_historical_future_forecast.png')"""),
md("""## 11. Verify saved-model predictions and reconcile artifacts
The held-out models retain only data up to 10 November 2011, and future-refit models through 8 December. Joblib is intended for trusted files and pinned dependency versions; the loader checks file hashes. Forecasting from these saved artifacts must reproduce the CSV predictions. The aggregate and selected-SKU forecasts are independent and not reconciled."""),
code("""assert sum(q['disposition'].values()) == q['source_rows']
assert agg.units.sum() == q['retained_units']
assert len(agg)==738 and len(panel)==20*738
assert len(saved)==28*21
for scope in ('aggregate','sku'):
    model, meta = load_forecaster(scope,'holdout')
    pred = model.forecast()
    assert meta['history_end']=='2011-11-10'
    p = tests[(tests.scope==scope)&(tests.model==meta['model'])].pivot(index='date',columns='stock_code',values='forecast')
    np.testing.assert_allclose(pred[p.columns].to_numpy(), p.to_numpy(), rtol=1e-7, atol=1e-6)
    s=saved[saved.scope.eq(scope)].sort_values(['date','stock_code'])
    f=future[future.scope.eq(scope)].sort_values(['date','stock_code'])
    np.testing.assert_allclose(s.forecast, f.forecast, rtol=1e-7, atol=1e-6)
    print(scope, meta['model'], '| holdout and future replay PASS')
print('Notebook reconciliation checks: PASS')
figure('14_retail_demand_overview.png')"""),
md("""## 12. Conclusions and practical next steps
Use the holdout and validation reports together, rather than claiming the lowest error on one period guarantees a business benefit. Recorded sales can fall because of stockouts, assortment changes or store closure; none are observed here. Wholesale orders, irregular product demand, old historical period and single-retailer coverage limit transferability. Product forecasts are much harder and the nominal intervals under-cover on this test. Track bias and coverage, assess service levels with actual stock and lead-time data, and use recent permissioned transactions with promotion and availability indicators for a production model. Consider intermittent-demand models, probabilistic forecasting and hierarchical reconciliation. Never use these historical point estimates as a current purchase order policy.

See the README, methods, data dictionary, attribution, reports, source code and automated tests.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Retail_Demand_Forecasting.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Retail_Demand_Forecasting"}})
        (ROOT/"reports/Retail_Demand_Forecasting.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
