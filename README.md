# Phase 21 · Project 13 — Retail Demand Forecasting

## Project Results

### Retail Demand Forecasting Dashboard

![Demand Forecasting](reports/figures/14_retail_demand_overview.png)

**Python | Time series | Statistical forecasting | Machine learning**

## Business problem
Forecast the next 28 calendar days of observed UK merchandise unit sales at a real online retailer. Compare statistical and ML forecasts with simple benchmarks, assess accuracy on a later period, quantify uncertainty and provide reproducible future historical forecasts. Units are quantities sold, not revenue or unconstrained demand.

## Real data included — no dataset download needed
This project bundles the full, unchanged UCI **Online Retail II** source archive (Chen, D., 2012; CC BY 4.0; [dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii); [DOI](https://doi.org/10.24432/C5CG6D)) in `data/original/online_retail_ii.zip`. The workbook contains two sheets and 1,067,371 transaction lines from Dec 2009 to Dec 2011. Do not substitute synthetic data. `data/ATTRIBUTION.md` documents reuse and checksums.

- 933,583 qualifying UK merchandise transaction lines, 9,118,358 observed units, 4,695 SKU codes.
- 22,523 overlapping worksheet rows removed by occurrence matching. Other exact repeats retained conservatively; sensitivity report included.
- 738 complete calendar days, 135 zero recorded-sales days; 9 Dec 2011 excluded because the final source timestamp is midday.
- One aggregate series and 20 SKU series (14,760 daily panel rows). SKU selection is based only on earliest training.

## Start on Windows PowerShell
Extract the entire project ZIP and open the extracted `Retail_Demand_Forecasting_Project_13` folder in VS Code or PowerShell. Install 64-bit Python 3.12 (or compatible 3.11+) first. Run from project root:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```
Open `notebooks/Retail_Demand_Forecasting.ipynb`, select the environment's Python kernel and **Run All**. If the kernel is not listed:
```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name retail-forecast --display-name "Retail Forecast (Python)"
```
Use that kernel. Explicit `python.exe -m jupyterlab` avoids “jupyter not recognized” and does not need activation. A package installation needs internet once; subsequent analysis uses bundled data. Allow several minutes and sufficient RAM for the million-row workbook. Tested in Linux Python environment (see reports/tested_environment.json); Windows launch commands provided but not executed here.

## Commands (from root)
```powershell
# Full source-to-reports/model/chart pipeline
.\.venv\Scripts\python.exe run_project.py
# Forecast from saved trusted artifacts, without re-training
.\.venv\Scripts\python.exe -m src.predict --scope both --days 28
.\.venv\Scripts\python.exe -m src.predict --scope aggregate --days 28
.\.venv\Scripts\python.exe -m src.predict --scope sku --stock-code 84077 --days 28
# Re-execute notebook; writes notebook and standalone HTML
.\.venv\Scripts\python.exe -m src.build_notebook --execute --kernel retail-forecast
# Run verification tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
For macOS/Linux use `python3 -m venv .venv`, then `.venv/bin/python` in place of the Windows executable. A 1–28 day saved-model forecast is supported; specify `--output path.csv` to avoid overwriting the default combined CSV with a subset. The notebook and HTML already contain genuine executed outputs.

## Chronological design and results
598 initial training days (1 Dec 2009–21 Jul 2011); four expanding and nonoverlapping validation horizons of 28 days (22 Jul–10 Nov 2011); untouched 28-day holdout (11 Nov–8 Dec 2011). Selection is based only on pooled validation WAPE. Historical future forecasts refit all 738 days through 8 Dec 2011 and cover 9 Dec 2011–5 Jan 2012.

| Scope | Selected method | Validation WAPE | Holdout WAPE | Weekly naïve WAPE | Holdout MAE (units) | Holdout RMSE (units) |
|---|---|---:|---:|---:|---:|---:|
| UK total merchandise | Random forest autoregression | 28.13% | 17.53% | 26.20% | 3,796.84 | 6,216.65 |
| 20-product panel | Damped trend/weekly ETS | 109.39% | 83.35% | 115.58% | 68.69 | 173.89 |

WAPE is an error ratio (may exceed 100%), not classification accuracy. Lower is better. Aggregate holdout WAPE improved 33.1% relatively versus weekly naïve; panel improved 27.9%. The selected aggregate model underforecast by 11.47%; the panel by 2.62%. Holdout nominal 80% interval coverage was only 71.43% for aggregate and 73.21% across product-days. These results do not establish operational readiness. Future refit point forecasts sum to approximately 522,278 aggregate units and 51,219 panel units; no complete actuals available. Independent total and SKU forecasts are not reconciled.

## File guide
```text
Retail_Demand_Forecasting_Project_13/
  README.md                 Setup, run, results
  DATA_DICTIONARY.md         Raw and processed data columns; reports
  METHODOLOGY.md             Cleaning, leakage control, models, metrics, limitations
  LEARNING_AND_PORTFOLIO.md  Learning path, exercises, interview prompts
  requirements.txt          Dependencies
  run_project.py            Full offline pipeline
  data/
    ATTRIBUTION.md           Source, license and hashes
    source_manifest.json     Machine-readable provenance
    original/online_retail_ii.zip   Full original workbook archive
    processed/
      daily_uk_merchandise_sales.csv     738-day total
      daily_selected_sku_sales.csv      20 x 738 panel
      daily_all_observed_skus.csv.gz    Observed SKU-day totals
      selected_products.csv            Training-selected SKU metadata
  src/
    prepare.py               Raw workbook audit, cleaning, daily series
    model.py                 Models, expanding backtest, uncertainty, persistence
    predict.py               CLI for saved-model prediction
    visualize.py             14 figures and dashboard
    build_notebook.py        Notebook creation, execution, HTML export
  notebooks/Retail_Demand_Forecasting.ipynb
  models/                    Four joblib forecasters and metadata
  reports/                   Forecasts, audit, metrics, HTML, findings, test results
    figures/                 13 analytical charts + overview
  tests/test_project.py      Automated source/data/forecast checks
```

## Limits and use
This historical single-retailer example predicts recorded units, not underlying demand or real-time quantities. No stockouts, availability, opening information, promotions, lead times or current sales. Large wholesale orders can distort product series. Zero recorded sales does not prove zero demand. A product-level WAPE of 83% is substantial. Intervals are marginal empirical estimates with undercoverage; don't add their bounds to get total uncertainty. Do not use these historical outputs as inventory order recommendations. For production, use recent authorized data, availability/promotion inputs, dynamic backtesting, calibration and service level monitoring. Load only trusted joblib artifacts with pinned versions.

## Live Application

🚀 [Launch Retail Demand Forecasting Dashboard](https://sanketh-retail-demand-forecasting.streamlit.app/)

## Application Features

- Aggregate retail sales forecasting
- Individual SKU forecasting
- Interactive time-series visualization
- Forecast uncertainty intervals
- Downloadable forecast results
- Historical model performance evaluation

## Technology Stack

Python | Pandas | NumPy | Scikit-learn |
Statsmodels | Streamlit | Machine Learning
