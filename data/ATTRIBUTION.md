# Original data source and reuse
Daqing Chen (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
- DOI: https://doi.org/10.24432/C5CG6D
- Dataset page: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Source archive: https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Source describes actual transactions of a UK-based non-store retailer, including wholesale customers.
- Bundled `data/original/online_retail_ii.zip` is the unmodified downloaded archive. Its `online_retail_II.xlsx` workbook has worksheets Year 2009-2010 and Year 2010-2011. No replacement with synthetic data.
- SHA-256 archive: 572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb
- SHA-256 workbook: bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980

## Changes
Processed datasets are derived from the original source by cross-sheet overlap reconciliation, UK-only and positive-quantity/price noncancelled merchandise filtering, exclusion of partial final date, daily sum aggregation, complete calendar and training-only SKU selection as documented in METHODOLOGY.md. Source customer IDs are not used in forecasting or exposed in derived CSVs. Original includes historical customer identifiers as provided by UCI. This project attributes UCI data throughout; original data and derivatives retain attribution and CC BY 4.0 conditions. Source license does not imply UCI endorses this project.
