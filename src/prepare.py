"""Convert the real Online Retail II workbook to leak-resistant daily demand series."""
from pathlib import Path
from zipfile import ZipFile
import io,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/processed';REPORTS=ROOT/'reports';MODELS=ROOT/'models'
ARCHIVE=ROOT/'data/original/online_retail_ii.zip';DATE='date';SKU='stock_code';Y='units';TOTAL='UK_ALL';HORIZON=28;N_FOLDS=4;N_SKU=20
SOURCE_COLS=['Invoice','StockCode','Description','Quantity','InvoiceDate','Price','Customer ID','Country']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_source():
    with ZipFile(ARCHIVE) as z:
        b=z.read('online_retail_II.xlsx')
    with pd.ExcelFile(io.BytesIO(b),engine='calamine') as x:
        sheets=[]
        for s in x.sheet_names:
            a=pd.read_excel(x,sheet_name=s,dtype={'Invoice':'string','StockCode':'string','Description':'string','Country':'string'})
            assert list(a.columns)==SOURCE_COLS
            a['InvoiceDate']=pd.to_datetime(a['InvoiceDate']);a.insert(0,'source_sheet',s);a.insert(1,'source_row',np.arange(2,len(a)+2))
            sheets.append(a)
    return sheets,hashlib.sha256(b).hexdigest()
def overlap_mask(a,b):
    """Match occurrence counts of exact source rows across overlapping worksheet dates."""
    lo=b.InvoiceDate.min();hi=a.InvoiceDate.max()
    ap=a[a.InvoiceDate.between(lo,hi)][SOURCE_COLS].copy()
    bp=b[b.InvoiceDate.between(lo,hi)][SOURCE_COLS+['source_row']].copy()
    ap['_occ']=ap.groupby(SOURCE_COLS,dropna=False,sort=False).cumcount()
    bp['_occ']=bp.groupby(SOURCE_COLS,dropna=False,sort=False).cumcount()
    hit=bp.merge(ap.assign(_matched=True),on=SOURCE_COLS+['_occ'],how='left',validate='one_to_one')
    ids=hit.loc[hit._matched.eq(True),'source_row']
    mask=b.source_row.isin(ids)
    diag=pd.DataFrame({'date':pd.date_range(lo.normalize(),hi.normalize(),freq='D')})
    for name,frame in [('first_sheet_in_overlap',a[a.InvoiceDate.between(lo,hi)]),('second_sheet_in_overlap',b[b.InvoiceDate.between(lo,hi)]),('matched_removed_second_sheet',b[mask])]:
        z=frame.InvoiceDate.dt.normalize().value_counts()
        diag[name]=diag.date.map(z).fillna(0).astype(int)
    diag['retained_second_sheet']=diag.second_sheet_in_overlap-diag.matched_removed_second_sheet
    return mask,diag
def prepare():
    for p in [DATA,REPORTS,MODELS]:p.mkdir(parents=True,exist_ok=True)
    sheets,workbook_sha=load_source();a,b=sheets
    overlap,diag=overlap_mask(a,b);diag.to_csv(REPORTS/'overlapping_worksheets.csv',index=False)
    d=pd.concat([a,b],ignore_index=True)
    dup_mask=np.r_[np.zeros(len(a),dtype=bool),overlap.to_numpy()]
    start=d.InvoiceDate.min().normalize();last=d.InvoiceDate.max().normalize();end=last-pd.Timedelta(days=1)
    dates=pd.date_range(start,end,freq='D');test_start=dates[-HORIZON];earliest_val=test_start-pd.Timedelta(days=N_FOLDS*HORIZON)
    # Mutually exclusive disposition (order matters). Keep positive-price, positive-quantity UK merchandise invoice lines.
    reasons=[dup_mask,d.InvoiceDate.dt.normalize().ge(last),d.Country.ne('United Kingdom').fillna(True).to_numpy(bool),
      d.Invoice.str.upper().str.startswith('C',na=False).to_numpy(bool),d.Quantity.le(0).to_numpy(),d.Price.le(0).to_numpy(),
      (~d.StockCode.str.fullmatch(r'\d{5,}[A-Za-z]*',na=False)).to_numpy(bool)]
    d['disposition']=np.select(reasons,['cross_sheet_repeat','partial_final_date','non_UK','cancelled_invoice','nonpositive_quantity','nonpositive_price','non_merchandise_code'],default='retained')
    s=d[d.disposition.eq('retained')].copy();s[DATE]=s.InvoiceDate.dt.normalize();s[SKU]=s.StockCode.str.upper();s['line_value_gbp']=s.Quantity*s.Price
    assert s[DATE].between(start,end).all() and s.Quantity.gt(0).all()
    rawdupes=int(d.duplicated(SOURCE_COLS).sum());retained_dupes=int(s.duplicated(SOURCE_COLS).sum())
    d.disposition.value_counts().rename_axis('disposition').reset_index(name='rows').to_csv(REPORTS/'cleaning_waterfall.csv',index=False)
    d.groupby(['source_sheet','disposition']).size().rename('rows').reset_index().to_csv(REPORTS/'cleaning_by_sheet.csv',index=False)
    pd.DataFrame({'source_column':SOURCE_COLS,'missing_count':d[SOURCE_COLS].isna().sum().to_numpy(),'missing_share':d[SOURCE_COLS].isna().mean().to_numpy()}).to_csv(REPORTS/'raw_missingness.csv',index=False)
    sheet_info=pd.DataFrame([{'sheet':z.source_sheet.iloc[0],'rows':len(z),'first_timestamp':z.InvoiceDate.min(),'last_timestamp':z.InvoiceDate.max(),'exact_repeats_within_sheet':int(z.duplicated(SOURCE_COLS).sum())} for z in sheets])
    sheet_info.to_csv(REPORTS/'sheet_summary.csv',index=False)
    agg=s.groupby(DATE).agg(units=('Quantity','sum'),transaction_lines=('Quantity','size'),invoices=('Invoice','nunique'),sales_value_gbp=('line_value_gbp','sum')).reindex(dates,fill_value=0).rename_axis(DATE).reset_index()
    agg['sales_value_gbp']=agg.sales_value_gbp.round(2)
    agg['day_of_week']=agg.date.dt.day_name();agg['has_observed_sales']=agg.units.gt(0).astype(int)
    agg['split']=np.select([agg.date.lt(earliest_val),agg.date.lt(test_start)],['initial_training','rolling_validation'],default='test')
    agg.to_csv(DATA/'daily_uk_merchandise_sales.csv',index=False,date_format='%Y-%m-%d')
    # Every observed daily SKU count; complete calendar including no-record days is provided for selected products.
    all_sku=s.groupby([DATE,SKU]).Quantity.sum().rename(Y).reset_index().sort_values([DATE,SKU])
    all_sku.to_csv(DATA/'daily_all_observed_skus.csv.gz',index=False,compression={'method':'gzip','mtime':0},date_format='%Y-%m-%d')
    initial=s[s.date.lt(earliest_val)]
    catalog=initial.groupby(SKU).agg(initial_units=('Quantity','sum'),selling_days=(DATE,'nunique'),last_sale=(DATE,'max')).reset_index()
    catalog['eligible']=catalog.selling_days.ge(60)&catalog.last_sale.ge(earliest_val-pd.Timedelta(days=28))
    catalog=catalog.sort_values(['initial_units',SKU],ascending=[False,True])
    selected=catalog[catalog.eligible].head(N_SKU)[SKU].tolist();assert len(selected)==N_SKU
    # Label product using most frequent initial-training nonmissing description (alphabetic tie).
    desc=initial[initial[SKU].isin(selected)&initial.Description.notna()].groupby([SKU,'Description']).size().rename('n').reset_index().sort_values([SKU,'n','Description'],ascending=[True,False,True]).drop_duplicates(SKU)
    cat=catalog[catalog[SKU].isin(selected)].merge(desc[[SKU,'Description']],on=SKU,how='left').rename(columns={'Description':'product_name'})
    cat['rank']=np.arange(1,len(cat)+1);cat.to_csv(DATA/'selected_products.csv',index=False)
    catalog.assign(selected=catalog[SKU].isin(selected)).to_csv(REPORTS/'initial_training_product_selection.csv',index=False)
    ix=pd.MultiIndex.from_product([dates,selected],names=[DATE,SKU])
    panel=all_sku.set_index([DATE,SKU])[Y].reindex(ix,fill_value=0).reset_index()
    panel=panel.merge(cat[[SKU,'product_name']],on=SKU,how='left',validate='many_to_one')
    panel['split']=np.select([panel.date.lt(earliest_val),panel.date.lt(test_start)],['initial_training','rolling_validation'],default='test')
    panel.to_csv(DATA/'daily_selected_sku_sales.csv',index=False,date_format='%Y-%m-%d')
    periods=[]
    for f in range(N_FOLDS+1):
        begin=earliest_val+pd.Timedelta(days=f*HORIZON);finish=begin+pd.Timedelta(days=HORIZON-1)
        periods.append({'stage':'validation' if f<N_FOLDS else 'test','fold':f+1,'history_start':start,'history_end':begin-pd.Timedelta(days=1),'forecast_start':begin,'forecast_end':finish,'history_days':int((begin-start).days),'horizon_days':HORIZON})
    pd.DataFrame(periods).to_csv(REPORTS/'forecast_origins.csv',index=False,date_format='%Y-%m-%d')
    # Sensitivity, exact same source rows may represent indistinguishable purchases; keep intra-sheet occurrences by default.
    unique=s.drop_duplicates(SOURCE_COLS)
    pd.DataFrame([{'variant':'primary_keep_intra_sheet_repeats','lines':len(s),'units':int(s.Quantity.sum())},{'variant':'drop_all_exact_repeats_sensitivity','lines':len(unique),'units':int(unique.Quantity.sum())}]).to_csv(REPORTS/'duplicate_sensitivity.csv',index=False)
    pre=agg[agg.date.lt(earliest_val)].copy();pre.groupby('day_of_week').units.agg(['count','mean','median','std','sum']).reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']).to_csv(REPORTS/'initial_training_weekday_summary.csv')
    q={'source_rows':len(d),'source_columns':len(SOURCE_COLS),'source_sheets':2,'first_timestamp':str(d.InvoiceDate.min()),'last_timestamp':str(d.InvoiceDate.max()),'source_missing_customer_id':int(d['Customer ID'].isna().sum()),'source_missing_description':int(d.Description.isna().sum()),'source_exact_duplicate_occurrences':rawdupes,
      'cross_sheet_repeat_rows_removed':int(dup_mask.sum()),'retained_exact_duplicate_occurrences':retained_dupes,'disposition':d.disposition.value_counts().to_dict(),
      'retained_sales_lines':len(s),'retained_units':int(s.Quantity.sum()),'retained_distinct_skus':int(s[SKU].nunique()),'excluded_partial_date':str(last.date()),
      'calendar_start':str(start.date()),'calendar_end':str(end.date()),'calendar_days':len(dates),'zero_observed_sales_days':int(agg.units.eq(0).sum()),
      'initial_train_days':int((earliest_val-start).days),'validation_days':N_FOLDS*HORIZON,'test_days':HORIZON,'validation_start':str(earliest_val.date()),'test_start':str(test_start.date()),
      'selected_skus':selected,'sku_panel_rows':len(panel),'source_archive_sha256':sha(ARCHIVE),'source_workbook_sha256':workbook_sha,
      'notes':'Actual UK noncancelled positive-price positive-quantity merchandise lines. Observed sales units are demand proxy; no inventory/stockout, open-hours, calendar completeness or promotion data. Numeric-leading stock code heuristic; final partial day excluded. Exact overlap repeats matched by occurrence; retain other exact repeated lines conservatively.'}
    (REPORTS/'data_quality.json').write_text(json.dumps(q,indent=2)+'\n',encoding='utf-8')
    manifest={'dataset':'Online Retail II','citation':'Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D','url':'https://archive.ics.uci.edu/dataset/502/online+retail+ii','download_url':'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip','license':'CC BY 4.0','license_url':'https://creativecommons.org/licenses/by/4.0/','source_archive':'original/online_retail_ii.zip','source_member':'online_retail_II.xlsx','source_archive_sha256':q['source_archive_sha256'],'workbook_sha256':workbook_sha,'changes':'Original archive unchanged. Matched repeated rows in overlapping worksheets, restricted UK sales and merchandise codes/positive quantities and prices, excluded terminal partial date, aggregated daily counts, made full calendar and selected 20 products using initial training only. No synthetic transactions. Zero-filled calendar cells mean no retained observed units, not verified demand or availability.'}
    (ROOT/'data/source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(q,indent=2),flush=True)
    return agg,panel,cat,pd.DataFrame(periods),q
if __name__=='__main__':prepare()
