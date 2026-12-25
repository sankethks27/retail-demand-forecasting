"""Produce offline forecasts after the last complete observed date (December 2011)."""
import argparse,json
from pathlib import Path
import pandas as pd
import sklearn,statsmodels,joblib
from .prepare import DATA,REPORTS,MODELS,SKU,sha
from .model import future_df,add_intervals
def load_forecaster(scope,mode='future'):
    meta=json.loads((MODELS/'model_metadata.json').read_text())
    if sklearn.__version__!=meta['sklearn_version'] or statsmodels.__version__!=meta['statsmodels_version']:
        raise ValueError('Use the pinned scikit-learn and statsmodels versions.')
    item=meta['models'][scope][mode];p=MODELS/item['artifact']
    if sha(p)!=item['sha256']:raise ValueError('Artifact checksum mismatch; do not load untrusted joblib.')
    model=joblib.load(p)
    if model.name!=item['model'] or str(model.history.index[-1].date())!=item['history_end']:raise ValueError('Model metadata mismatch.')
    return model,item
def forecast_saved(scope='both',days=28,stock_code=None):
    if scope not in ['aggregate','sku','both']:raise ValueError('Invalid scope')
    if stock_code is not None and scope!='sku':raise ValueError('Stock code requires sku scope')
    cal=pd.read_csv(REPORTS/'validation_residual_quantiles.csv',dtype={SKU:str})
    cat=pd.read_csv(DATA/'selected_products.csv',dtype={SKU:str})
    out=[]
    for name in ['aggregate','sku'] if scope=='both' else [scope]:
        model,_=load_forecaster(name)
        p=future_df(model,name,days)
        c=cal[cal.scope.eq(name)].drop(columns=['scope','model'])
        p=add_intervals(p,c)
        if name=='sku':
            p=p.merge(cat[[SKU,'product_name']],on=SKU,how='left',validate='many_to_one')
            if stock_code is not None:
                p=p[p[SKU].eq(str(stock_code).upper())]
                if p.empty:raise ValueError('Stock code not among the 20 selected products')
        else:p['product_name']='All in-scope UK merchandise'
        out.append(p)
    return pd.concat(out,ignore_index=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scope',choices=['aggregate','sku','both'],default='both');p.add_argument('--days',type=int,default=28)
    p.add_argument('--stock-code');p.add_argument('--output',type=Path,default=REPORTS/'saved_model_forecasts.csv')
    args=p.parse_args();out=forecast_saved(args.scope,args.days,args.stock_code);args.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False,date_format='%Y-%m-%d',float_format='%.10g')
    print('Historical after-origin forecasts of observed units, not present-day forecast or inventory order advice.')
    print(out[['scope','date',SKU,'product_name','forecast','lower_80','upper_80']].head(12).round(2).to_string(index=False))
    print(f'Saved {len(out)} forecast rows to {args.output}')
if __name__=='__main__':main()
