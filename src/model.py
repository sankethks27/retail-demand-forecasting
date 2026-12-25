"""Fixed-origin 28-day forecasting: baselines, statistical, recursive pooled ML, intervals."""
import json,warnings
import numpy as np
import pandas as pd
import joblib,sklearn,statsmodels
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from .prepare import ROOT,DATA,REPORTS,MODELS,DATE,SKU,Y,TOTAL,HORIZON,prepare,sha
BASELINE='Seasonal naive (7 days)'
CANDIDATES=['Last value',BASELINE,'Weekday mean (4 weeks)','Year-aligned naive (364 days)','ETS damped trend + weekly season','Ridge autoregression','Random forest autoregression','Histogram gradient boosting (Poisson)']
SARIMA='SARIMA (1,0,1)(0,1,1,7)'
LAGS=[1,7,14,21,28,56,364];ROLLS=[7,28,56]
NUM=['weekday','month','day_of_month','dow_sin','dow_cos','year_sin','year_cos','time_index']+[f'lag_{l}' for l in LAGS]+[f'roll_mean_{w}' for w in ROLLS]+['roll_std_7','roll_std_28','weekday_mean_4']
COLS=['series_id']+NUM
def calendar(index,start):
    d=pd.DatetimeIndex(index);w=d.dayofweek.to_numpy();a=d.dayofyear.to_numpy()
    return pd.DataFrame({'weekday':w,'month':d.month,'day_of_month':d.day,'dow_sin':np.sin(2*np.pi*w/7),'dow_cos':np.cos(2*np.pi*w/7),
      'year_sin':np.sin(2*np.pi*a/365.25),'year_cos':np.cos(2*np.pi*a/365.25),'time_index':(d-start).days},index=d)
def training_features(hist):
    frames=[];y=[]
    for n,key in enumerate(hist.columns):
        s=hist[key];x=calendar(s.index,hist.index[0]);x['series_id']=n
        for l in LAGS:x[f'lag_{l}']=s.shift(l)
        for w in ROLLS:x[f'roll_mean_{w}']=s.shift(1).rolling(w).mean()
        for w in [7,28]:x[f'roll_std_{w}']=s.shift(1).rolling(w).std(ddof=0)
        x['weekday_mean_4']=sum(s.shift(i) for i in [7,14,21,28])/4
        frames.append(x.iloc[56:][COLS]);y.extend(s.iloc[56:])
    return pd.concat(frames,ignore_index=True),np.asarray(y,dtype=float)
def features_at(arr,d,start):
    # arr columns = series, rows = all past observations and recursively generated forecasts.
    n=arr.shape[1];cal=calendar([d],start).iloc[0].to_dict();x=pd.DataFrame({k:np.repeat(v,n) for k,v in cal.items()});x['series_id']=np.arange(n)
    for l in LAGS:x[f'lag_{l}']=arr[-l] if len(arr)>=l else np.full(n,np.nan)
    for w in ROLLS:x[f'roll_mean_{w}']=arr[-w:].mean(axis=0) if len(arr)>=w else np.full(n,np.nan)
    for w in [7,28]:x[f'roll_std_{w}']=arr[-w:].std(axis=0) if len(arr)>=w else np.full(n,np.nan)
    x['weekday_mean_4']=np.mean(arr[[-7,-14,-21,-28]],axis=0) if len(arr)>=28 else np.full(n,np.nan)
    return x[COLS]
def fit_ml(name,x,y):
    if name=='Ridge autoregression':
        pre=ColumnTransformer([('series',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['series_id']),
          ('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),NUM)])
        m=Pipeline([('pre',pre),('regressor',Ridge(alpha=20))])
    elif name=='Random forest autoregression':
        pre=ColumnTransformer([('series',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['series_id']),
          ('num',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),NUM)])
        m=Pipeline([('pre',pre),('regressor',RandomForestRegressor(n_estimators=90,max_depth=10,min_samples_leaf=6,n_jobs=1,random_state=42))])
    elif name=='Histogram gradient boosting (Poisson)':
        m=HistGradientBoostingRegressor(loss='poisson',categorical_features=[0],max_iter=160,max_leaf_nodes=15,min_samples_leaf=20,learning_rate=.06,l2_regularization=.5,random_state=42)
    else:raise ValueError(name)
    m.fit(x,y);return m
class ForecastModel:
    """Persisted origin model. forecast() is deterministic, fixed-origin, never reads later actuals."""
    def __init__(self,history,name):
        self.history=history.astype(float).copy();self.name=name;self.model=None;self.stats={};self.notes=[]
        assert len(history)>=365 and history.index.is_unique and list(history.index)==list(pd.date_range(history.index[0],history.index[-1]))
        assert (history>=0).all().all()
        if name in ['Ridge autoregression','Random forest autoregression','Histogram gradient boosting (Poisson)']:
            x,y=training_features(self.history);self.model=fit_ml(name,x,y)
        elif name in ['ETS damped trend + weekly season',SARIMA]:
            for k in self.history:
                s=self.history[k].asfreq('D')
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        if name.startswith('ETS'):
                            res=ExponentialSmoothing(s,trend='add',damped_trend=True,seasonal='add',seasonal_periods=7,initialization_method='estimated').fit(optimized=True)
                        else:res=SARIMAX(s,order=(1,0,1),seasonal_order=(0,1,1,7),enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter=70)
                    msg='; '.join(sorted(set(str(w.message) for w in caught)))
                    if msg:self.notes.append({'series':str(k),'warning':msg,'fallback':False})
                    self.stats[k]=res
                except Exception as exc:
                    self.stats[k]=None;self.notes.append({'series':str(k),'warning':str(exc),'fallback':True})
    def forecast(self,days=HORIZON):
        if not 1<=days<=HORIZON:raise ValueError('Forecast horizon must be 1 through 28 days')
        idx=pd.date_range(self.history.index[-1]+pd.Timedelta(days=1),periods=days,freq='D');h=self.history.to_numpy(dtype=float)
        n=len(h);name=self.name;out=[]
        if name=='Last value':out=np.tile(h[-1],(days,1))
        elif name==BASELINE:out=np.vstack([h[n-7+j%7] for j in range(days)])
        elif name=='Weekday mean (4 weeks)':out=np.vstack([h[[n-7+j%7,n-14+j%7,n-21+j%7,n-28+j%7]].mean(axis=0) for j in range(days)])
        elif name=='Year-aligned naive (364 days)':out=np.vstack([h[n-364+j] for j in range(days)])
        elif name in ['ETS damped trend + weekly season',SARIMA]:
            fallback=np.vstack([h[[n-7+j%7,n-14+j%7,n-21+j%7,n-28+j%7]].mean(axis=0) for j in range(days)])
            for j,k in enumerate(self.history.columns):
                r=self.stats.get(k)
                try:
                    v=np.asarray(r.forecast(days),dtype=float) if r is not None else fallback[:,j]
                    if not np.isfinite(v).all():raise ValueError('Nonfinite statistical forecast')
                except Exception as exc:
                    self.notes.append({'series':str(k),'warning':f'Forecast failed: {exc}','fallback':True})
                    v=fallback[:,j]
                out.append(v)
            out=np.column_stack(out)
        else:
            past=h.copy()
            for d in idx:
                x=features_at(past,d,self.history.index[0]);p=np.asarray(self.model.predict(x),dtype=float)
                assert np.isfinite(p).all();p=np.maximum(0,p);out.append(p);past=np.vstack([past,p])
            out=np.vstack(out)
        assert np.isfinite(out).all()
        return pd.DataFrame(np.maximum(0,out),index=idx,columns=self.history.columns)
def wide_data(agg,panel):
    return {'aggregate':agg.set_index(DATE)[[Y]].rename(columns={Y:TOTAL}).sort_index().astype(float),
      'sku':panel.pivot(index=DATE,columns=SKU,values=Y).sort_index().astype(float)}
def predictions(model,actual,scope,stage,fold):
    pred=model.forecast(len(actual));assert pred.index.equals(actual.index) and list(pred.columns)==list(actual.columns)
    scale=(model.history-model.history.shift(7)).abs().mean()
    rows=[]
    for j,k in enumerate(actual.columns):
        for i,date in enumerate(actual.index):
            rows.append({'scope':scope,'stage':stage,'fold':fold,'model':model.name,'origin':model.history.index[-1],DATE:date,'horizon':i+1,SKU:k,'actual':float(actual.iloc[i,j]),'forecast':float(pred.iloc[i,j]),'mase_scale':float(scale[k])})
    return pd.DataFrame(rows)
def measures(p):
    e=p.forecast-p.actual;den=p.actual.sum();scale=p.mase_scale.where(p.mase_scale>0)
    return {'observations':len(p),'actual_units':float(den),'forecast_units':float(p.forecast.sum()),'mae':float(abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))),'wape':float(abs(e).sum()/den) if den else np.nan,
          'bias':float(e.sum()/den) if den else np.nan,'mase':float((abs(e)/scale).mean()),'smape':float(np.mean(np.divide(2*abs(e),p.actual+p.forecast,out=np.zeros(len(p)),where=(p.actual+p.forecast)>0)))}
def summarize(df,keys):
    rows=[]
    for key,g in df.groupby(keys,sort=False):
        if not isinstance(key,tuple):key=(key,)
        m=measures(g);rows.append({**dict(zip(keys,key)),**m})
    return pd.DataFrame(rows)
def add_intervals(p,cal):
    d=p.copy();d['horizon_week']=(d.horizon-1)//7+1
    d=d.merge(cal,on=[SKU,'horizon_week'],how='left',validate='many_to_one')
    assert d.residual_q10.notna().all() and d.residual_q90.notna().all()
    d['lower_80']=np.maximum(0,d.forecast+d.residual_q10);d['upper_80']=np.maximum(d.lower_80,d.forecast+d.residual_q90)
    if 'actual' in d:d['covered']=d.actual.between(d.lower_80,d.upper_80)
    return d
def intervals_from_validation(v):
    v=v.assign(horizon_week=(v.horizon-1)//7+1,residual=v.actual-v.forecast)
    return v.groupby([SKU,'horizon_week'],sort=False).residual.agg(residual_q10=lambda z:z.quantile(.1),residual_q90=lambda z:z.quantile(.9),calibration_n='size').reset_index()
def future_df(m,scope,days=HORIZON):
    p=m.forecast(days);rows=[]
    for k in p.columns:
        for h,(d,v) in enumerate(p[k].items(),1):rows.append({'scope':scope,'stage':'future_refit','model':m.name,'origin':m.history.index[-1],DATE:d,'horizon':h,SKU:k,'forecast':float(v)})
    return pd.DataFrame(rows)
def fit_and_save(agg,panel,origins):
    wide=wide_data(agg,panel);validation=[];notes=[]
    for scope,data in wide.items():
        candidates=CANDIDATES+([SARIMA] if scope=='aggregate' else [])
        for row in origins[origins.stage.eq('validation')].itertuples():
            begin=pd.Timestamp(row.forecast_start);end=pd.Timestamp(row.forecast_end)
            hist=data.loc[data.index<begin];target=data.loc[begin:end];assert len(hist)==row.history_days and len(target)==HORIZON
            for name in candidates:
                model=ForecastModel(hist,name);p=predictions(model,target,scope,'validation',row.fold);validation.append(p)
                notes.extend({'scope':scope,'stage':'validation','fold':row.fold,'model':name,**n} for n in model.notes)
            print(f'{scope}: validation fold {row.fold} complete',flush=True)
    v=pd.concat(validation,ignore_index=True)
    v.to_csv(REPORTS/'validation_forecasts.csv.gz',index=False,compression={'method':'gzip','mtime':0},date_format='%Y-%m-%d',float_format='%.10g')
    foldmetrics=summarize(v,['scope','fold','model']);foldmetrics.to_csv(REPORTS/'validation_fold_metrics.csv',index=False,float_format='%.10g')
    comp=summarize(v,['scope','model']).sort_values(['scope','wape','model']);comp['selected']=False
    for scope in wide:comp.loc[comp[comp.scope==scope].index[0],'selected']=True
    comp.to_csv(REPORTS/'validation_model_comparison.csv',index=False,float_format='%.10g')
    mts=[];alltest=[];allfuture=[];allcal=[];allinter=[];metadata={'sklearn_version':sklearn.__version__,'statsmodels_version':statsmodels.__version__,'numpy_version':np.__version__,'horizon':HORIZON,'models':{},
      'warning':'Historical fixed-origin forecasting of observed sales, not unconstrained demand, current sales or inventory. Load only trusted joblib.'};summaries={}
    row=origins[origins.stage.eq('test')].iloc[0];begin=pd.Timestamp(row.forecast_start);end=pd.Timestamp(row.forecast_end)
    for scope,data in wide.items():
        winner=comp[(comp.scope==scope)&comp.selected].iloc[0];name=winner.model
        hist=data.loc[data.index<begin];actual=data.loc[begin:end];cal=intervals_from_validation(v[(v.scope==scope)&(v.model==name)]);cal.insert(0,'scope',scope);cal.insert(1,'model',name);allcal.append(cal)
        calx=cal.drop(columns=['scope','model']);metadata['models'][scope]={}
        testp=[]
        for candidate in list(dict.fromkeys([name,BASELINE])):
            m=ForecastModel(hist,candidate);p=predictions(m,actual,scope,'test',row.fold);testp.append(p)
            notes.extend({'scope':scope,'stage':'test','fold':row.fold,'model':candidate,**n} for n in m.notes)
            if candidate==name:
                interv=add_intervals(p,calx);allinter.append(interv)
                path=MODELS/f'{scope}_holdout_forecaster.joblib';joblib.dump(m,path,compress=3)
                metadata['models'][scope]['holdout']={'artifact':path.name,'sha256':sha(path),'model':name,'history_end':str(hist.index[-1].date())}
        p=pd.concat(testp,ignore_index=True);alltest.append(p)
        m=ForecastModel(data,name);future=add_intervals(future_df(m,scope),calx);allfuture.append(future)
        notes.extend({'scope':scope,'stage':'future_refit','fold':0,'model':name,**n} for n in m.notes)
        path=MODELS/f'{scope}_future_forecaster.joblib';joblib.dump(m,path,compress=3)
        metadata['models'][scope]['future']={'artifact':path.name,'sha256':sha(path),'model':name,'history_end':str(data.index[-1].date())}
        chosen=p[p.model.eq(name)];base=p[p.model.eq(BASELINE)]
        im=allinter[-1]
        summaries[scope]={'selected_model':name,'validation_wape':float(winner.wape),'test_selected':measures(chosen),'test_baseline':measures(base),
           'validation_residual_80_interval_test_coverage':float(im.covered.mean()),'validation_residual_interval_mean_width':float((im.upper_80-im.lower_80).mean()),
           'future_28d_forecast_units':float(future.forecast.sum()),'future_28d_lower_sum':float(future.lower_80.sum()),'future_28d_upper_sum':float(future.upper_80.sum())}
        print(f'{scope}: selected {name}; test WAPE {summaries[scope]["test_selected"]["wape"]:.3f}',flush=True)
    test=pd.concat(alltest,ignore_index=True);test.to_csv(REPORTS/'test_forecasts.csv',index=False,date_format='%Y-%m-%d',float_format='%.10g')
    tm=summarize(test,['scope','model']);tm.to_csv(REPORTS/'test_model_metrics.csv',index=False,float_format='%.10g')
    sku=summarize(test[test.scope.eq('sku')],['model',SKU]);sku.to_csv(REPORTS/'test_metrics_by_sku.csv',index=False,float_format='%.10g')
    perweek=summarize(test.assign(horizon_week=(test.horizon-1)//7+1),['scope','model','horizon_week']);perweek.to_csv(REPORTS/'test_metrics_by_horizon_week.csv',index=False,float_format='%.10g')
    sel=test[(test.scope=='sku')&test.model.eq(summaries['sku']['selected_model'])].groupby(DATE)[['actual','forecast']].sum().reset_index()
    sel.to_csv(REPORTS/'test_selected_skus_daily_total.csv',index=False,date_format='%Y-%m-%d')
    cal=pd.concat(allcal);cal.to_csv(REPORTS/'validation_residual_quantiles.csv',index=False,float_format='%.12g')
    inter=pd.concat(allinter);inter.to_csv(REPORTS/'test_forecast_intervals.csv',index=False,date_format='%Y-%m-%d',float_format='%.10g')
    future=pd.concat(allfuture);future.to_csv(REPORTS/'future_28_day_forecasts.csv',index=False,date_format='%Y-%m-%d',float_format='%.10g')
    ic=inter.groupby(['scope','horizon_week']).agg(observations=('covered','size'),coverage=('covered','mean')).reset_index()
    ic.to_csv(REPORTS/'test_interval_coverage.csv',index=False,float_format='%.10g')
    # Compare all observed test days for each series; no test recalibration.
    pd.DataFrame(notes,columns=['scope','stage','fold','model','series','warning','fallback']).to_csv(REPORTS/'statistical_fit_notes.csv',index=False)
    metrics={'selection_rule':'Lowest pooled validation WAPE across four nonoverlapping expanding-window 28-day origins; alphabetical tie break; selection per scope. Test selected and predeclared weekly-seasonal naive only.',
      'horizon_days':HORIZON,'aggregate_and_panel_scope':'Aggregate includes all in-scope UK merchandise; sku scope is the 20 training-selected products only. Independent forecasts, not reconciled.',
      'accuracy_notes':'WAPE=sum absolute errors/sum actual units; MAE and RMSE daily units; MASE using per-series 7-day history differences; signed bias=sum(forecast-actual)/sum actual. Observed no-record days count as zero. No MAPE because zeros.',
      'interval_notes':'Empirical q10/q90 additive residual by SKU/aggregate and horizon week, estimated from four fixed-origin validation forecasts (28 residuals per bucket). Clipped nonnegative. Nominal 80% marginal interval only; not a guarantee or summed interval. Forecast sums of lower/upper marginal bounds are descriptive, not joint interval.',
      'scopes':summaries,'test_start':str(begin.date()),'test_end':str(end.date()),'future_start':str((end+pd.Timedelta(days=1)).date()),'future_end':str((end+pd.Timedelta(days=HORIZON)).date()),
      'limitations':'Historical observed units sold, not latent demand; no inventory, stockouts, opening calendar, promotions or current conditions. 28-day future forecast begins after last complete observed day in 2011; not a forecast for today.'}
    (REPORTS/'model_metrics.json').write_text(json.dumps(metrics,indent=2,default=lambda v:v.item())+'\n')
    (MODELS/'model_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(comp[['scope','model','wape','mae','selected']].to_string(index=False),flush=True);print(json.dumps(metrics,indent=2,default=lambda x:x.item()),flush=True)
    return comp,foldmetrics,tm,test,inter,future,metrics
def main():
    agg,panel,cat,origins,q=prepare();fit_and_save(agg,panel,origins)
if __name__=='__main__':
    from src.model import main as _main
    _main()
