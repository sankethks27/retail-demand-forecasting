"""Generate reproducible, publication-ready plots from the prepared data and backtests."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from .prepare import DATA,REPORTS,SKU,TOTAL
from .model import BASELINE
FIG=REPORTS/'figures'
NAVY='#152f43';TEAL='#078e88';BLUE='#4477aa';CORAL='#d66b50';GRAY='#8293a2';BG='#f5f8fa';GOLD='#d5a040'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'text.color':NAVY,'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True,'figure.facecolor':'white'})
def read(n,where=REPORTS,dates=()):
    return pd.read_csv(where/n,dtype={SKU:str},parse_dates=list(dates))
def save(fig,name):
    fig.savefig(FIG/name,dpi=150,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)
def pct(ax,axis='x'):
    from matplotlib.ticker import PercentFormatter
    (ax.xaxis if axis=='x' else ax.yaxis).set_major_formatter(PercentFormatter(1))
def dates(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=7));ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
def model_plot(ax,comp,scope):
    p=comp[comp.scope.eq(scope)].sort_values('wape',ascending=False)
    ax.barh(p.model,p.wape,color=[TEAL if s else GRAY for s in p.selected]);ax.bar_label(ax.containers[0],labels=[f'{v:.1%}' for v in p.wape],padding=5,fontsize=9)
    ax.set_xlim(0,p.wape.max()*1.23);pct(ax);ax.set_xlabel('Pooled validation WAPE (lower is better)');ax.grid(axis='y',visible=False)
def holdout(ax,ints,test,metrics,scope,code,showlegend=True):
    p=ints[(ints.scope==scope)&(ints[SKU]==code)].sort_values('date');b=test[(test.scope==scope)&(test[SKU]==code)&(test.model==BASELINE)].sort_values('date')
    ax.fill_between(p.date,p.lower_80,p.upper_80,color=TEAL,alpha=.16,label='Nominal 80% interval')
    ax.plot(p.date,p.actual,color=NAVY,lw=2,label='Actual units',marker='o',ms=2.5)
    ax.plot(p.date,p.forecast,color=TEAL,lw=2,label='Selected forecast')
    ax.plot(b.date,b.forecast,color=CORAL,lw=1.4,ls='--',label='Weekly naïve')
    ax.set_ylabel('Units / day');dates(ax)
    if showlegend:
        ax.set_ylim(top=ax.get_ylim()[1]*1.13)
        ax.legend(loc='upper center',fontsize=8,ncol=4,frameon=False)
def main():
    FIG.mkdir(exist_ok=True)
    q=json.loads((REPORTS/'data_quality.json').read_text());m=json.loads((REPORTS/'model_metrics.json').read_text())['scopes']
    a=read('daily_uk_merchandise_sales.csv',DATA,['date']);cat=read('selected_products.csv',DATA);tr=a[a.split=='initial_training']
    comp=read('validation_model_comparison.csv');fold=read('validation_fold_metrics.csv');test=read('test_forecasts.csv',dates=['date'])
    ints=read('test_forecast_intervals.csv',dates=['date']);horizon=read('test_metrics_by_horizon_week.csv');cover=read('test_interval_coverage.csv');future=read('future_28_day_forecasts.csv',dates=['date'])
    w=read('cleaning_waterfall.csv').sort_values('rows');fig,ax=plt.subplots(figsize=(10,5));ax.barh(w.disposition.str.replace('_',' '),w.rows,color=[TEAL if d=='retained' else GRAY for d in w.disposition]);ax.bar_label(ax.containers[0],labels=[f'{v:,}' for v in w.rows],padding=5);ax.set_xlim(0,w.rows.max()*1.23);ax.set_title('Transaction audit | 1,067,371 original lines');ax.set_xlabel('Mutually exclusive disposition · transaction rows');ax.grid(axis='y',visible=False);save(fig,'01_data_cleaning.png')
    fig,ax=plt.subplots(figsize=(12,4.4));ax.plot(tr.date,tr.units,color=GRAY,lw=.75,alpha=.7,label='Daily observed units');ax.plot(tr.date,tr.units.rolling(28,min_periods=28).mean(),color=TEAL,lw=2.3,label='Trailing 28-day mean');ax.set_title('Initial training | daily sales and trailing trend');ax.set_ylabel('Units sold');ax.legend(frameon=False);dates(ax);save(fig,'02_daily_sales_trend.png')
    wd=read('initial_training_weekday_summary.csv');fig,ax=plt.subplots(figsize=(10,4.5));ax.bar(wd.day_of_week.str[:3],wd['mean'],color=[TEAL if d!='Saturday' else GOLD for d in wd.day_of_week]);ax.bar_label(ax.containers[0],labels=[f'{v:,.0f}' for v in wd['mean']],padding=4);ax.set_ylim(0,wd['mean'].max()*1.2);ax.set_ylabel('Mean observed units / day');ax.set_title('Weekly seasonality | initial training only');save(fig,'03_weekday_seasonality.png')
    p=cat.sort_values('rank',ascending=False);fig,ax=plt.subplots(figsize=(11,8));lab=p[SKU]+' · '+p.product_name.str.slice(0,36);ax.barh(lab,p.initial_units,color=TEAL);ax.bar_label(ax.containers[0],labels=[f'{v:,}' for v in p.initial_units],padding=3,fontsize=8);ax.set_xlim(0,p.initial_units.max()*1.18);ax.set_title('Training-selected products | top 20 eligible by volume');ax.set_xlabel('Units sold in initial 598 days');ax.grid(axis='y',visible=False);fig.tight_layout();save(fig,'04_selected_products.png')
    o=read('forecast_origins.csv',dates=['history_start','history_end','forecast_start','forecast_end']);fig,ax=plt.subplots(figsize=(12,4.2))
    for i,r in o.iterrows():
        ax.barh(i,(r.history_end-r.history_start).days+1,left=r.history_start,height=.62,color=BLUE,label='Available history' if i==0 else None)
        ax.barh(i,28,left=r.forecast_start,height=.62,color=CORAL if r.stage=='test' else TEAL,label='Untouched test' if r.stage=='test' else ('Validation horizon' if i==0 else None))
    ax.set_yticks(range(5),['Validation 1','Validation 2','Validation 3','Validation 4','Final test']);ax.invert_yaxis();dates(ax);ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.10));ax.set_title('Expanding history, non-overlapping 28-day forecast horizons');save(fig,'05_forecast_origins.png')
    for scope,n in [('aggregate','06_aggregate_model_comparison.png'),('sku','07_sku_model_comparison.png')]:
        fig,ax=plt.subplots(figsize=(10,5.2));model_plot(ax,comp,scope);ax.set_title(('Catalog total' if scope=='aggregate' else '20-product panel')+' | model selection on validation');fig.tight_layout();save(fig,n)
    fig,axs=plt.subplots(1,2,figsize=(12,4.1))
    for ax,scope in zip(axs,['aggregate','sku']):
        f=fold[fold.scope.eq(scope)];name=m[scope]['selected_model']
        for method,color,marker in [(name,TEAL,'o'),(BASELINE,CORAL,'s')]:
            z=f[f.model.eq(method)];ax.plot(z.fold,z.wape,marker=marker,color=color,label=method)
        ax.set_xticks(range(1,5));ax.set_xlabel('Validation origin');pct(ax,'y');ax.set_title('Catalog total' if scope=='aggregate' else '20 products');ax.legend(frameon=False,fontsize=8);ax.set_ylabel('WAPE')
    fig.suptitle('Error varies across forecast origins',fontweight='bold');fig.tight_layout();save(fig,'08_validation_fold_errors.png')
    fig,ax=plt.subplots(figsize=(12,4.8));holdout(ax,ints,test,m,'aggregate',TOTAL);ax.set_title(f'Untouched test | catalog total · {m["aggregate"]["selected_model"]}');save(fig,'09_holdout_aggregate.png')
    fig,axs=plt.subplots(2,2,figsize=(13,7.5))
    for ax,(_,r) in zip(axs.flat,cat.sort_values('rank').head(4).iterrows()):
        holdout(ax,ints,test,m,'sku',r[SKU],False);ax.set_title(r[SKU]+' · '+r.product_name[:28],fontsize=10)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=9);fig.suptitle('Four highest-volume training products | held-out forecast',fontweight='bold');fig.tight_layout(rect=[0,.045,1,.96]);save(fig,'10_holdout_sku_examples.png')
    p=read('test_metrics_by_sku.csv').pivot(index=SKU,columns='model',values='wape');name=m['sku']['selected_model'];p=p.sort_values(name)
    fig,ax=plt.subplots(figsize=(10,8));yy=np.arange(len(p));ax.barh(yy-.19,p[name],height=.35,color=TEAL,label='Selected ETS');ax.barh(yy+.19,p[BASELINE],height=.35,color=CORAL,label='Weekly naïve');ax.set_yticks(yy,p.index);pct(ax);ax.set_xlabel('Test WAPE');ax.set_title('Product-level errors | all 20 eligible series');ax.legend(frameon=False);save(fig,'11_holdout_product_errors.png')
    fig,axs=plt.subplots(2,2,figsize=(11,7.5))
    for i,scope in enumerate(['aggregate','sku']):
        name=m[scope]['selected_model'];hh=horizon[horizon.scope.eq(scope)];cc=cover[cover.scope.eq(scope)]
        for method,color in [(name,TEAL),(BASELINE,CORAL)]:
            z=hh[hh.model.eq(method)];axs[i,0].plot(z.horizon_week,z.wape,marker='o',color=color,label='Selected' if method==name else 'Weekly naïve')
        axs[i,0].set_title(('Catalog total' if i==0 else '20 products')+' · WAPE');axs[i,0].legend(frameon=False)
        axs[i,1].bar(cc.horizon_week,cc.coverage,color=TEAL);axs[i,1].axhline(.8,color=CORAL,ls='--',label='Nominal 80%');axs[i,1].set_ylim(0,1.08);axs[i,1].set_title('Marginal interval coverage');axs[i,1].legend(frameon=False)
        for ax in axs[i]:pct(ax,'y');ax.set_xticks(range(1,5));ax.set_xlabel('Horizon week')
    fig.tight_layout();save(fig,'12_horizon_error_coverage.png')
    fig,axs=plt.subplots(2,1,figsize=(12,7.2));z=future[future.scope.eq('aggregate')];axs[0].fill_between(z.date,z.lower_80,z.upper_80,color=TEAL,alpha=.17,label='Nominal 80% marginal interval');axs[0].plot(z.date,z.forecast,color=TEAL,lw=2,label='Catalog forecast');axs[0].legend(frameon=False);axs[0].set_title('Catalog total · historical after-origin forecast')
    z=future[future.scope.eq('sku')].groupby('date').forecast.sum();axs[1].plot(z.index,z,color=BLUE,lw=2,marker='o',ms=3);axs[1].set_title('Sum of 20 product point forecasts (not a joint interval)')
    for ax in axs:dates(ax);ax.set_ylabel('Units / day')
    fig.suptitle('09 Dec 2011 – 05 Jan 2012 | no complete observed actuals',fontweight='bold');fig.tight_layout();save(fig,'13_historical_future_forecast.png')
    # Executive dashboard with metrics and actual holdout, not decorative UI.
    fig=plt.figure(figsize=(15,10),facecolor=BG);gs=fig.add_gridspec(4,4,height_ratios=[.63,.72,2.2,2.1],hspace=.62,wspace=.5,left=.07,right=.96,top=.94,bottom=.08)
    header=fig.add_subplot(gs[0,:]);header.axis('off');header.text(0,.83,'Retail demand forecasting',fontsize=26,weight='bold');header.text(0,.22,'ONLINE RETAIL II  /  UK merchandise  /  28-day fixed-origin backtest  /  2009–2011',fontsize=11,color=GRAY)
    for i,(label,value,sub) in enumerate([('Real sales lines','933,583','1,067,371 source rows'),('Catalog test WAPE',f'{m["aggregate"]["test_selected"]["wape"]:.1%}',f'{m["aggregate"]["test_baseline"]["wape"]:.1%} weekly naïve'),('20-product test WAPE',f'{m["sku"]["test_selected"]["wape"]:.1%}',f'{m["sku"]["test_baseline"]["wape"]:.1%} weekly naïve'),('After-origin forecast',f'{m["aggregate"]["future_28d_forecast_units"]:,.0f}','Catalog units • historical')]):
        ax=fig.add_subplot(gs[1,i]);ax.set_facecolor('white');ax.set_xticks([]);ax.set_yticks([]);[s.set_visible(False) for s in ax.spines.values()];ax.text(.04,.82,label,fontsize=10,weight='bold',transform=ax.transAxes);ax.text(.04,.32,value,fontsize=24,weight='bold',color=TEAL,transform=ax.transAxes);ax.text(.04,.06,sub,fontsize=9,color=GRAY,transform=ax.transAxes)
    ax=fig.add_subplot(gs[2,:]);holdout(ax,ints,test,m,'aggregate',TOTAL);ax.set_title('Catalog total | held-out 28 days · random forest autoregression',loc='left')
    ax=fig.add_subplot(gs[3,:2]);p=comp[comp.scope.eq('aggregate')].head(5).sort_values('wape');labels=['Random forest','Hist. boosting','4-week weekday mean','ETS weekly','Ridge'];p=comp[comp.scope.eq('aggregate')].head(5);ax.barh(labels[::-1],p.wape.to_numpy()[::-1],color=[GRAY]*4+[TEAL]);pct(ax);ax.bar_label(ax.containers[0],labels=[f'{v:.1%}' for v in p.wape.to_numpy()[::-1]],padding=4,fontsize=8);ax.set_xlim(0,.42);ax.set_title('Best catalog validation models',loc='left',fontsize=11)
    ax=fig.add_subplot(gs[3,2:]);vals=np.array([[m[s]['test_selected']['wape'],m[s]['test_baseline']['wape']] for s in ['aggregate','sku']]);x=np.arange(2);ax.bar(x-.18,vals[:,0],.36,color=TEAL,label='Selected');ax.bar(x+.18,vals[:,1],.36,color=CORAL,label='Weekly naïve');ax.set_xticks(x,['Catalog (RF)','20 products (ETS)']);pct(ax,'y');ax.set_ylim(0,1.4);ax.legend(frameon=False,fontsize=8);ax.set_title('Holdout WAPE | lower is better',loc='left',fontsize=11)
    fig.text(.07,.025,'Source: UCI Online Retail II (Chen, 2012), CC BY 4.0. Historical observed sales only; stockouts and unmet demand are unknown.',fontsize=9,color=GRAY)
    save(fig,'14_retail_demand_overview.png')
    print('Saved 14 figures.')
if __name__=='__main__':main()
