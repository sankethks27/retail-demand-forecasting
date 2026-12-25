"""Regression checks for provenance, leakage, calendar, saved forecasts and published outputs."""
import hashlib,json,unittest
from zipfile import ZipFile
import pandas as pd
import numpy as np
from src.prepare import ROOT,ARCHIVE,DATA,REPORTS,MODELS,SKU,sha
from src.model import BASELINE,CANDIDATES,SARIMA,wide_data,training_features,features_at,measures
from src.predict import load_forecaster,forecast_saved
def csv(name,where=REPORTS,dates=()):
    return pd.read_csv(where/name,dtype={SKU:str},parse_dates=list(dates))
class RetailForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=json.loads((REPORTS/'data_quality.json').read_text());cls.m=json.loads((REPORTS/'model_metrics.json').read_text())
        cls.agg=csv('daily_uk_merchandise_sales.csv',DATA,['date']);cls.panel=csv('daily_selected_sku_sales.csv',DATA,['date'])
        cls.cat=csv('selected_products.csv',DATA);cls.orig=csv('forecast_origins.csv',dates=['history_start','history_end','forecast_start','forecast_end'])
        cls.wide=wide_data(cls.agg,cls.panel);cls.v=csv('validation_forecasts.csv.gz',dates=['date','origin']);cls.t=csv('test_forecasts.csv',dates=['date','origin'])
    def test_01_real_source_and_dispositions(self):
        self.assertEqual(sha(ARCHIVE),self.q['source_archive_sha256'])
        with ZipFile(ARCHIVE) as z:
            self.assertIsNone(z.testzip());self.assertEqual(hashlib.sha256(z.read('online_retail_II.xlsx')).hexdigest(),self.q['source_workbook_sha256'])
        self.assertEqual(csv('sheet_summary.csv').rows.tolist(),[525461,541910])
        self.assertEqual(sum(self.q['disposition'].values()),1067371)
        self.assertEqual(csv('cleaning_waterfall.csv').rows.sum(),1067371)
        self.assertEqual(self.q['retained_sales_lines'],933583)
        ov=csv('overlapping_worksheets.csv')
        self.assertEqual(len(ov),9);self.assertEqual(ov.matched_removed_second_sheet.sum(),22523)
        s=csv('duplicate_sensitivity.csv');self.assertEqual(s.lines.tolist(),[933583,922006]);self.assertEqual(s.units.tolist(),[9118358,9085371])
    def test_02_daily_calendar_and_sums(self):
        a,p=self.agg,self.panel
        pd.testing.assert_index_equal(pd.DatetimeIndex(a.date,name=None),pd.date_range('2009-12-01','2011-12-08'),check_names=False)
        self.assertEqual(len(a),738);self.assertEqual(len(p),14760);self.assertEqual(a.units.sum(),9118358);self.assertEqual(a.transaction_lines.sum(),933583)
        self.assertEqual(int(a.units.eq(0).sum()),135)
        self.assertTrue(a.units.ge(0).all() and p.units.ge(0).all())
        self.assertFalse(p.duplicated(['date',SKU]).any());self.assertTrue(p.groupby(SKU).size().eq(738).all())
        allp=csv('daily_all_observed_skus.csv.gz',DATA,['date'])
        self.assertEqual(allp.stock_code.nunique(),4695)
        np.testing.assert_array_equal(allp.groupby('date').units.sum().reindex(a.date,fill_value=0),a.units)
        check=allp.set_index(['date',SKU]).units.reindex(p.set_index(['date',SKU]).index,fill_value=0)
        np.testing.assert_array_equal(check,p.units)
    def test_03_only_initial_training_used_for_sku_selection(self):
        s=csv('initial_training_product_selection.csv',dates=['last_sale'])
        ranked=s[s.eligible].sort_values(['initial_units',SKU],ascending=[False,True]).head(20)
        self.assertEqual(ranked.stock_code.tolist(), self.cat.stock_code.tolist())
        self.assertEqual(self.cat.stock_code.tolist(),self.q['selected_skus'])
        self.assertTrue(ranked.selling_days.ge(60).all() and ranked.last_sale.ge('2011-06-24').all())
        p=self.panel[self.panel.split.eq('initial_training')].groupby(SKU).units.sum()
        np.testing.assert_array_equal(p.reindex(self.cat.stock_code), self.cat.initial_units)
    def test_04_forecast_cutoffs(self):
        o=self.orig
        self.assertEqual(o.history_days.tolist(),[598,626,654,682,710])
        self.assertEqual(o.stage.tolist(),['validation']*4+['test'])
        self.assertTrue((o.forecast_start-o.history_end).dt.days.eq(1).all())
        self.assertTrue((o.forecast_end-o.forecast_start).dt.days.eq(27).all())
        self.assertEqual(o.forecast_start.iloc[-1],pd.Timestamp('2011-11-11'))
        for i in range(1,5):self.assertEqual(o.forecast_start[i],o.forecast_end[i-1]+pd.Timedelta(days=1))
        self.assertLess(self.v.date.max(),self.t.date.min())
    def test_05_lag_features_have_no_future_target(self):
        for h in self.wide.values():
            h=h.iloc[:598];x,y=training_features(h)
            for day in [120,420,597]:
                fx=features_at(h.iloc[:day].to_numpy(),h.index[day],h.index[0])
                for k in range(h.shape[1]):
                    i=k*(len(h)-56)+day-56
                    np.testing.assert_allclose(x.iloc[i].to_numpy(float),fx.iloc[k].to_numpy(float),rtol=1e-10,atol=1e-8,equal_nan=True)
                    self.assertEqual(y[i],h.iloc[day,k])
                    self.assertEqual(x.iloc[i]['lag_7'],h.iloc[day-7,k])
                    self.assertEqual(x.iloc[i]['lag_364'],h.iloc[day-364,k]) if day>=364 else self.assertTrue(np.isnan(x.iloc[i]['lag_364']))
    def test_06_validation_predictions_and_selection(self):
        v=self.v
        self.assertEqual(len(v[v.scope.eq('aggregate')]),4*28*len(CANDIDATES+[SARIMA]))
        self.assertEqual(len(v[v.scope.eq('sku')]),4*28*20*len(CANDIDATES))
        self.assertTrue(v.forecast.ge(0).all() and np.isfinite(v.forecast).all())
        self.assertFalse(v.duplicated(['scope','model','fold','date',SKU]).any())
        c=csv('validation_model_comparison.csv')
        for scope in self.wide:
            g=c[c.scope.eq(scope)]
            self.assertEqual(g.selected.sum(),1)
            self.assertAlmostEqual(g[g.selected].wape.iat[0],g.wape.min(),places=9)
            self.assertEqual(g[g.selected].model.iat[0],self.m['scopes'][scope]['selected_model'])
            for (_,model), p in v[v.scope.eq(scope)].groupby(['scope','model']):
                actual=self.wide[scope].stack().reindex(pd.MultiIndex.from_frame(p[['date',SKU]])).to_numpy()
                np.testing.assert_array_equal(p.actual,actual)
                self.assertAlmostEqual(measures(p)['wape'],g[g.model.eq(model)].wape.iat[0],places=8)
    def test_07_holdout_metrics_and_saved_models(self):
        for scope in self.wide:
            meta=self.m['scopes'][scope];chosen=meta['selected_model']
            p=self.t[self.t.scope.eq(scope)]
            self.assertEqual(set(p.model),{chosen,BASELINE})
            for label,k in [(chosen,'test_selected'),(BASELINE,'test_baseline')]:
                s=p[p.model.eq(label)]
                actual=self.wide[scope].stack().reindex(pd.MultiIndex.from_frame(s[['date',SKU]])).to_numpy()
                np.testing.assert_array_equal(s.actual,actual)
                self.assertAlmostEqual(measures(s)['wape'],meta[k]['wape'],places=8)
            model,info=load_forecaster(scope,'holdout')
            self.assertEqual(info['history_end'],'2011-11-10')
            pred=model.forecast()
            target=p[p.model.eq(chosen)].pivot(index='date',columns=SKU,values='forecast')
            pd.testing.assert_index_equal(pred.index.rename('date'),target.index,check_names=False)
            np.testing.assert_allclose(pred[target.columns],target,rtol=1e-7,atol=1e-6)
    def test_08_intervals_validation_only(self):
        c=csv('validation_residual_quantiles.csv');self.assertTrue(c.calibration_n.eq(28).all())
        v=self.v.assign(horizon_week=(self.v.horizon-1)//7+1);v['residual']=v.actual-v.forecast
        for row in c.itertuples():
            p=v[(v.scope==row.scope)&(v.model==row.model)&(v.stock_code==row.stock_code)&(v.horizon_week==row.horizon_week)]
            self.assertEqual(len(p),28);np.testing.assert_allclose([row.residual_q10,row.residual_q90],p.residual.quantile([.1,.9]),rtol=1e-6,atol=1e-5)
        p=csv('test_forecast_intervals.csv')
        self.assertTrue(p.lower_80.ge(0).all() and p.upper_80.ge(p.lower_80).all())
        for scope,g in p.groupby('scope'):
            np.testing.assert_array_equal(g.actual.between(g.lower_80,g.upper_80),g.covered)
            self.assertAlmostEqual(g.covered.mean(),self.m['scopes'][scope]['validation_residual_80_interval_test_coverage'])
    def test_09_future_refit_saved_forecasts(self):
        s=forecast_saved();f=csv('future_28_day_forecasts.csv',dates=['date']);replay=csv('saved_model_forecasts.csv',dates=['date'])
        self.assertEqual(len(s),588);self.assertNotIn('actual',s.columns)
        self.assertEqual(s.date.min(),pd.Timestamp('2011-12-09'));self.assertEqual(s.date.max(),pd.Timestamp('2012-01-05'))
        for scope in self.wide:
            _,info=load_forecaster(scope,'future');self.assertEqual(info['history_end'],'2011-12-08')
        for other in [f,replay]:
            cols=['scope','date',SKU];a=s.sort_values(cols);b=other.sort_values(cols)
            np.testing.assert_allclose(a[['forecast','lower_80','upper_80']].to_numpy(),b[['forecast','lower_80','upper_80']].to_numpy(),rtol=1e-7,atol=1e-6)
        self.assertEqual(len(forecast_saved('sku',7,'84077')),7)
        with self.assertRaises(ValueError):forecast_saved('aggregate',29)
        with self.assertRaises(ValueError):forecast_saved('sku',7,'NOT_IN_PANEL')
    def test_10_notebook_and_report_integrity(self):
        n=json.loads((ROOT/'notebooks/Retail_Demand_Forecasting.ipynb').read_text());code=[c for c in n['cells'] if c['cell_type']=='code']
        self.assertEqual(len(code),11)
        self.assertTrue(all(c['execution_count'] is not None for c in code))
        outputs=[o for c in code for o in c['outputs']]
        self.assertTrue(all(o['output_type']!='error' for o in outputs))
        self.assertTrue(any('Notebook reconciliation checks: PASS' in ''.join(o.get('text','')) for o in outputs))
        self.assertEqual(sum('image/png' in o.get('data',{}) for o in outputs),14)
        self.assertEqual(len(list((REPORTS/'figures').glob('*.png'))),14)
        self.assertGreater((REPORTS/'Retail_Demand_Forecasting.html').stat().st_size,100000)
if __name__=='__main__':unittest.main()
