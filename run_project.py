"""Rebuild the complete historical forecasting analysis from the original workbook."""
from src.prepare import prepare,REPORTS
from src.model import fit_and_save
from src.predict import forecast_saved
from src.visualize import main as plot
def main():
    agg,panel,cat,origins,q=prepare();fit_and_save(agg,panel,origins)
    forecast_saved().to_csv(REPORTS/'saved_model_forecasts.csv',index=False,date_format='%Y-%m-%d',float_format='%.10g')
    plot();print('Complete historical project regenerated.')
if __name__=='__main__':main()
