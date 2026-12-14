"""Describe prespecified subperiods without refitting or cherry-picking horizons."""
from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1]/'results'
r=pd.read_csv(P/'rollout_predictions.csv',parse_dates=['origin','target_end'])
r=r[r.horizon.eq(13)].copy()
r['period']='crosses boundary'
r.loc[r.target_end.dt.year<2023,'period']='2019-22'
r.loc[r.origin.dt.year>=2023,'period']='2023-25'
r=r[r.period!='crosses boundary']
r['error']=(r.actual_cumulative-r.forecast_cumulative).abs()
r.groupby(['period','scheme','model']).agg(n=('error','size'),MAE=('error','mean'),actual_mean=('actual_cumulative','mean')).to_csv(P/'rollout_subperiods.csv')
