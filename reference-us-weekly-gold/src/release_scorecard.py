"""Build a compact, source-backed scorecard without pooling different evaluation designs."""
from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1]/'results'
rows=[]
def put(panel,method,h,score,n,src):
    rows.append(dict(panel=panel,method=method,horizon_weeks=h,MAE_percentage_points=float(score),evaluation_n=int(n),source_file=src))
def get(file,q):
    w=pd.read_csv(P/file).query(q)
    assert len(w)==1,(file,q,len(w))
    return w.iloc[0]
for b,title in [('six','VAR(1): six core inputs'),('WTI','VAR(1): core + WTI'),('Brent','VAR(1): core + Brent'),('both','VAR(1): core + both oils')]:
    f='oil_VAR_increment.csv'; r=get(f,f"block=={b!r}")
    put('A: market weekly',title,1,r.MAE,365,f)
    if b=='six':put('A: market weekly','Zero return',1,r.MAE-r.delta_vs_zero,365,f)
for b in ['six','WTI + four additions','Brent + four additions','both oils + four additions']:
    for c in ['AIC','BIC']:
        f='expanded_VARIMA_selected.csv';r=get(f,f"block=={b!r} and criterion=={c!r}")
        put('B: expanded weekly',f'{c} VARIMA: {b}',1,r.MAE,365,f)
for b in ['market baseline','plus CPI','plus BTC','full extension']:
    f='macro_ARX_grid.csv';r=get(f,f"block=={b!r} and p==1")
    put('B: expanded weekly',f'ARX(1): {b}',1,r.MAE,r.test_n,f)
for h in (1,4,13):
    for s,b,title in [('fixed','Zero return','Zero return'),('fixed','Fitted historical mean','Fixed mean'),
          ('expanding 4-week refit','Fitted historical mean','Expanding mean'),
          ('rolling 209-week 4-week refit','Fitted historical mean','Rolling mean'),
          ('fixed','Macro and BTC VAR(1)','Fixed full VAR(1)'),
          ('expanding 4-week refit','Macro and BTC VAR(1)','Expanding full VAR(1)')]:
        f='rollout_scores.csv';r=get(f,f"model=={b!r} and scheme=={s!r} and h=={h}")
        put('C: multi-week common origins',title,h,r.MAE,r.n,f)
    for b in ['RNN','LSTM']:
        f='neural_rollout_scores.csv';r=get(f,f"inputs=='Full with macro and BTC' and method=='Recursive' and model=={b!r} and h=={h}")
        put('C: multi-week common origins',f'Recursive full {b}',h,r.MAE,r.n,f)
    for b in ['Raw ridge','WPD ridge','WPD ridge + residual ARIMA']:
        f='wpd_scores.csv';r=get(f,f"inputs=='Market and macro' and method=={b!r} and h=={h}")
        put('C: multi-week common origins',b,h,r.MAE,r.n,f)
t=pd.DataFrame(rows)
assert not t[['panel','method','horizon_weeks']].duplicated().any()
t.to_csv(P/'release_scorecard.csv',index=False)
print(t.to_string(index=False))
