"""Refresh the local input from its providers; not needed for reproduction from the bundled snapshot."""
from pathlib import Path
from io import StringIO
import numpy as np,pandas as pd
import json,sys
from urllib.parse import urlencode,quote
from urllib.request import urlopen,Request
root=Path(__file__).resolve().parents[1]
destination=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data'/'weekly_input.csv'
if destination.exists():raise SystemExit(f'Won’t replace {destination}. Pass a different output path.')
start=int(pd.Timestamp('2011-12-15',tz='UTC').timestamp())
end=int(pd.Timestamp('2026-01-01',tz='UTC').timestamp())
def get(url,params):
    with urlopen(Request(url+'?'+urlencode(params),headers={'User-Agent':'Mozilla/5.0'}),timeout=18) as f:
        return f.read()
def y(sym,adj=True):
    for domain in ('query1.finance.yahoo.com','query2.finance.yahoo.com'):
        try:
            r=json.loads(get(f'https://{domain}/v8/finance/chart/{quote(sym,safe="")}',{'period1':start,'period2':end,'interval':'1d'}))['chart']['result'][0]
            break
        except Exception as e: last=e
    else: raise RuntimeError(f'Could not read Yahoo history for {sym}') from last
    if r['meta']['symbol']!=sym: raise ValueError(f'Symbol mismatch: {sym}')
    t=pd.to_datetime(r['timestamp'],unit='s',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    vals=r['indicators']['adjclose'][0]['adjclose'] if adj else r['indicators']['quote'][0]['close']
    return pd.Series(vals,index=t,dtype=float)
a=pd.concat({k:y(s,k!='SP500') for k,s in [('GLD','GLD'),('GDX','GDX'),('SLV','SLV'),('SP500','^GSPC')]},axis=1).sort_index().dropna()
dxy=y('DX-Y.NYB',False)
l=[]
for year in range(2011,2026):
    url=f'https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all'
    content=get(url,{'type':'daily_treasury_real_yield_curve','field_tdr_date_value':year,'page':'','_format':'csv'}).decode('utf-8')
    l.append(pd.read_csv(StringIO(content),parse_dates=['Date']).set_index('Date')['10 YR'])
rates=pd.concat(l).sort_index()
end_day=a.groupby(a.index.to_period('W-FRI')).apply(lambda z:z.index[-1])
week=end_day.index.to_timestamp(how='end').normalize()
end_day=end_day[week<='2025-12-31']
w=a.loc[end_day.tolist()].copy()
w['Origin']=w.index
for name,v in [('DXY',dxy),('TIPS',rates)]:
    v=v.dropna().sort_index()
    if not v.index.is_unique: raise ValueError(f'Duplicate dates: {name}')
    kw={'method':'ffill','tolerance':pd.Timedelta(days=3)}
    w[name]=v.reindex(w.index,**kw)
    w[name+'_observation']=pd.Series(v.index,index=v.index).reindex(w.index,**kw)
cols=['GLD','GDX','SLV','DXY','SP500']
if w.isna().any().any():raise ValueError('An observation is missing; inspect provider coverage before analysis.')
w[cols]=w[cols].div(w[cols].iloc[0])*100
w.index=end_day.index.to_timestamp(how='end').normalize()
w.to_csv(destination,index_label='week_ending',float_format='%.12f')
