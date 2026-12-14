"""Build weekly indexed oil closes from current Yahoo history or two archived daily chart JSON files."""
from pathlib import Path
import json,sys
from urllib.request import Request,urlopen
from urllib.parse import quote,urlencode
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1]
weekly=pd.read_csv(P/'data/weekly_input.csv',index_col=0,parse_dates=True); t=pd.DatetimeIndex(weekly.Origin)
f=P/'data'/'oil_weekly_input.csv'
if f.exists() and '--replace' not in sys.argv:raise SystemExit('Refusing to replace the fixed oil snapshot; use --replace explicitly.')
r=pd.DataFrame(index=weekly.index)
for i,(name,symbol) in enumerate([('WTI','CL=F'),('Brent','BZ=F')]):
    files=[p for p in sys.argv[1:] if not p.startswith('--')]
    if files:
        js=json.loads(Path(files[i]).read_text())
    else:
        a=int(pd.Timestamp('2011-12-15',tz='UTC').timestamp())
        b=int(pd.Timestamp('2026-01-01',tz='UTC').timestamp())
        for host in ('query1.finance.yahoo.com','query2.finance.yahoo.com'):
            try:
                url=f'https://{host}/v8/finance/chart/{quote(symbol,safe="")}?'+urlencode(dict(period1=a,period2=b,interval='1d'))
                with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=18) as ca: js=json.load(ca)
                if not js['chart']['result']:raise ValueError('No provider result')
                break
            except Exception as e:err=e
        else: raise RuntimeError(symbol) from err
    z=js['chart']['result'][0]
    assert z['meta']['symbol']==symbol
    idx=pd.to_datetime(z['timestamp'],unit='s',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    v=pd.Series(z['indicators']['quote'][0]['close'],index=idx,dtype=float).dropna().sort_index()
    print(name,'daily observations <=0:',v[v<=0].to_dict())
    p=v.reindex(t,method='ffill',tolerance=pd.Timedelta(days=3))
    date=pd.Series(v.index,index=v.index).reindex(t,method='ffill',tolerance=pd.Timedelta(days=3))
    assert (p>0).all() and (date.to_numpy()<=t.to_numpy()).all(), p[p.isna()|(p<=0)]
    print(name,'week close fallback count:',(date.to_numpy()!=t.to_numpy()).sum(),'normalized first close:',100.)
    r[name]=p.to_numpy()/p.iloc[0]*100
    r[name+'_observation']=date.to_numpy()
r.to_csv(f,index_label='week_ending',float_format='%.12f')
