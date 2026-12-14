"""Build a fixed, documented snapshot from saved public-source responses."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
import json,sys,re
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
out=R/'data'
if (out/'macro_weekly_input.csv').exists():
    raise SystemExit('This command will not overwrite the bundled snapshot.')
raw=Path(sys.argv[1]) if len(sys.argv)>1 else R/'data'/'raw'/'macro'
raw.mkdir(parents=True,exist_ok=True)
BLS='https://www.bls.gov/bls/news-release/cpi.htm'
urls={'cpi':BLS,
      'vix':'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv',
      'btc':'https://query1.finance.yahoo.com/v8/finance/chart/BTC-USD?period1=1410912000&period2=1767225600&interval=1d',
      'cpi2014':'https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0?startyear=2013&endyear=2022',
      'cpi2023':'https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0?startyear=2023&endyear=2025'}
for y in range(2014,2026):
    urls[f'curve{y}.csv']=f'https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv'
def fetch(kv):
    k,u=kv;p=raw/k
    if not p.exists() or p.stat().st_size==0:
        with urlopen(Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=25) as f:p.write_bytes(f.read())
with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,urls.items()))
b=pd.read_csv(out/'weekly_input.csv',index_col=0,parse_dates=['Origin']).loc['2014-12-19':]
origin=pd.DatetimeIndex(b.Origin)
html=(raw/'cpi').read_text(errors='replace')
pat=r'href="(/news.release/archives/cpi_(\d{8})\.htm)"[^>]*>\s*([A-Za-z]+ \d{4}) Consumer Price Index'
found=re.findall(pat,html,re.I);assert found
release=pd.DataFrame(found,columns=['path','raw_date','month'])
release['release_date']=pd.to_datetime(release.raw_date,format='%m%d%Y')
release['month']=pd.to_datetime(release.month,format='%B %Y').dt.to_period('M')
release=release[release.month.between(pd.Period('2014-01'),pd.Period('2025-12'))].sort_values('release_date')
assert release.month.is_unique and release.release_date.is_unique
expected=pd.period_range('2014-01','2025-12',freq='M').difference(pd.PeriodIndex(['2025-10'],freq='M'))
assert release.month.reset_index(drop=True).equals(pd.Series(expected)),list(expected.difference(release.month))
assert (release.release_date.dt.to_period('M')>release.month).all()
rows=[]
for k in ['cpi2014','cpi2023']:
 j=json.loads((raw/k).read_text())['Results']['series'][0];assert j['seriesID']=='CUUR0000SA0'
 for v in j['data']:
    if v['period']!='M13':rows.append([v['year']+'-'+v['period'][1:],v['value']])
l=pd.DataFrame(rows,columns=['month','index']);l.month=pd.PeriodIndex(l.month,freq='M');assert l.month.is_unique
ix=l.set_index('month')['index'].pipe(pd.to_numeric,errors='coerce').sort_index()
yoy=(ix/ix.shift(12)-1)*100
release['CPI_yoy_percent']=release.month.map(yoy)
assert release.CPI_yoy_percent.notna().all(),release[release.CPI_yoy_percent.isna()]
release['archive_url']='https://www.bls.gov'+release.path
m=pd.merge_asof(pd.DataFrame({'Origin':origin}),release,left_on='Origin',right_on='release_date',direction='backward')
m['new_CPI_release']=m.release_date.ne(m.release_date.shift()).astype(int)
m['CPI_update_pp']=m.CPI_yoy_percent.diff()
m=m[['Origin','month','release_date','CPI_yoy_percent','new_CPI_release','CPI_update_pp']]
d=pd.DataFrame(m.to_numpy(),index=pd.DatetimeIndex(b.index),columns=m.columns)
d.index.name='week_ending'
# Treasury nominal yield curve and Cboe risk measure, using dates no later than the market origin.
t=pd.concat([pd.read_csv(raw/f'curve{y}.csv',index_col='Date',parse_dates=True) for y in range(2014,2026)]).sort_index()
assert t.index.is_unique
v=pd.read_csv(raw/'vix',index_col='DATE',parse_dates=True).CLOSE.dropna().sort_index()
j=json.loads((raw/'btc').read_text())['chart']['result'][0]
assert j['meta']['symbol']=='BTC-USD' and j['meta']['currency']=='USD'
idx=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_localize(None).normalize()
btc=pd.Series(j['indicators']['quote'][0]['close'],index=idx).dropna().sort_index()
assert btc.index.is_unique
for name,x,targ in [('TermSpread_bp',100*(t['10 Yr']-t['2 Yr']),origin),('VIX',v,origin),('BTC',btc,origin-pd.Timedelta(days=1))]:
    x=x.dropna()
    d[name]=x.reindex(targ,method='ffill',tolerance=pd.Timedelta(days=3)).to_numpy()
    d[name+'_observation']=pd.Series(x.index,index=x.index).reindex(targ,method='ffill',tolerance=pd.Timedelta(days=3)).to_numpy()
    assert d[name].notna().all()
    assert (d[name+'_observation']<=targ).all()
d.BTC=d.BTC/d.BTC.iloc[0]*100
d.to_csv(out/'macro_weekly_input.csv',float_format='%.12f')
release[['month','release_date','CPI_yoy_percent','archive_url']].to_csv(out/'cpi_release_audit.csv',index=False,float_format='%.8f')
print('BLS releases audited:',len(release),'weekly origins:',len(d))
print('Release-free weeks receive a CPI update of zero, not a new inflation observation.')
print(d.tail(6).to_string())
