from pathlib import Path
import numpy as np,pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller,coint
from scipy.optimize import minimize
P=Path(__file__).resolve().parents[1]/'results'
x=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
w=pd.read_csv(P/'source_weeks.csv',index_col=0,parse_dates=True)[['GLD','GDX','SLV']].apply(np.log)
tr=x.index<'2019'; n=tr.sum(); 
for k in ['GDX','SLV']:
 w0=w.reindex(x.index).loc[tr]
 long=sm.OLS(w0.GLD,sm.add_constant(w0[k])).fit()
 spread=w.GLD-long.params['const']-long.params[k]*w[k]
 print(k,'beta',round(long.params[k],4),'coint independent test period',round(coint(w.loc['2019':,'GLD'],w.loc['2019':,k],trend='c',autolag='BIC')[1],4),'spread mean train/test',round(spread.loc['2012':'2018'].mean(),4),round(spread.loc['2019':].mean(),4),'spread ADF test diagnostic',round(adfuller(spread.loc['2019':],autolag='BIC')[1],4))
 lag=x[['GLD',k]].shift().add_suffix('_lag')
 Y=pd.concat([x[['GLD',k]],100*spread.shift().rename('ec'),lag],axis=1).dropna()
 for k2 in ['GLD',k]:
  d=Y.loc[:'2018'];t=Y.loc['2019':]; f=sm.OLS(d[k2],sm.add_constant(d[['ec','GLD_lag',k+'_lag']])).fit(cov_type='HAC',cov_kwds={'maxlags':4})
  z=sm.OLS(t[k2],sm.add_constant(t[['ec','GLD_lag',k+'_lag']])).fit(cov_type='HAC',cov_kwds={'maxlags':4})
  print('adjust',k2,'train ec',round(f.params.ec,4),round(f.pvalues.ec,4),'test ec',round(z.params.ec,4),round(z.pvalues.ec,4),'MAE',round((t[k2]-f.predict(sm.add_constant(t[['ec','GLD_lag',k+'_lag']]))).abs().mean(),4),'zero',round(t[k2].abs().mean(),4))
# Volatility diagnostic: zero mean held fixed; one-step conditional variance.
r=x.GLD.to_numpy();q=r*r
vt=q[:n].mean()
def g(v,seq):
 om,a,b=v;h=np.zeros(len(seq));h[0]=vt
 for t in range(1,len(h)):h[t]=om+a*seq[t-1]+b*h[t-1]
 return h
v=minimize(lambda v:(np.log(g(v,q[:n]))+q[:n]/g(v,q[:n])).mean(),[.2,.1,.8],method='SLSQP',bounds=[(.00001,20),(0,1),(0,1)],constraints=[{'type':'ineq','fun':lambda v:.999-v[1]-v[2]}])
assert v.success
models={'constant':np.full(len(r),vt),'GARCH11':g(v.x,q)}
for a in [0.94,0.85]:
 p=np.full(len(r),vt)
 for t in range(1,len(p)): p[t]=a*p[t-1]+(1-a)*q[t-1]
 models['EWMA'+str(a)]=p
print('GARCH estimated',v.x)
for name,h in models.items():
 loss=np.log(h)+q/h; base=np.log(vt)+q/vt
 d=loss[n:]-base[n:];rng=np.random.default_rng(15);N=len(d);k=8
 ix=(rng.integers(0,N,(3000,int(np.ceil(N/k)),1))+np.arange(k))%N
 print(name,'QLIKE',loss[n:].mean(),'diff CI',np.quantile(d[ix.reshape(len(ix),-1)[:,:N]].mean(1),[.025,.975]))
