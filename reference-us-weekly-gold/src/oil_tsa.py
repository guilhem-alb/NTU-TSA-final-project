"""Matched-date, classical TSA check of incremental oil information."""
from pathlib import Path
import numpy as np,pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import acf,pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.api import OLS,add_constant
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
P=Path(__file__).resolve().parents[1]/'results'
X=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
raw=pd.read_csv(P/'source_weeks.csv',index_col=0,parse_dates=True).reindex(X.index)
train=X.loc[:'2018'];test=X.loc['2019':]
core=['GLD','GDX','SLV','DXY','TIPS','SP500']
rows=[]
fig,ax=plt.subplots(2,4,figsize=(12,5.8),sharey=True,layout='constrained')
for c,a in zip(X,ax.flat):
    v=raw[c].loc[train.index];v=v if c=='TIPS' else np.log(v)
    q=train[c]
    u=acf(q,nlags=52);p=pacf(q,nlags=52,method='ywm')
    lb=acorr_ljungbox(q,lags=[20],return_df=True).lb_pvalue.iloc[0]
    lb2=acorr_ljungbox(q**2,lags=[20],return_df=True).lb_pvalue.iloc[0]
    rows.append([c,acf(v,nlags=1)[1],u[1],p[1],u[52],lb,lb2])
    plot_acf(q,zero=False,lags=55,ax=a,alpha=.05,title=c)
    a.axvline(52,ls='--',color='#af6943',lw=.8)
fig.suptitle('Training-only ACF of stationary weekly series')
fig.savefig(P/'weekly_all_acf.png',dpi=160)
c0=pd.DataFrame(rows,columns=['series','level_acf_lag1','changes_acf_lag1','changes_pacf_lag1','changes_acf_lag52','lb20','squared_lb20'])
c0.to_csv(P/'all_series_acf.csv',index=False);print(c0.round(4).to_string(index=False))
# Pure one-step point forecasts; last observed test values may enter only the subsequent week.
def run(cols):
    v=VAR(train[cols]).fit(1)
    Z=X[cols].to_numpy();pred=(Z[len(train)-1:-1]@v.coefs[0].T+v.intercept)[:,0]
    return v,pred
e0=test.GLD.abs().to_numpy();v0,b0=run(core);e6=np.abs(b0-test.GLD)
def ci(z):
    z=np.asarray(z);n=len(z);k=8
    r=np.random.default_rng(98)
    j=(r.integers(0,n,(3000,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(z[j.reshape(len(j),-1)[:,:n]].mean(1),[.025,.975])
o=[]; co=[]; con=[]; forecasts=[]
for label,cc in [('six',core),('WTI',core+['WTI']),('Brent',core+['Brent']),('both',list(X))]:
    v,b=run(cc);e=np.abs(b-test.GLD)
    o.append([label,e.mean(),(e-e6).mean(),*ci(e-e6),(e-e0).mean(),*ci(e-e0),v.test_whiteness(nlags=12,adjusted=True).pvalue])
    forecasts.append(pd.DataFrame({'week':test.index,'block':label,'actual':test.GLD,'forecast':b}))
    if label not in ['WTI','Brent']:continue
    for name,D in [('train',train[cc]),('test',test[cc])]:
        y=D.GLD;delay=D.shift().add_suffix('_prev')
        d=pd.concat([y,delay],axis=1).dropna()
        f=OLS(d.GLD,add_constant(d.drop(columns='GLD'))).fit(cov_type='HAC',cov_kwds={'maxlags':4})
        p=label+'_prev';lo,hi=f.conf_int().loc[p]
        co.append([label,name,len(d),y.corr(D[label]),y.corr(D[label].shift()),y.shift().corr(D[label]),f.params[p],lo,hi,f.pvalues[p]])
        # Refit per era solely for descriptive comparison of simultaneous VAR residuals.
        vf=VAR(D).fit(1);er=vf.resid
        con.append([label,name,er.GLD.corr(er[label]),er.GLD.corr(er[label].shift()),er.GLD.shift().corr(er[label])])
aa=pd.DataFrame(o,columns=['block','MAE','delta_vs_six','lo_vs_six','hi_vs_six','delta_vs_zero','lo_vs_zero','hi_vs_zero','LB_VAR_p'])
cc=pd.DataFrame(co,columns=['oil','era','n','same_week_r','oil_leads_one_r','GLD_leads_one_r','lag_oil_beta','lo','hi','p'])
rr=pd.DataFrame(con,columns=['oil','era','innovation_same_r','innovation_oil_leads_r','innovation_GLD_leads_r'])
for v,t in [(aa,'oil_VAR_increment'),(cc,'oil_lag_checks'),(rr,'oil_innovations')]:
    v.to_csv(P/f'{t}.csv',index=False);print(v.round(4).to_string(index=False))
pd.concat(forecasts).to_csv(P/'oil_VAR_forecasts.csv',index=False)
# Residual check across all requested orders; higher p is a sensitivity, not a model tuned on test.
sensitivity=[]
for label,cc0 in [('six',core),('WTI',core+['WTI']),('Brent',core+['Brent']),('both',list(X))]:
  z=X[cc0].to_numpy(); T=len(train)
  for p in range(7):
    v=VAR(train[cc0]).fit(p)
    guess=np.array([v.intercept+sum(A@z[t-i-1] for i,A in enumerate(v.coefs)) for t in range(T,len(X))])[:,0]
    sensitivity.append([label,p,v.test_whiteness(nlags=12,adjusted=True).pvalue,float(np.mean(abs(guess-test.GLD)))])
a0=pd.DataFrame(sensitivity,columns=['block','p','portmanteau_p','MAE'])
a0.to_csv(P/'oil_VAR_residual_grid.csv',index=False)
print(a0.round(4).to_string(index=False))
# Additional conventional TSA question: is the same-week association more visible over multiweek returns?
# These are overlapping returns, not 4/13-week lead forecasts; use matched samples and 26-week bootstrap.
def cor(x,y):
    x=x-x.mean(axis=-1,keepdims=True); y=y-y.mean(axis=-1,keepdims=True)
    return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
tbl=[]
for name,D in [('train',train),('test',test)]:
 for c in ['WTI','Brent','SP500']:
  for w in [1,4,13]:
    x=D[['GLD',c]].rolling(w).sum().dropna().to_numpy()
    n=len(x);k=26;rng=np.random.default_rng(151)
    j=(rng.integers(0,n,(3000,int(np.ceil(n/k)),1))+np.arange(k))%n
    ii=j.reshape(len(j),-1)[:,:n]
    lo,hi=np.quantile(cor(x[ii,0],x[ii,1]),[.025,.975])
    tbl.append([name,c,w,n,cor(x[:,0],x[:,1]),lo,hi])
tbl=pd.DataFrame(tbl,columns=['era','variable','window_weeks','n','same_window_r','lo','hi'])
tbl.to_csv(P/'oil_horizon_correlations.csv',index=False);print(tbl.round(4).to_string(index=False))
