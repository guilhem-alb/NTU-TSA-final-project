"""Release-aware macro/Bitcoin extension. The primary results remain unchanged."""
from pathlib import Path
import warnings
import numpy as np,pandas as pd
from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.api import VAR
from statsmodels.api import OLS,add_constant
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
R=Path(__file__).resolve().parents[1];P=R/'results'
X=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
m=pd.read_csv(R/'data'/'macro_weekly_input.csv',index_col=0,parse_dates=True)
origin=pd.to_datetime(m.Origin)
assert (pd.to_datetime(m.release_date)<=origin).all()
assert (pd.to_datetime(m.BTC_observation)<origin).all()
for k in ['VIX','TermSpread_bp']:assert (pd.to_datetime(m[k+'_observation'])<=origin).all()
delta=pd.DataFrame(index=m.index)
delta['BTC']=100*np.log(m.BTC).diff()
delta['CPI']=m.CPI_update_pp
delta['Curve']=m.TermSpread_bp.diff()
delta['VIX']=100*np.log(m.VIX).diff()
assert (m.loc[m.new_CPI_release==0,'CPI_update_pp'].dropna().abs()<1e-10).all()
A=X.join(delta,how='inner').loc['2015':].dropna()
assert len(A.loc['2019':])==365
T=A.loc[:'2018'];H=A.loc['2019':]
assert len(T)==209 and (A.index.to_series().diff().dropna().dt.days==7).all()
def ci(z,k=8,stat=lambda x:x.mean(axis=1)):
    n=len(z);rng=np.random.default_rng(407)
    ix=(rng.integers(0,n,(2500,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(stat(np.asarray(z)[ix.reshape(len(ix),-1)[:,:n]]),[.025,.975])
stan=[]
for col,src in [('CPI','CPI_yoy_percent'),('BTC','BTC'),('VIX','VIX'),('Curve','TermSpread_bp')]:
    xx=m[src].reindex(T.index)
    if col in ('BTC','VIX'):xx=np.log(xx)
    z=T[col]
    stan.append([col,adfuller(xx,regression='ct',autolag='BIC')[1],kpss(xx,regression='ct',nlags='auto')[1],
        adfuller(z,regression='c',autolag='BIC')[1],kpss(z,regression='c',nlags='auto')[1],
        acf(z,nlags=52)[1],pacf(z,nlags=52,method='ywm')[1],acf(z,nlags=52)[52],acorr_ljungbox(z,lags=[12],return_df=True).lb_pvalue.iloc[0]])
sd=pd.DataFrame(stan,columns=['series','ADF_level_p','KPSS_level_p','ADF_changes_p','KPSS_changes_p','ACF1','PACF1','ACF52','LjungBox12_p'])
sd.to_csv(P/'macro_stationarity.csv',index=False);print(sd.round(4).to_string(index=False))
base=['GLD','GDX','SLV','DXY','TIPS','SP500','WTI']
groups={'GLD only':['GLD'],'market baseline':base,'plus CPI':base+['CPI'],
   'plus inflation and curve':base+['CPI','Curve'],'plus VIX':base+['VIX'],'plus BTC':base+['BTC'],'full extension':base+['CPI','Curve','VIX','BTC']}
tr=np.arange(len(T));cut=len(T)
y=A.GLD
Z=pd.concat([A.shift(j).add_suffix(f'_{j}') for j in range(1,5)],axis=1)
complete=Z.join(y.rename('target')).dropna()
tt=complete.loc[:'2018'];te=complete.loc['2019':]
o=[];pred=[]
for name,cols in groups.items():
    for p in range(5):
        F=[c+f'_{j}' for j in range(1,p+1) for c in cols]
        trX=add_constant(tt[F],has_constant='add');teX=add_constant(te[F],has_constant='add')
        v=OLS(tt.target,trX).fit()
        f=v.predict(teX)
        e=(f-te.target).abs();d=e-te.target.abs()
        o.append([name,p,len(tt),len(te),v.aic,v.bic,acorr_ljungbox(v.resid,lags=[12],return_df=True).lb_pvalue.iloc[0],e.mean(),d.mean(),*ci(d)])
        pred.append(pd.DataFrame({'week':te.index,'block':name,'p':p,'actual':te.target,'pred':f}))
res=pd.DataFrame(o,columns=['block','p','train_n','test_n','AIC','BIC','resid_LB12_p','MAE','delta_vs_zero','lo','hi'])
res.to_csv(P/'macro_ARX_grid.csv',index=False)
fcast=pd.concat(pred,ignore_index=True)
fcast.to_csv(P/'macro_forecasts.csv',index=False)
print('Fixed lags and within-block AIC/BIC:')
for b,a in res.groupby('block',sort=False):
    print(b,'AIC',a.loc[a.AIC.idxmin(),'p'],'BIC',a.loc[a.BIC.idxmin(),'p'])
    print(a[a.p.eq(1)].round(5).to_string(index=False))
wide=fcast[fcast.p.eq(1)].pivot(index='week',columns='block',values='pred')
eb=abs(wide['market baseline']-H.GLD)
inc=[]
for c in wide:
    d=abs(wide[c]-H.GLD)-eb
    inc.append([c,d.mean(),*ci(d)])
inc=pd.DataFrame(inc,columns=['block','delta_vs_market_baseline','lo','hi'])
inc.to_csv(P/'macro_incremental_MAE.csv',index=False);print(inc.round(5).to_string(index=False))
# Complementary compact VAR systems. Treat a zero order as a model with a mean but no lags.
rv=[]
for name,cols in {'macro':['GLD','DXY','TIPS','CPI','Curve'],'BTC':['GLD','SP500','DXY','BTC'],'risk':['GLD','GDX','SP500','VIX'],'combined':['GLD','SP500','DXY','TIPS','BTC','CPI','Curve','VIX']}.items():
    m0=VAR(T[cols]);order=m0.select_order(4);z=A[cols].to_numpy()
    for p in sorted({0,1,order.aic,order.bic}):
        v=m0.fit(p);f=np.array([v.intercept+sum(b@z[t-i-1] for i,b in enumerate(v.coefs)) for t in range(cut,len(A))])[:,0]
        rv.append([name,p,order.aic,order.bic,float(np.mean(abs(f-H.GLD))),v.test_whiteness(nlags=12,adjusted=True).pvalue])
rv=pd.DataFrame(rv,columns=['system','p','p_AIC','p_BIC','MAE','Portmanteau_p'])
rv.to_csv(P/'macro_VAR_checks.csv',index=False);print(rv.round(4).to_string(index=False))
ru=[]
for era,d in [('2015-18',T),('2019-25',H)]:
 for c in ['BTC','CPI','Curve','VIX','SP500','GDX']:
    f=d[['GLD',c]].copy();f['prior_gold']=f.GLD.shift();f['prior_x']=f[c].shift();f=f.dropna()
    yy=f.GLD
    v=OLS(yy,add_constant(f[['prior_gold','prior_x']])).fit(cov_type='HAC',cov_kwds={'maxlags':4})
    ru.append([era,c,len(f),f.GLD.corr(f[c]),f.GLD.corr(f.prior_x),v.params.prior_x,*v.conf_int().loc['prior_x']])
a0=pd.DataFrame(ru,columns=['era','variable','n','same_week_r','variable_leads_r','conditional_slope','lo','hi'])
a0.to_csv(P/'macro_correlations.csv',index=False);print(a0.round(4).to_string(index=False))
# Interpretive checks: partial same-week BTC co-movement and CPI release weeks only.
extra=[]
for name,D in [('2015-18',T),('2019-25',H)]:
    v=OLS(D.GLD,add_constant(D[['BTC','SP500','DXY','TIPS']])).fit(cov_type='HAC',cov_kwds={'maxlags':4})
    j=D[['CPI','GLD']].assign(next_GLD=D.GLD.shift(-1),release=m.new_CPI_release).query("release==1").dropna()
    mean=float(T.GLD.mean());de=(H.GLD-mean).abs()-H.GLD.abs()
    extra.append([name,D.BTC.corr(D.SP500),v.params.BTC,*v.conf_int().loc['BTC'],
       len(j),j.CPI.corr(j.GLD),j.CPI.corr(j.next_GLD),mean,float(de.mean()),*ci(de)])
ex=pd.DataFrame(extra,columns=['period','BTC_SP500_same_r','GLD_BTC_controlled_slope','slope_lo','slope_hi',
    'CPI_release_weeks','CPI_same_week_r','CPI_next_week_r','constant_train_mean','constant_delta_vs_zero','delta_lo','delta_hi'])
ex.to_csv(P/'macro_interpretation.csv',index=False);print(ex.round(5).to_string(index=False))
# A second target separates return sign from size. Models use past |GLD| and optional risk inputs.
Q=pd.DataFrame({'abs_gold':abs(A.GLD),'mean4':abs(A.GLD).rolling(4).mean(),
                'mean13':abs(A.GLD).rolling(13).mean(),'log_VIX':np.log(m.VIX),
                'abs_BTC':abs(A.BTC),'abs_Curve':abs(A.Curve),'abs_CPI':abs(A.CPI)})
F=Q.shift().join(abs(A.GLD).rename('y')).dropna()
train=F.loc[:'2018'];test=F.loc['2019':];assert len(test)==365
u=[]
err0=abs(test.mean13-test.y)
for name,cc in [('trailing 13-week mean',[]),('gold history',['abs_gold','mean4','mean13']),
      ('gold plus VIX',['abs_gold','mean4','mean13','log_VIX']),
      ('gold plus Bitcoin',['abs_gold','mean4','mean13','abs_BTC']),
      ('gold plus macro/risk/Bitcoin',['abs_gold','mean4','mean13','log_VIX','abs_BTC','abs_Curve','abs_CPI'])]:
    if not cc:p=test.mean13
    else:p=OLS(train.y,add_constant(train[cc],has_constant='add')).fit().predict(add_constant(test[cc],has_constant='add')).clip(lower=0)
    e=abs(p-test.y);d=e-err0
    u.append([name,e.mean(),d.mean(),*ci(d)])
vol=pd.DataFrame(u,columns=['block','MAE','delta_vs_mean13','lo','hi'])
vol.to_csv(P/'macro_forecast_magnitude.csv',index=False);print(vol.round(5).to_string(index=False))
fig,axs=plt.subplots(2,1,figsize=(10.2,7),layout='constrained')
for c,label,color in [('BTC','Bitcoin','#c17937'),('VIX','VIX','#467d72'),('SP500','S&P 500','#48749a'),('DXY','Dollar index','#885f84')]:
    axs[0].plot(A.GLD.rolling(52).corr(A[c]),label=label,color=color,linewidth=1.2)
axs[0].legend(frameon=False,ncol=4);axs[0].axhline(0,color='#333333',linewidth=.65)
axs[0].set(ylabel='Pearson r',title='Trailing 52-week same-week correlation with GLD')
d=res[res.p.eq(1) & res.block.isin(['market baseline','plus inflation and curve','plus VIX','plus BTC','full extension'])].copy()
axs[1].barh(d.block,d.MAE,color='#66879d')
axs[1].axvline(H.GLD.abs().mean(),linestyle='--',color='#a85127',label='Zero return')
a=d.MAE.min();b=d.MAE.max();axs[1].set_xlim(min(a,H.GLD.abs().mean())-.015,b+.02)
axs[1].legend(frameon=False,loc='lower right')
axs[1].set(xlabel='Mean absolute error (return percentage points)',title='One-week forecast, same 365 test weeks; horizontal axis zoomed')
fig.savefig(P/'macro_btc_comparison.png',dpi=160)
