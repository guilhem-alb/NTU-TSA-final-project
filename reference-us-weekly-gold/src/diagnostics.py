from pathlib import Path
import json, warnings, sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lfilter
from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf,coint
from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
from statsmodels.tsa.api import VAR
from statsmodels.stats.multitest import multipletests
from statsmodels.api import OLS,add_constant
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf,plot_pacf
warnings.filterwarnings('ignore',category=UserWarning)
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'results'
P.mkdir(exist_ok=True)
CORE=['GLD','GDX','SLV','DXY','TIPS','SP500']
C=CORE+['WTI','Brent']
W=pd.read_csv(ROOT/'data'/'weekly_input.csv',index_col=0,parse_dates=True)
OIL=pd.read_csv(ROOT/'data'/'oil_weekly_input.csv',index_col=0,parse_dates=True)
assert OIL.index.equals(W.index)
W=W.join(OIL)
assert W.index.is_unique and W.index.is_monotonic_increasing
assert (W.index.dayofweek==4).all()
for k in ['DXY','TIPS','WTI','Brent']:
 assert (pd.to_datetime(W[k+'_observation'])<=pd.to_datetime(W.Origin)).all()
W.to_csv(P/'source_weeks.csv')

L=W[C].copy()
L[[k for k in C if k!='TIPS']]=np.log(L[[k for k in C if k!='TIPS']])
X=L.diff().mul(100).loc['2012':'2025']
assert not X.isna().any().any() and (X.index.to_series().diff().dropna().dt.days==7).all()
Train=X.loc[:'2018']; Test=X.loc['2019':]; n=len(Train)
rawlevel=W.loc[Train.index,C]; trainlevel=L.loc[Train.index,C]
station=[]
for k in C:
 for mode,yy in [('level',rawlevel[k]),('log level' if k!='TIPS' else 'level rate',trainlevel[k]),('change',Train[k])]:
  reg='c' if mode=='change' else 'ct'
  ap=adfuller(yy,regression=reg,autolag='BIC')[1]
  kp=kpss(yy,regression=reg,nlags='auto')[1]
  station.append([k,mode,reg,ap,kp])
st=pd.DataFrame(station,columns=['variable','transform','deterministic','ADF_p','KPSS_p'])
st.to_csv(P/'stationarity.csv',index=False)
print(st.round(5).to_string(index=False))
print('Engle-Granger GLD/GDX or SLV (train, intercept)',{k:round(coint(trainlevel.GLD,trainlevel[k],trend='c',autolag='BIC')[1],4) for k in ['GDX','SLV']})
print('level ACF at 1,2,4,52',acf(trainlevel.GLD,nlags=52)[[1,2,4,52]])
yy=Train.GLD
print('return ACF at 1..5,52',acf(yy,nlags=52)[[1,2,3,4,5,52]])
print('return PACF at 1..5,52',pacf(yy,nlags=52,method='ywm')[[1,2,3,4,5,52]])
print('return Ljung-Box',acorr_ljungbox(yy,lags=[10,20,52],return_df=True).to_dict())
print('squared returns Ljung-Box',acorr_ljungbox(yy**2,lags=[10,20],return_df=True).to_dict(), 'ARCH(5) p',het_arch(yy,nlags=5)[1])
# Same conditional likelihood, same discarded first 55 observations for all comparisons.
Y=X.GLD.to_numpy();burn=55
def scalar_model(p,q,P,Q,mean):
 def err(v,x):
  lead=int(mean)
  c=v[0] if mean else 0.0
  phis=v[lead:lead+p]; th=v[lead+p:lead+p+q]; sp=v[lead+p+q:lead+p+q+P]; sq=v[lead+p+q+P:]
  ar_s=np.r_[1.,np.zeros(51),-sp] if P else [1]
  ma_s=np.r_[1.,np.zeros(51),sq] if Q else [1]
  return lfilter(np.convolve(np.r_[1,-phis],ar_s),np.convolve(np.r_[1,th],ma_s),x-c)
 nn=p+q+P+Q; init=np.r_[([np.mean(Y[:n])] if mean else []),np.zeros(nn)]
 if len(init):
  opt=least_squares(lambda v:err(v,Y[:n])[burn:],init,
      bounds=(np.r_[([-np.inf] if mean else []),np.repeat(-.97,nn)],np.r_[([np.inf] if mean else []),np.repeat(.97,nn)]))
  if not opt.success:return None
  v=opt.x
  # Root screen for the non-seasonal AR and MA factors.
  j=int(mean)
  for a in [np.r_[1.,-v[j:j+p]],np.r_[1.,v[j+p:j+p+q]]]:
   roots=np.polynomial.polynomial.polyroots(a)
   if np.any(abs(roots)<=1.001):return None
 else:v=init
 e=err(v,Y)
 et=e[burn:n];N=len(et);k=len(v)+1
 neg2ll=N*(np.log(2*np.pi)+1+np.log(np.mean(et**2)))
 return [p,q,P,Q,int(mean),neg2ll+2*k,neg2ll+np.log(N)*k,acorr_ljungbox(et,lags=[20],model_df=p+q+P+Q,return_df=True).lb_pvalue.iloc[0],np.mean(abs(e[n:]))],Y-e,e
models=[];store={}
for p,q,P0,Q0 in [(p,q,0,0) for p in range(3) for q in range(3)]+[(p,q,P0,Q0) for p,q in [(0,0),(1,0),(0,1)] for P0,Q0 in [(1,0),(0,1)]]:
 for m in [False,True]:
  a=scalar_model(p,q,P0,Q0,m)
  if a:
   r,yhat,e=a;models.append(r);store[tuple(r[:5])]=(yhat,e)
u=pd.DataFrame(models,columns=['p','q','P','Q','drift','AIC','BIC','resid_LB20_p','MAE']);u.to_csv(P/'univariate_models.csv',index=False)
print('Univariate conditional likelihood N=',n-burn, 'best AIC:')
print(u.nsmallest(8,'AIC').round(4).to_string(index=False))
print('best BIC:');print(u.nsmallest(8,'BIC').round(4).to_string(index=False))
print('best seasonal:');print(u[u.P+u.Q>0].nsmallest(2,'BIC').round(4).to_string(index=False))
# Apply the same univariate identification grid to every input series (diagnostic, not a new target).
picked=[]
for name in C:
 Y=X[name].to_numpy()
 rr=[]
 for pp,qq,Ps,Qs in [(p,q,0,0) for p in range(3) for q in range(3)]+[(p,q,PS,QS) for p,q in [(0,0),(1,0),(0,1)] for PS,QS in [(1,0),(0,1)]]:
  for drift in [False,True]:
   z=scalar_model(pp,qq,Ps,Qs,drift)
   if z:rr.append(z[0])
 ff=pd.DataFrame(rr,columns=u.columns)
 for crit in ['AIC','BIC']:
  z=ff.loc[ff[crit].idxmin()].to_dict()
  picked.append(dict(series=name,criterion=crit,**z))
  sea=ff[(ff.P+ff.Q)>0][crit].min()
  picked[-1]['best_seasonal_minus_unrestricted']=sea-z[crit]
pd.DataFrame(picked).to_csv(P/'all_series_univariate_orders.csv',index=False)
Y=X.GLD.to_numpy()
# Lag matrix: same-period + signed lag; full VAR controls include other lagged variables.
out=[]; vtests=[];lagr=[]
for label,block in [('miners',['GLD','GDX']),('metals',['GLD','GDX','SLV']),('macro',['GLD','DXY','TIPS']),('all',CORE),('plus_wti',CORE+['WTI']),('plus_brent',CORE+['Brent']),('plus_both',C)]:
 T=Train[block];s=VAR(T).select_order(6)
 print('VAR',label,'selected AIC,BIC',s.aic,s.bic)
 for p in sorted({max(1,s.aic),max(1,s.bic)}):
  var=VAR(T).fit(p);v=var.is_stable()
  print(p,'system portmanteau p',var.test_whiteness(nlags=12,adjusted=True).pvalue)
  assert v
  Z=X[block].to_numpy();pp=np.array([var.intercept+sum(A@Z[t-i-1] for i,A in enumerate(var.coefs)) for t in range(n,len(X))])[:,0]
  diff=abs(pp-Test.GLD.to_numpy())-abs(Test.GLD.to_numpy())
  r=np.random.default_rng(9);N=len(diff);k=8;ii=(r.integers(0,N,(2000,int(np.ceil(N/k)),1))+np.arange(k))%N
  ci=np.quantile(diff[ii.reshape(len(ii),-1)[:,:N]].mean(1),[.025,.975])
  out.append([label,p,s.aic,s.bic,var.aic,var.bic,var.test_whiteness(nlags=12,adjusted=True).pvalue,np.abs(pp-Test.GLD.to_numpy()).mean(),*ci])
  for period,D in [('train',T),('test',Test[block])]:
   design=pd.concat([D.shift(i).add_suffix('_'+str(i)) for i in range(1,p+1)],axis=1)
   data=pd.concat([D.GLD.rename('GLD_now'),design],axis=1).dropna()
   m=OLS(data.GLD_now,add_constant(data.drop(columns='GLD_now'))).fit(cov_type='HAC',cov_kwds={'maxlags':4})
   names=[k+'_'+str(i) for k in block[1:] for i in range(1,p+1)]
   for varname in block[1:]:
    vv=m.wald_test(','.join(varname+'_'+str(i)+'=0' for i in range(1,p+1)),scalar=True).pvalue
    b=m.params[varname+'_1'];lo,hi=m.conf_int().loc[varname+'_1']
    vtests.append([label,p,period,varname,float(vv),b,lo,hi])
v=pd.DataFrame(vtests,columns=['model','p','span','variable','joint_hac_p','lag1_coef','lo','hi'])
v['BH_q']=v.groupby(['model','p','span']).joint_hac_p.transform(lambda p:multipletests(p,method='fdr_bh')[1])
print(v[v.model.eq('all')].round(4).to_string(index=False))
v.to_csv(P/'VAR_hac.csv',index=False)
ma=pd.DataFrame(out,columns=['block','p','minAIC_lag','minBIC_lag','AIC','BIC','portmanteau_p','MAE','delta_lo','delta_hi'])
print(ma.round(4).to_string(index=False));ma.to_csv(P/'VAR_models.csv',index=False)
for k in C[1:]:
 for name,d in [('train',Train),('test',Test)]:
  for lag in range(-8,9):lagr.append((k,name,lag,d.GLD.corr(d[k].shift(lag))))
lag=pd.DataFrame(lagr,columns=['variable','span','predictor_leads_weeks','correlation'])
print(lag[lag.predictor_leads_weeks.isin([-1,0,1])].pivot(index=['variable','span'],columns='predictor_leads_weeks',values='correlation').round(4))
lag.to_csv(P/'ccf.csv',index=False)
fig,ax=plt.subplots(2,2,figsize=(11,6),layout='constrained')
ax[0,0].plot(rawlevel.index,rawlevel.GLD,color='#26465e');ax[0,0].set_title('GLD weekly adjusted-close index (first observation = 100)')
ax[0,1].plot(yy.index,yy,color='#3e7369',linewidth=.8);ax[0,1].set_title('GLD weekly log return (%)')
plot_acf(yy,lags=60,ax=ax[1,0],zero=False,alpha=.05);plot_pacf(yy,lags=60,ax=ax[1,1],zero=False,method='ywm',alpha=.05)
for a in ax[1]:a.axvline(52,color='#bc754a',linestyle='--',linewidth=.8)
fig.savefig(P/'weekly_diagnostics.png',dpi=150);plt.close(fig)
X.to_csv(P/'weekly_transforms.csv')
