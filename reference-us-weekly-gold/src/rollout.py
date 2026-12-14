"""Recursive out-of-sample rollout with fixed, expanding, and 209-week rolling fits."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import lfilter
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];P=R/'results'
base=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
M=pd.read_csv(R/'data'/'macro_weekly_input.csv',index_col=0,parse_dates=True)
X=base.join(pd.DataFrame({'BTC':100*np.log(M.BTC).diff(),'CPI':M.CPI_update_pp,
    'Curve':M.TermSpread_bp.diff(),'VIX':100*np.log(M.VIX).diff()},index=M.index),how='inner').loc['2015':].dropna()
N=len(X.loc[:'2018']);H=[1,4,13];MAX=max(H);orig=np.arange(N-1,len(X)-MAX)
assert N==209 and len(orig)==353 and (X.index.to_series().diff().dropna().dt.days==7).all()
core=['GLD','GDX','SLV','DXY','TIPS','SP500']; oil=core+['WTI']
spec=[
 ('ARIMA(2,1,0)', ['GLD'],2,0),
 ('Core VAR(1)', core,1,0),
 ('Core restricted VARIMA(1,1,2)',core,1,2),
 ('Oil VAR(1)',oil,1,0),
 ('Oil restricted VARIMA(0,1,2)',oil,0,2),
 ('Macro and BTC VAR(1)',oil+['BTC','CPI','Curve','VIX'],1,0),
]
def design(x,p):
    n=len(x)
    return np.column_stack([np.ones(n-p)]+[x[p-i:n-i] for i in range(1,p+1)])
def radius(B,d,p):
    if not p:return 0.
    A=np.zeros((p*d,p*d));A[:d]=B[1:].T
    if p>1:A[d:,:-d]=np.eye((p-1)*d)
    return max(abs(np.linalg.eigvals(A)))
def train(y,p,q,undrift=False):
    d=y.shape[1];mu=np.zeros(d) if undrift else y.mean(0);sd=y.std(0)
    x=(y-mu)/sd;Y=x[p:];Z=design(x,p)
    if undrift:Z[:,0]=0. # Keep the original no-drift univariate AR selection.
    trim=slice(12-p,None)
    def make(a,keep=False):
        if len(a) and np.any(abs(np.polynomial.polynomial.polyroots(np.r_[1.,a]))<=1.001):return 1e6
        y=lfilter([1],np.r_[1.,a],Y,axis=0);z=lfilter([1],np.r_[1.,a],Z,axis=0)
        b=np.linalg.lstsq(z[trim],y[trim],rcond=None)[0]
        r=radius(b,d,p)
        if r>=.999:return 1e6
        e=y[trim]-z[trim]@b
        sign,val=np.linalg.slogdet(e.T@e/len(e))
        if sign<=0:return 1e6
        return (b,r) if keep else val
    if q:
        starts=[np.array([0.,0.]),np.array([-.25,0.]),np.array([.25,0.]),np.array([0.,-.25]),np.array([0.,.25])]
        rr=[minimize(make,a,method='Powell',bounds=[(-.94,.94)]*q,options={'maxiter':120}) for a in starts]
        cand=[(r.fun,r.x,True) for r in rr if r.success and r.fun<1e5]
        if not cand:cand=[(make(a),a,False) for a in starts if make(a)<1e5]
        if not cand:raise RuntimeError('No stable/invertible estimate')
        _,ma,ok=min(cand,key=lambda s:s[0])
    else:ma=np.empty(0);ok=True
    b,r=make(ma,True)
    return (mu,sd,b,ma,p),r,ok
def roll(model,past,steps):
    mu,sd,B,a,p=model; q=len(a)
    v=(past-mu)/sd
    e=lfilter([1],np.r_[1.,a],v[p:]-design(v,p)@B,axis=0)
    history=list(v[-p:]) if p else []
    errors=list(e[-q:]) if q else []
    out=[]
    for _ in range(steps):
        row=np.concatenate([np.ones(1)]+[history[-j] for j in range(1,p+1)])
        m=row@B + sum((a[j]*errors[-j-1] for j in range(q)),start=np.zeros(len(mu)))
        out.append(m*sd+mu)
        history.append(m);errors.append(np.zeros(len(mu)))
    return np.asarray(out)
# Synthetic recursion checks: VAR with AR .5, and pure MA, where all future shocks are zero.
assert np.allclose(roll((np.array([0]),np.array([1]),np.array([[0.],[.5]]),[],1),np.array([[.1],[2.]]),3).ravel(),[1,.5,.25])
assert np.allclose(roll((np.array([0]),np.array([1]),np.array([[0.]]),[.5],0),np.array([[0.],[2.]]),3).ravel(),[1,0,0])
rows=[];fitlog=[]
def record(scheme,label,k,t,point,cut):
    for h in H:
        target=X.GLD.iloc[t+1:t+1+h].sum()
        rows.append([scheme,label,X.index[t],X.index[t+h],h,target,point[:h].sum(),X.index[cut],k])
for scheme in ['fixed','expanding 4-week refit','rolling 209-week 4-week refit']:
    for j,t in enumerate(orig):
        if j==0 or (scheme!='fixed' and j%4==0):
            cutoff=t;start=(t+1-N) if scheme.startswith('rolling') else 0
            drift=X.GLD.iloc[start:cutoff+1].mean()
        record(scheme,'Zero return',t, t,np.zeros(MAX),t)
        record(scheme,'Fitted historical mean',start,t,np.repeat(drift,MAX),cutoff)
    for label,cols,p,q in spec:
        z=X[cols].to_numpy()
        for j,t in enumerate(orig):
            if j==0 or (scheme!='fixed' and j%4==0):
                cutoff=t;start=(t+1-N) if scheme.startswith('rolling') else 0
                model,ar,ok=train(z[start:cutoff+1],p,q,undrift=label.startswith('ARIMA'))
                fitlog.append([scheme,label,X.index[start],X.index[cutoff],ar,ok,*np.r_[model[3],np.full(2-q,np.nan)]])
            assert cutoff<=t
            r=roll(model,z[start:t+1],MAX)[:,0] # The function receives a prefix, never future rows.
            record(scheme,label,start,t,r,cutoff)
f=pd.DataFrame(rows,columns=['scheme','model','origin','target_end','horizon','actual_cumulative','forecast_cumulative','fit_end','train_start_index'])
f.to_csv(P/'rollout_predictions.csv',index=False)
pd.DataFrame(fitlog,columns=['scheme','model','fit_start','fit_end','AR_radius','optimizer_success','MA_1','MA_2']).to_csv(P/'rollout_fit_log.csv',index=False)
def conf(x,k=26):
    n=len(x);r=np.random.default_rng(792)
    ii=(r.integers(0,n,(3500,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(np.asarray(x)[ii.reshape(len(ii),-1)[:,:n]].mean(1),[.025,.975])
out=[]
for (s,h),a in f.groupby(['scheme','horizon']):
    b=a.pivot(index='origin',columns='model',values='forecast_cumulative')
    y=a.groupby('origin').actual_cumulative.first()
    for label in b:
        e=abs(b[label]-y);d=(e-abs(y)).to_numpy(); g=(e-abs(y-b['Fitted historical mean'])).to_numpy()
        out.append([s,h,label,len(e),e.mean(),d.mean(),*conf(d),g.mean(),*conf(g)])
a=pd.DataFrame(out,columns=['scheme','h','model','n','MAE','delta_zero','lo0','hi0','delta_drift','lo_drift','hi_drift'])
a.to_csv(P/'rollout_scores.csv',index=False)
print(a.pivot(index=['scheme','model'],columns='h',values='MAE').round(4).to_string())
print(a[a.h.eq(13)].round(4).to_string(index=False))
print('Failed optimizer flags:',sum(not v[5] for v in fitlog))
fig,axs=plt.subplots(1,3,figsize=(13,5),sharey=True,layout='constrained')
names=['Fitted historical mean','Core VAR(1)','Core restricted VARIMA(1,1,2)','Oil VAR(1)','Macro and BTC VAR(1)']
for ax,(s,df) in zip(axs,a.groupby('scheme',sort=False)):
    for label,color in zip(names,['#537dda','#437e66','#a15a76','#ac7835','#40536f']):
        r=df[df.model.eq(label)].set_index('h').loc[H]
        den=df[df.model.eq('Zero return')].set_index('h').loc[H].MAE
        ax.plot(H,r.MAE/den,marker='o',label=label,color=color)
    ax.axhline(1,color='#333333',ls=':',lw=.8)
    ax.set(title=s,xlabel='Horizon (weeks)',xticks=H)
axs[0].set_ylabel('MAE / zero-return MAE (lower is better)')
axs[-1].legend(fontsize=7,frameon=False,loc='best')
fig.suptitle('Recursive weekly gold rollout: same origins, no future inputs')
fig.savefig(P/'weekly_rollout.png',dpi=160)
