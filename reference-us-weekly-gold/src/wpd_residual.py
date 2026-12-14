"""Past-only Haar packet features with a forecast-error ARIMA layer."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import lfilter
from scipy.optimize import least_squares
from statsmodels.tsa.stattools import adfuller,kpss,acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
R=Path(__file__).resolve().parents[1];P=R/'results'
B=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
M=pd.read_csv(R/'data'/'macro_weekly_input.csv',index_col=0,parse_dates=True)
X=B.join(pd.DataFrame({'BTC':100*np.log(M.BTC).diff(),'CPI':M.CPI_update_pp,
    'Curve':M.TermSpread_bp.diff(),'VIX':100*np.log(M.VIX).diff()},index=M.index),how='inner').loc['2015':].dropna()
H=(1,4,13); W=32; orig=np.arange(W-1,len(X)-max(H)); cut=len(X.loc[:'2018']);val0=len(X.loc[:'2016']); hold=orig>=cut-1
assert hold.sum()==353
def split(x,L=3):
    nodes={'':x}
    for i in range(L):
        n0={}
        for key,z in nodes.items():
            a=z[...,::2,:];b=z[...,1::2,:]
            n0[key+'a']=(a+b)/np.sqrt(2)
            n0[key+'d']=(a-b)/np.sqrt(2)
        nodes=n0
    return nodes
def inv(nodes):
    nn=nodes.copy()
    while len(nn)>1:
        u={}
        for k in [k[:-1] for k in nn if k.endswith('a')]:
            a=nn[k+'a'];d=nn[k+'d'];v=np.empty((*a.shape[:-2],2*a.shape[-2],a.shape[-1]))
            v[...,::2,:]=(a+d)/np.sqrt(2)
            v[...,1::2,:]=(a-d)/np.sqrt(2)
            u[k]=v
        nn=u
    return nn['']
def features(y,pack):
    a=np.stack([y[t-W+1:t+1] for t in orig])
    raw=np.concatenate([v for lag in (1,4,13,32) for v in (a[:,-lag:,:].mean(1),abs(a[:,-lag:,:]).mean(1))],axis=1)
    if not pack:return raw
    nodes=split(a)
    z=np.concatenate([v for a0 in nodes.values() for v in (a0[:,-1,:],np.sqrt((a0*a0).mean(1)))],axis=1)
    return np.column_stack([raw,z])
u=np.random.default_rng(24).normal(size=(5,32,3));n=split(u)
assert len(n)==8 and np.allclose(inv(n),u)
assert np.allclose(sum((a*a).sum(axis=(-2,-1)) for a in n.values()),(u*u).sum(axis=(-2,-1)))
u=X[['GLD']].to_numpy();a=u.copy();k=int(orig[12]);a[k+1:]=10**4
assert np.array_equal(features(a,True)[12],features(u,True)[12])
def ridge(train,y,new,alpha):
    m=train.mean(0);s=np.maximum(train.std(0),1e-10)
    A=(train-m)/s;B=(new-m)/s;v=y.mean()
    if A.shape[1]>len(A):
        b=A.T@np.linalg.solve(A@A.T+alpha*np.eye(len(A)),y-v)
    else:b=np.linalg.solve(A.T@A+alpha*np.eye(A.shape[1]),A.T@(y-v))
    return B@b+v
def base_path(z,y,end):
    i0=np.flatnonzero(orig==val0-1)[0]
    out=np.full(len(orig),np.nan)
    val_end=(orig>=val0-1)&(end<cut)
    tr0=end<val0
    opts=(10,100,1000,10000)
    alpha=min(opts,key=lambda a:abs(y[val_end]-ridge(z[tr0],y[tr0],z[val_end],a)).mean())
    # Start test refits on the same 4-week grid as the rollout, and calibrate on genuine earlier forecasts.
    anchors=np.unique(np.r_[np.arange(i0,np.flatnonzero(hold)[0],4),np.arange(np.flatnonzero(hold)[0],len(orig),4),len(orig)])
    for i,j in zip(anchors[:-1],anchors[1:]):
        known=end<=orig[i]
        out[i:j]=ridge(z[known],y[known],z[i:j],alpha)
    return out,alpha
def conditional(e,p,q):
    e=np.asarray(e);m=e.mean()
    def res(theta,data):
        return lfilter(np.r_[1.,-theta[:p]],np.r_[1.,theta[p:p+q]],data-theta[-1])
    tr=10
    ini=np.r_[np.zeros(p+q),m]
    f=least_squares(lambda t:res(t,e)[tr:],ini,bounds=(np.r_[np.repeat(-.95,p+q),-np.inf],np.r_[np.repeat(.95,p+q),np.inf]))
    if not f.success:return None
    for poly in [np.r_[1.,-f.x[:p]],np.r_[1.,f.x[p:p+q]]]:
        if np.any(abs(np.polynomial.polynomial.polyroots(poly))<=1.001):return None
    rr=res(f.x,e)[tr:]; k=p+q+2
    score=len(rr)*np.log(np.mean(rr*rr))+k*np.log(len(rr))
    return score,p,q,f.x
def err_roll(e,L,config):
    _,p,q,theta=config
    mu=theta[-1];obs=list(np.asarray(e)-mu)
    ee=list(lfilter(np.r_[1.,-theta[:p]],np.r_[1.,theta[p:p+q]],np.asarray(obs)))
    for j in range(L):
        yn=sum(theta[i]*obs[-i-1] for i in range(p))+sum(theta[p+i]*ee[-i-1] for i in range(q))
        obs.append(yn);ee.append(0.)
    return yn+mu
def ci(x):
    n=len(x);k=26;rng=np.random.default_rng(83)
    ix=(rng.integers(0,n,(3500,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(np.asarray(x)[ix.reshape(len(ix),-1)[:,:n]].mean(1),[.025,.975])
sets={'Gold':['GLD'],'Market and macro':['GLD','GDX','SLV','DXY','TIPS','SP500','WTI','BTC','CPI','Curve','VIX']}
classic=pd.read_csv(P/'rollout_predictions.csv',parse_dates=['origin','target_end'])
rows=[];pts=[];cal=[]
for label,cols in sets.items():
    z0=X[cols].to_numpy()
    for h in H:
        end=orig+h
        y=np.array([X.GLD.iloc[t+1:t+1+h].sum() for t in orig])
        c=classic.query("scheme=='expanding 4-week refit' and model=='Fitted historical mean' and horizon==@h").set_index('origin').reindex(X.index[orig[hold]])
        assert np.allclose(c.actual_cumulative,y[hold])
        preds={'zero return':np.zeros(hold.sum()),'expanding historical mean':c.forecast_cumulative.to_numpy()}
        for use_wpd in [False,True]:
            NN='WPD ridge' if use_wpd else 'Raw ridge'
            bp,alp=base_path(features(z0,use_wpd),y,end); e=y-bp
            pre=(end<cut)&np.isfinite(e)
            t=e[pre]; candidates=[conditional(t,p,q) for p,q in [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2)]]
            cfg=min([v for v in candidates if v is not None],key=lambda w:w[0])
            _,p,q,theta=cfg
            cal.append([label,h,NN,alp,len(t),adfuller(t,autolag='BIC')[1],kpss(t,nlags='auto')[1],acf(t,nlags=max(13,h))[1],acf(t,nlags=max(13,h))[h],
                acorr_ljungbox(t,lags=[12],return_df=True).lb_pvalue.iloc[0],p,q,*[float(v) for v in (theta[-1],)]])
            assert int(np.max(end[pre]))<=cut-1
            cp=[];available=[];rw=[]
            for i in np.flatnonzero(hold):
                known=(end<=orig[i])&np.isfinite(e)
                j=np.flatnonzero(known)
                assert len(j) and np.all(np.diff(j)==1) and end[j[-1]]<=orig[i]
                k=orig[i]-orig[j[-1]]
                assert k==h
                cp.append(err_roll(e[known],k,cfg));rw.append(e[j[-1]])
                available.append(X.index[end[j[-1]]])
            preds[NN]=bp[hold]
            preds[NN+' + bias mean']=bp[hold]+t.mean()
            preds[NN+' + residual ARIMA']=bp[hold]+np.array(cp)
            preds[NN+' + residual random walk']=bp[hold]+np.array(rw)
            for name in [NN,NN+' + bias mean',NN+' + residual ARIMA',NN+' + residual random walk']:
                pts.append(pd.DataFrame({'inputs':label,'method':name,'h':h,'origin':X.index[orig[hold]],
                    'target_end':X.index[end[hold]],'actual':y[hold],'pred':preds[name],'latest_residual_end':available if ' + residual' in name else pd.NaT}))
        errors={k:abs(y[hold]-p) for k,p in preds.items()}
        for name,e in errors.items():
            ref='Raw ridge' if name=='WPD ridge' else name.split(' + ')[0] if ' + ' in name else 'expanding historical mean'
            dif=e-errors[ref]
            rows.append([label,h,name,len(e),e.mean(),ref,dif.mean(),*ci(dif)])
q=pd.DataFrame(rows,columns=['inputs','h','method','n','MAE','comparison','delta','lo','hi'])
q.to_csv(P/'wpd_scores.csv',index=False)
pd.concat(pts).to_csv(P/'wpd_forecasts.csv',index=False)
a=pd.DataFrame(cal,columns=['inputs','h','method','ridge_alpha','cal_n','ADF_p','KPSS_p','lag1_ACF','lag_h_ACF','LjungBox12_p','resid_AR','resid_MA','resid_mean'])
a.to_csv(P/'wpd_residual_diagnostics.csv',index=False)
print(q.pivot(index=['inputs','method'],columns='h',values='MAE').round(4).to_string())
print(q[q.method.str.contains('WPD')].round(4).to_string(index=False))
print(a.round(4).to_string(index=False))
fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True,layout='constrained')
for ax,(b,z) in zip(axs,q.groupby('inputs',sort=False)):
    for label,color in [('Raw ridge','#3e6d88'),('WPD ridge','#5b835b'),('WPD ridge + residual ARIMA','#b36e40')]:
        u=z[z.method.eq(label)].set_index('h')
        base=z[z.method.eq('expanding historical mean')].set_index('h')
        ax.plot(H,u.MAE/base.MAE,marker='o',label=label,color=color)
    ax.axhline(1,color='#333333',ls=':',lw=.8)
    ax.set(title=b,xlabel='Forecast horizon (weeks)',xticks=H)
axs[0].set_ylabel('MAE / expanding historical-mean MAE')
axs[-1].legend(frameon=False,fontsize=7)
fig.suptitle('Past-only Haar wavelet packets and forecast-error correction')
fig.savefig(P/'wpd_residual_comparison.png',dpi=160)
