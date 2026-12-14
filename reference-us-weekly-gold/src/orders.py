"""EACF/ECCM screen plus comparable Gaussian conditional AIC/BIC for a restricted VARMA grid."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import lfilter
from scipy.optimize import minimize, minimize_scalar
from statsmodels.tsa.api import VAR
from eacc import esacf,eccm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]; out=root/'results'
data=pd.read_csv(out/'weekly_transforms.csv',index_col=0,parse_dates=True)
train=data.loc[:'2018']; n=len(train)
S={'metals':['GLD','GDX','SLV'],'macro':['GLD','DXY','TIPS'],'all':['GLD','GDX','SLV','DXY','TIPS','SP500']}
S['plus_wti']=S['all']+['WTI']; S['plus_brent']=S['all']+['Brent']; S['plus_both']=S['all']+['WTI','Brent']
P,Q=3,2;burn=12
from varma_tools import ev

def ccm(a,lag):
    m=a.shape[1]
    if lag==0: return np.corrcoef(a.T)
    return np.corrcoef(a[lag:].T,a[:-lag].T)[:m,m:]
def boot_delta(v,k=8):
    rng=np.random.default_rng(123);N=len(v)
    j=(rng.integers(0,N,(2500,int(np.ceil(N/k)),1))+np.arange(k))%N
    return np.quantile(v[j.reshape(len(j),-1)[:,:N]].mean(1),[.025,.975])
# Basic algorithm checks before looking at the real order tables.
rng=np.random.default_rng(11); sim=rng.normal(size=(400,2))
for i in range(1,400):sim[i,0]+=.8*sim[i-1,0]
assert eccm(sim)[0,0]<.001 and eccm(sim)[1,0]>.05
a,sy=esacf(train.GLD,4,6)
z=(train.GLD-train.GLD.mean()).to_numpy()
assert np.allclose(a[0],[z[j:]@z[:-j]/(z@z) for j in range(1,8)])
pd.DataFrame(a).rename_axis('p').to_csv(out/'EACF.csv')
print('EACF pattern; x marks nominal 2/sqrt(n) band')
print(pd.DataFrame(sy).to_string(index=True))
eccc={}
row=[];forecast=[]
for label,cols in S.items():
    s=train[cols]; dims=len(cols);mm=s.mean().to_numpy();sd=s.std(ddof=0).to_numpy()
    z=(data[cols].to_numpy()-mm)/sd
    eccc[label]={}
    for Q0 in (6,11):
        K=pd.DataFrame(eccm(s.to_numpy(),P=4,Q=Q0)).rename_axis('p');K.to_csv(out/f'ECCM_{label}_q{Q0}.csv'); eccc[label][Q0]=K
    for h in range(4):
        pd.DataFrame(ccm(z[:n],h),index=cols,columns=cols).to_csv(out/f'CCM_{label}_lag{h}.csv')
    print(label,'ECCM max MA 6 and 11 (head)')
    for qg in [6,11]:print(eccc[label][qg].iloc[:4,:4].round(4).to_string())
    for p in range(P+1):
        for q in range(Q+1):
            r=ev(z,p,q,n,burn)
            if r is None:
                row.append(dict(block=label,p=p,q=q,status='unstable_or_failed'))
                continue
            ld,e,ma,rad=r
            N=n-burn; k=dims+dims*dims*p+q+dims*(dims+1)//2
            # Concentrated multivariate Gaussian; common burn, training standardization and covariance count.
            L=N*(dims*(1+np.log(2*np.pi))+ld)
            actual=data.GLD.to_numpy()[n:]; pred=actual-e[n-p:,0]*sd[0]
            delta=np.abs(actual-pred)-np.abs(actual)
            mat=np.array([ccm(e[burn-p:n-p],h) for h in range(1,13)])
            port=np.nan
            if q==0:
                # Refit ordinary VAR to the same post-burn regression rows to mirror the grid.
                v=VAR(train[cols].iloc[burn-p:]).fit(p)
                vp=v.test_whiteness(nlags=12,adjusted=True)
                port=vp.pvalue
                assert np.allclose(e[burn-p:n-p]*sd,v.resid.to_numpy(),atol=1e-7)
            row.append(dict(block=label,p=p,q=q,status='ok',n=N,k=k,AIC=L+2*k,BIC=L+np.log(N)*k,
                ma_coefficients=';'.join(map(str,ma)),ar_radius=rad,train_abs_resid_ccm_max=abs(mat).max(),
                train_VAR_Portmanteau_p=port,MAE=np.abs(actual-pred).mean(),delta_vs_zero=delta.mean(),
                delta_lo=boot_delta(delta)[0],delta_hi=boot_delta(delta)[1]))
            if label in ('all','plus_wti','plus_brent','plus_both'):
                forecast.append(pd.DataFrame({'week':data.index[n:],'block':label,'p':p,'q':q,'actual':actual,'pred':pred}))
res=pd.DataFrame(row)
res.to_csv(out/'VARMA_grid.csv',index=False)
pd.concat(forecast).to_csv(out/'VARMA_all_forecasts.csv',index=False)
for b,d in res[res.status=='ok'].groupby('block',sort=False):
    print(b,d.sort_values('AIC').head(4).round(4).to_string(index=False))
    print('BIC',d.sort_values('BIC').head(3).round(4).to_string(index=False))
fig,axs=plt.subplots(2,3,figsize=(12,7.0),layout='constrained')
for j,(a,(k,v)) in enumerate(zip(axs.flat,eccc.items())):
    z=v[6].to_numpy()
    im=a.imshow(np.minimum(-np.log10(np.maximum(z,1e-8)),5),cmap='Blues',aspect='auto',vmin=0,vmax=5)
    a.set_title(k.capitalize());a.set_xlabel('MA order q')
    if j%3==0:a.set_ylabel('AR order p')
    a.set_xticks(range(z.shape[1]));a.set_yticks(range(z.shape[0]))
    for i,j in np.ndindex(z.shape):
        a.text(j,i,f'{z[i,j]:.2f}' if z[i,j]>=.005 else '<.01',ha='center',va='center',fontsize=6,color='white' if z[i,j]<.002 else '#102943')
fig.suptitle('Training-only ECCM p-value screens (exploratory, not order selection on their own)')
fig.savefig(out/'eccm_screen.png',dpi=160)
