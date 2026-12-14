"""Close the expanded-panel gaps: restricted VARIMA and time-frequency coverage."""
from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd
from scipy.signal import welch,csd
from varma_tools import ev
from wavelet import periods,s,spectral,signed
from eacc import eccm
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')
R=Path(__file__).resolve().parents[1];P=R/'results'
B=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
m=pd.read_csv(R/'data'/'macro_weekly_input.csv',index_col=0,parse_dates=True)
D=B.join(pd.DataFrame({'BTC':100*np.log(m.BTC).diff(),'CPI':m.CPI_update_pp,'Curve':m.TermSpread_bp.diff(),
                     'VIX':100*np.log(m.VIX).diff()},index=m.index),how='inner').loc['2015':].dropna()
cut=len(D.loc[:'2018']);H=D.loc['2019':]
assert cut==209 and len(H)==365 and len(D.columns)==12
news=['CPI','Curve','VIX','BTC']
core=['GLD','GDX','SLV','DXY','TIPS','SP500']
blocks={'six':core,'WTI before macro':core+['WTI'],'WTI + four additions':core+['WTI']+news,
        'Brent + four additions':core+['Brent']+news,'both oils + four additions':core+['WTI','Brent']+news}
grid=[];scores=[];priors=[]
target=H.GLD.to_numpy()
def ci(x):
    rng=np.random.default_rng(51);k=8;n=len(x)
    i=(rng.integers(0,n,(3000,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(np.asarray(x)[i.reshape(len(i),-1)[:,:n]].mean(1),[.025,.975])
for name,cols in blocks.items():
    x=D[cols].to_numpy();sd=x[:cut].std(0);mu=x[:cut].mean(0);z=(x-mu)/sd;dim=len(cols);burn=12
    T=pd.DataFrame(eccm(x[:cut],P=3,Q=6)).rename_axis('p')
    for p in range(4):
        for q in range(3):
            ans=ev(z,p,q,cut,burn)
            if ans is None:
                grid.append(dict(block=name,p=p,q=q,status='no valid fit'));continue
            ld,e,ma,rad=ans
            n=cut-burn;k=dim+dim*dim*p+q+dim*(dim+1)//2
            L=n*(dim*(1+np.log(2*np.pi))+ld)
            pred=target-e[cut-p:,0]*sd[0]
            de=abs(target-pred)-abs(target)
            # At q=0, use only the identical effective regression rows for the ordinary VAR test.
            port=VAR(D[cols].iloc[burn-p:cut]).fit(p).test_whiteness(nlags=12,adjusted=True).pvalue if q==0 else np.nan
            grid.append(dict(block=name,p=p,q=q,status='ok',n=n,k=k,AIC=L+2*k,BIC=L+np.log(n)*k,
                train_portmanteau_p=port, MAE=np.mean(abs(target-pred)),delta_vs_zero=de.mean(),lo=ci(de)[0],hi=ci(de)[1],
                ar_radius=rad,ma_coefficients=';'.join(map(str,ma))))
            scores.append(pd.DataFrame(dict(date=H.index,block=name,p=p,q=q,actual=target,pred=pred)))
    for j in range(4):
        for k in range(7):
            priors.append([name,j,k,T.loc[j,k]])
G=pd.DataFrame(grid)
G.to_csv(P/'expanded_VARIMA_grid.csv',index=False)
pd.concat(scores,ignore_index=True).to_csv(P/'expanded_VARIMA_forecasts.csv',index=False)
pd.DataFrame(priors,columns=['block','p','q','ECCM_p']).to_csv(P/'expanded_ECCM.csv',index=False)
picked=[]
for name,g in G[G.status.eq('ok')].groupby('block',sort=False):
    for criterion in ('AIC','BIC'):
        a=g.loc[g[criterion].idxmin()].to_dict();a['criterion']=criterion;picked.append(a)
pp=pd.DataFrame(picked)
print('Zero return MAE',abs(target).mean())
print(pp[['block','criterion','p','q','n','MAE','delta_vs_zero','lo','hi']].round(5).to_string(index=False))
pp.to_csv(P/'expanded_VARIMA_selected.csv',index=False)
# Numerical sensitivity: keep the selected p and q but stay farther from a unit MA root and AR radius.
sensitivity=[]
for name in list(blocks)[2:]:
    a=pp.query("block==@name and criterion=='AIC'").iloc[0]
    p,q=int(a.p),int(a.q); cols=blocks[name]
    x=D[cols].to_numpy();sd=x[:cut].std(0);mu=x[:cut].mean(0);z=(x-mu)/sd
    for margin, ceiling in [(1.001,.999),(1.05,.95)]:
        cd0=ev(z,p,q,cut,12,ma_minimum=margin,ar_max=ceiling)
        if cd0 is None:continue
        _,e,ma,rad=cd0
        root=float(min(abs(np.polynomial.polynomial.polyroots(np.r_[1.,ma])))) if q else np.inf
        mae=float(np.mean(abs(e[cut-p:,0]*sd[0])))
        sensitivity.append([name,p,q,margin,ceiling,rad,root,mae])
rr=pd.DataFrame(sensitivity,columns=['block','p','q','MA_minimum_root','AR_maximum_radius','fitted_AR_radius','fitted_MA_minimum_root','MAE'])
rr.to_csv(P/'expanded_VARIMA_root_sensitivity.csv',index=False)
print(rr.round(4).to_string(index=False))
# The earlier 2012–25 8-series wavelet map remains a long-sample sensitivity table.
# On the shorter common panel, calculate all 66 pairs under the primary Morlet setting only.
C=spectral(D);a=D.to_numpy()
tt=np.arange(len(D));edge=np.minimum(tt,tt[-1]-tt);margin=(np.sqrt(2)+1.5)*s[:,None]
eligible=(edge[None,:]>=margin)&(np.abs(tt-cut)[None,:]>=margin)
pairs=[]
for i,j in combinations(range(len(D.columns)),2):
    signed0=signed(C[...,[i,j],:][...,:,[i,j]])
    for label,era in [('2015-18',tt<cut),('2019-25',tt>=cut)]:
        for lo,hi in [(4,8),(8,26),(26,52)]:
            k=(periods>=lo)&(periods<hi if hi<52 else periods<=hi)
            mask0=k[:,None]&eligible&era[None,:];v=signed0[mask0]
            pairs.append([D.columns[i],D.columns[j],label,lo,hi,mask0.any(0).sum(),len(v),np.median(v)])
w=pd.DataFrame(pairs,columns=['a','b','era','lo_weeks','hi_weeks','usable_weeks','cells','signed_median'])
w.to_csv(P/'expanded_wavelet_pairs.csv',index=False)
print(w.query("a=='GLD' and b in ['BTC','CPI','Curve','VIX']").round(3).to_string(index=False))
# Recompute GLD cross-spectral descriptions with all 11 comparators.
bands=[]
for era,Z in [('2015-18',D.iloc[:cut]),('2019-25',H)]:
    for symbol in D.columns[1:]:
        f,xx=welch(Z.GLD.to_numpy(),nperseg=104,noverlap=52);_,yy=welch(Z[symbol].to_numpy(),nperseg=104,noverlap=52)
        _,xy=csd(Z.GLD.to_numpy(),Z[symbol].to_numpy(),nperseg=104,noverlap=52)
        for low,hi in [(2,8),(8,26),(26,52)]:
            k=(f<=1/low)&(f>1/hi if hi<52 else f>=1/hi)
            bands.append([era,symbol,low,hi,k.sum(),xy[k].real.sum()/np.sqrt(xx[k].sum()*yy[k].sum())])
pd.DataFrame(bands,columns=['era','variable','lo_weeks','hi_weeks','bins','signed_band_comovement']).to_csv(P/'expanded_cross_spectral.csv',index=False)
