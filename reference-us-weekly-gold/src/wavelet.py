"""Descriptive Morlet wavelet comovement, with and without USD / real-yield controls."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter1d,uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]/'results'
X=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
step=1/12
periods=4*2**(np.arange(45)*step)
periods=periods[periods<=52]
w0=6
s=periods/(4*np.pi/(w0+np.sqrt(2+w0*w0)))
def spectral(x,twidth=1.,swidth=.6):
    x=np.asarray(x,dtype=float); x=(x-x.mean(axis=0))/x.std(axis=0)
    v=[]
    for a in s:
        j=np.arange(-int(np.ceil(6*a)),int(np.ceil(6*a))+1)
        m=np.pi**(-.25)/np.sqrt(a)*(np.exp(1j*w0*j/a)-np.exp(-.5*w0*w0))*np.exp(-.5*(j/a)**2)
        W=fftconvolve(x,m[:,None],mode='same',axes=0)
        g=W[:,:,None]*W[:,None,:].conj()/a
        v.append(gaussian_filter1d(g,twidth*a,axis=0,mode='nearest'))
    return uniform_filter1d(np.asarray(v),size=(max(1,int(np.round(swidth/step/2))*2+1)),axis=0,mode='nearest')
def signed(g):
    v=g[...,0,1]/np.sqrt(g[...,0,0].real*g[...,1,1].real)
    assert np.nanmax(abs(v))<1.00001
    return v.real
def partial(g):
    # Schur complement conditions both series on the same locally smoothed controls.
    ab,ac=g[...,:2,:2],g[...,:2,2:]
    c=g[...,2:,2:]
    c=c+np.trace(c,axis1=-2,axis2=-1).real[...,None,None]*1e-8*np.eye(c.shape[-1])
    return signed(ab-ac@np.linalg.solve(c,ac.conj().swapaxes(-1,-2)))
if __name__ == "__main__":
    # Synthetic check: localized same-/opposite-phase oscillations and recovery from a dominant shared input.
    t=np.arange(560);b=np.sin(2*np.pi*t/12.); c=np.sin(2*np.pi*t/9+.2)
    rng=np.random.default_rng(8);e=rng.normal(0,.1,(len(t),4))
    f=np.argmin(abs(periods-12))
    for sign in (-1,1):
        G=spectral(np.c_[b,sign*b,c,np.cos(2*np.pi*t/15)]+e)
        assert np.median(signed(G)[f,100:-100])*sign>.95
    H=spectral(np.c_[b+4*c,-b+4*c,c,np.cos(2*np.pi*t/15)]+e)
    assert np.median(partial(H)[f,100:-100])<-.85
    D=X[['GLD','SP500','DXY','TIPS']]
    time=np.arange(len(D))
    boundary=np.searchsorted(D.index,pd.Timestamp('2019-01-01'))
    edge=np.minimum(time,time[-1]-time)
    dist=abs(time-boundary)
    bands=[(4,8),(8,26),(26,52)]
    labels=['2012–18','2019–25']
    aa=[]; yy=[]; default=None
    for tw in [.75,1.,1.25]:
     for sw in [.45,.60,.75]:
        Q=spectral(D,tw,sw)
        a,p=signed(Q),partial(Q)
        ok=edge[None,:]>=(np.sqrt(2)+1.5*tw)*s[:,None]
        no_mix=dist[None,:]>=(np.sqrt(2)+1.5*tw)*s[:,None]
        if tw==1. and sw==.60:
            default=(a,p,ok)
        for nm,M in [('raw',a),('partial',p)]:
          for lo,hi in bands:
            band=(periods>=lo)&(periods<hi if hi<52 else periods<=hi)
            for name,z in zip(labels,[time<boundary,time>=boundary]):
                used=band[:,None]&ok&no_mix&z[None,:]
                r=M[used]
                uniq=used.any(0).sum()
                aa.append([tw,sw,nm,lo,hi,name,uniq,len(r),np.median(r),np.mean(r>0)])
            if tw==1. and sw==.60:
              for yr in sorted(set(X.index.year)):
                used=band[:,None]&ok&(X.index.year==yr)[None,:]
                r=M[used]
                if len(r):
                    yy.append([nm,lo,hi,yr,used.any(0).sum(),len(r),np.median(r),np.mean(r>0)])
    columns=['time_smooth','scale_smooth','model','lo_weeks','hi_weeks','period','usable_weeks','cells','median','fraction_positive']
    u=pd.DataFrame(aa,columns=columns);u.to_csv(P/'wavelet_band_sensitivity.csv',index=False)
    j=pd.DataFrame(yy,columns=['model','lo_weeks','hi_weeks','year','usable_weeks','cells','median','fraction_positive'])
    j.to_csv(P/'wavelet_year_profile.csv',index=False)
    print(u.query("time_smooth==1.0 and scale_smooth==0.6").round(3).to_string(index=False))
    print('Sensitivity of medians:')
    print(u.groupby(['model','lo_weeks','hi_weeks','period'])['median'].agg(['min','max']).round(3).to_string())
    print(j.query("lo_weeks < 26").pivot(index='year',columns=['model','lo_weeks'],values='median').round(3).to_string())
    a,p,ok=default
    fig,axs=plt.subplots(3,1,figsize=(11,8.8),height_ratios=[1,1,.7],sharex=True,layout='constrained')
    cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#d8dbe0')
    for ax,M,title in zip(axs[:2],[a,p],['GLD and S&P 500: raw local comovement','After accounting for same-scale DXY and real-yield changes']):
        im=ax.pcolormesh(X.index,periods,np.where(ok,M,np.nan),shading='auto',cmap=cm,vmin=-1,vmax=1)
        ax.set(yscale='log',ylabel='Period (weeks)',title=title)
        ax.set_yticks([4,8,13,26,52],labels=[4,8,13,26,52])
    fig.colorbar(im,ax=axs[:2],label='Signed wavelet comovement')
    for M,label,line in [(a,'Raw','#915c27'),(p,'Adjusted','#315c79')]:
        k=(periods>=8)&(periods<26)
        z=pd.DataFrame(np.where(ok,M,np.nan)[k,:].T,index=X.index).median(axis=1)
        axs[2].plot(z.index,z,linewidth=1.2,label=label,color=line)
    axs[2].axhline(0,color='#333333',lw=.7)
    axs[2].set(ylabel='Band median',xlabel='Centered week (retrospective only)',title='8–26-week band over time')
    axs[2].legend(frameon=False)
    for ax in axs: ax.axvline(pd.Timestamp('2019-01-01'),color='#5b5d61',ls=':',lw=1)
    fig.savefig(P/'weekly_wavelet.png',dpi=160)
