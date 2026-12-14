"""Weekly spectral diagnostics; no centered features enter forecasts."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import periodogram,stft,welch,csd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]/'results'
X=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
rng=np.random.default_rng(772)
rows=[];periodog=[]
S={'2012–18':X.loc[:'2018'],'2019–25':X.loc['2019':]}
for name,R in S.items():
    x=R.GLD.to_numpy();n=len(x)
    f,p=periodogram(x,fs=1.,window='hann',detrend='constant')
    g=(f>=1/104)&(f<=.5)
    j=np.where(g)[0][np.argmax(p[g])]
    s=rng.choice([-1.,1.],size=(3999,n))*(x-x.mean())
    _,ps=periodogram(s,fs=1.,window='hann',detrend='constant',axis=1)
    # Compare the strongest peak to the maximum over the same search range in every surrogate.
    peak=(1+(ps[:,g].max(1)>=p[j]).sum())/(1+len(s))
    a=np.argmin(abs(f-1/52))
    ann=(1+(ps[:,a]>=p[a]).sum())/(1+len(s))
    rows.append([name,n,1/f[j],p[j],peak,1/f[a],ann])
    periodog.append((name,f,p,ps,g))
a=pd.DataFrame(rows,columns=['period','n','peak_period_weeks','peak_power','peak_global_p','nearest_annual_period','annual_p'])
print(a.round(4).to_string(index=False));a.to_csv(P/'fft_periodogram.csv',index=False)
# Descriptive signed band statistic. Re(cross spectrum) normalized by each series’ energy in the band.
# This keeps the sign, unlike magnitude-squared coherence; zero phase is contemporaneous, not leading.
bands=[(2,8),(8,26),(26,52)]
z=[]
for era,S0 in S.items():
    for col in ['GDX','SLV','DXY','TIPS','SP500']:
        x,y=S0.GLD.to_numpy(),S0[col].to_numpy()
        f,px=welch(x,nperseg=104,noverlap=52)
        _,py=welch(y,nperseg=104,noverlap=52)
        _,p=csd(x,y,nperseg=104,noverlap=52)
        for lo,hi in bands:
            use=(f<=1/lo)&(f>1/hi if hi!=52 else f>=1/hi)
            r=p[use].real.sum()/np.sqrt(px[use].sum()*py[use].sum())
            z.append([era,col,lo,hi,use.sum(),r])
b=pd.DataFrame(z,columns=['era','variable','period_lo_weeks','period_hi_weeks','bins','signed_band_comovement'])
print(b.round(4).to_string(index=False));b.to_csv(P/'spectral_band_comovement.csv',index=False)
# Test whether the descriptive equity result is tied to one Welch window.
sens=[]
for era,S0 in S.items():
    x,y=S0.GLD.to_numpy(),S0.SP500.to_numpy()
    for w in (78,104,130,156):
        f,px=welch(x,nperseg=w,noverlap=w//2);_,py=welch(y,nperseg=w,noverlap=w//2)
        _,p=csd(x,y,nperseg=w,noverlap=w//2)
        for lo,hi in bands:
            use=(f<=1/lo)&(f>1/hi if hi!=52 else f>=1/hi)
            r=p[use].real.sum()/np.sqrt(px[use].sum()*py[use].sum())
            sens.append([era,w,lo,hi,use.sum(),r])
sens=pd.DataFrame(sens,columns=['era','window','period_lo_weeks','period_hi_weeks','bins','signed_band_comovement'])
sens.to_csv(P/'spectral_equity_sensitivity.csv',index=False)
print(sens.round(4).to_string(index=False))
fig,ax=plt.subplots(3,1,figsize=(10.8,10),layout='constrained',height_ratios=[1,1.3,1])
for name,f,p,ps,g in periodog:
    q=1/f[g];norm=np.mean(p[g]);ax[0].plot(q,p[g]/norm,label=name,alpha=.85,linewidth=1.)
ax[0].axvline(52,color='#9a5b30',linestyle='--',linewidth=.8)
ax[0].set(xscale='log',xlabel='Period (weeks)',ylabel='Power / mean power',title='Periodogram of weekly GLD log returns')
ax[0].set_xticks([2,4,8,13,26,52,104],labels=[2,4,8,13,26,52,104]);ax[0].legend(frameon=False)
window=104;hop=4
f,tt,k=stft(X.GLD.to_numpy(),fs=1.,window='hann',nperseg=window,noverlap=window-hop,boundary=None,padded=False,detrend='constant')
g=(f>=1/52)&(f<=1/2);power=abs(k[g,:])**2
# Normalize each window by band power. This shows concentration, not level of weekly volatility.
ratio=power/power.sum(0,keepdims=True)
q=1/f[g]
i=np.rint(tt).astype(int)
h=ax[1].pcolormesh(X.index[i],q,10*np.log10(np.maximum(ratio,1e-6)),shading='auto',cmap='magma',vmin=-28,vmax=-7)
ax[1].set(yscale='log',ylabel='Period (weeks)',xlabel='Window midpoint (centered, descriptive only)',title='STFT of GLD: relative power inside centered 104-week windows')
ax[1].set_yticks([2,4,8,13,26,52],labels=[2,4,8,13,26,52]);fig.colorbar(h,ax=ax[1],label='Share of window power (dB)')
a=ax[2]; pos=np.arange(len(bands))
for j,(era,col,off) in enumerate([('2012–18','#5c7b8d',-.17),('2019–25','#b97542',.17)]):
    a.bar(pos+off,sens.query("era==@era and window==104").signed_band_comovement,width=.31,color=col,label=era)
    for i,(lo,hi) in enumerate(bands):
        v=sens.query("era==@era and period_lo_weeks==@lo").signed_band_comovement
        a.vlines(i+off,v.min(),v.max(),color='#252a34',linewidth=1.6)
a.axhline(0,color='#333333',linewidth=.7)
a.set_xticks(pos,labels=['2–8 weeks','8–26 weeks','26–52 weeks'])
a.set_ylabel('Signed band comovement');a.set_title('GLD and S&P 500: bars = 104-week Welch windows; lines = sensitivity range')
a.legend(frameon=False);a.spines[['top','right']].set_visible(False)
fig.savefig(P/'weekly_frequency.png',dpi=160)
