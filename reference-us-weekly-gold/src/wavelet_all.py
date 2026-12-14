"""Same Morlet setup for all 28 pairs; raw and common-control checks for GLD."""
from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd
from wavelet import P,X,periods,s,spectral,signed,partial,plt
oil=pd.read_csv(P.parent/'data/oil_weekly_input.csv',index_col=0,parse_dates=True)
dates=pd.read_csv(P.parent/'data/weekly_input.csv',index_col=0,parse_dates=True)
for name in ['WTI','Brent']:
    assert (pd.to_datetime(oil[name+'_observation'])<=pd.to_datetime(dates.Origin)).all()
res=100*np.log(oil[['WTI','Brent']]).diff()
assert np.allclose(X[['WTI','Brent']],res.reindex(X.index),atol=1e-8)
D=X.loc[:,['GLD','GDX','SLV','DXY','TIPS','SP500','WTI','Brent']]
assert not D.isna().any().any() and len(D)==730
A=list(D);pairs=list(combinations(range(len(A)),2))
K=['DXY','TIPS']
pos={u:i for i,u in enumerate(A)}
tt=np.arange(len(D));breakpoint=np.searchsorted(D.index,pd.Timestamp('2019-01-01'))
eras={'2012–18':tt<breakpoint,'2019–25':tt>=breakpoint}
edge=np.minimum(tt,tt[-1]-tt)
bands=[(4,8),(8,26),(26,52)]
normal=[];adjusted=[];annual=[]; maps={}
def subset(C,ii):
    return C[...,ii,:][...,:,ii]
def prep(M,records,key,t0,w0):
    for lo,hi in bands:
        b=(periods>=lo)&(periods<hi if hi<52 else periods<=hi)
        for era,v in eras.items():
            a=b[:,None]&valid&nomix&v[None,:];z=M[a]
            records.append([*key,t0,w0,lo,hi,era,a.any(0).sum(),len(z),np.median(z),(z>0).mean()])
for t0 in [.75,1.,1.25]:
 for w0 in [.45,.60,.75]:
    C=spectral(D,t0,w0)
    margin=(np.sqrt(2)+1.5*t0)*s[:,None]
    valid=edge[None,:]>=margin
    nomix=abs(tt-breakpoint)[None,:]>=margin
    for i,j in pairs:
        val=signed(subset(C,[i,j]))
        prep(val,normal,[A[i],A[j]],t0,w0)
        if i==0:
            other=A[j]; z=[c for c in K if c!=other]
            h=partial(subset(C,[i,j]+[pos[k] for k in z]))
            prep(h,adjusted,[other,'+'.join(z)],t0,w0)
            if (t0,w0)==(1.,.6):
                maps[other]=(val,valid)
                for yr in sorted(set(D.index.year)):
                  for lo,hi in bands:
                    b=(periods>=lo)&(periods<hi if hi<52 else periods<=hi)
                    m=b[:,None]&valid&(D.index.year==yr)[None,:]
                    if m.any():annual.append([other,lo,hi,yr,m.any(0).sum(),np.median(val[m]),np.median(h[m]),'+'.join(z)])
C=['time_smooth','scale_smooth','lo','hi','era','usable_weeks','cells','median','positive_share']
raw=pd.DataFrame(normal,columns=['a','b']+C); adj=pd.DataFrame(adjusted,columns=['other','controls']+C)
raw.to_csv(P/'wavelet_all_pairs.csv',index=False);adj.to_csv(P/'wavelet_GLD_adjusted.csv',index=False)
pd.DataFrame(annual,columns=['other','lo','hi','year','usable_weeks','raw_median','adjusted_median','controls']).to_csv(P/'wavelet_GLD_by_year.csv',index=False)
base=raw.query("time_smooth==1 and scale_smooth==0.6")
print('GLD raw results')
print(base.query("a=='GLD'").pivot(index='b',columns=['lo','era'],values='median').round(3).to_string())
print('GLD adjusted results')
print(adj.query("time_smooth==1 and scale_smooth==0.6").pivot(index=['other','controls'],columns=['lo','era'],values='median').round(3).to_string())
q=base[(base.a.isin(['WTI','Brent']))|(base.b.isin(['WTI','Brent']))]
print('Oil, all pairings')
print(q.pivot(index=['a','b'],columns=['lo','era'],values='median').round(3).to_string())
print('GLD vs WTI/Brent/GDX/SLV range')
print(raw.query("a=='GLD' and b in ['WTI','Brent','GDX','SLV']").groupby(['b','lo','era'])['median'].agg(['min','max']).round(3).to_string())
print('GLD vs oil yearly')
print(pd.DataFrame(annual,columns=['b','lo','hi','year','n','r','adj','cond']).query("b in ['WTI','Brent'] and lo==8").pivot(index='year',columns='b',values='r').round(3).to_string())
# Strict comparison with V3, unchanged inputs and method.
v3=pd.read_csv(P/'wavelet_band_sensitivity.csv').query("time_smooth==1 and scale_smooth==0.6 and model=='raw'")
v4=base.query("a=='GLD' and b=='SP500'").merge(v3,left_on=['lo','era'],right_on=['lo_weeks','period'])
assert len(v4)==6 and np.allclose(v4.median_x,v4.median_y,atol=1e-12)
cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#d8dce1')
fig,ax=plt.subplots(4,2,figsize=(12.5,10),layout='constrained',sharex=True,sharey=True)
for a,k in zip(ax.flat,A[1:]):
    M,ok=maps[k]
    im=a.pcolormesh(D.index,periods,np.where(ok,M,np.nan),shading='auto',cmap=cm,vmin=-1,vmax=1)
    a.set_title('GLD × '+k);a.set_yscale('log');a.set_yticks([4,8,13,26,52],labels=[4,8,13,26,52])
    a.axvline(pd.Timestamp('2019-01-01'),ls=':',color='#555555',lw=.8)
ax[3,1].set_axis_off()
for a in ax[:,0]:a.set_ylabel('Period (weeks)')
fig.colorbar(im,ax=list(ax.flat)[:-1],location='right',label='Signed local comovement')
fig.suptitle('Weekly gold: local comovement with seven market series')
fig.savefig(P/'wavelet_GLD_all.png',dpi=155)
fig,axs=plt.subplots(2,3,figsize=(11,7),layout='constrained')
for row,(era,_) in enumerate(eras.items()):
 for col,(lo,hi) in enumerate(bands):
    a=axs[row,col];q=base[(base.lo==lo)&(base.era==era)]; H=np.full((len(A),len(A)),np.nan)
    for z in q.itertuples():H[pos[z.b],pos[z.a]]=z.median
    im=a.imshow(H,cmap=cm,vmin=-1,vmax=1)
    a.set_title(f'{era} | {lo}–{hi} weeks',fontsize=10)
    a.set_xticks(range(len(A)),A,rotation=45,ha='right',fontsize=7);a.set_yticks(range(len(A)),A,fontsize=7)
    for j,i in np.argwhere(np.isfinite(H)):
        a.text(i,j,f'{H[j,i]:.2f}',ha='center',va='center',fontsize=6,color='white' if abs(H[j,i])>.58 else '#15222c')
fig.colorbar(im,ax=list(axs.flat),label='Median signed comovement')
fig.savefig(P/'wavelet_all_pairs.png',dpi=175)
