from pathlib import Path
import numpy as np,pandas as pd
from statsmodels.api import OLS,add_constant
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]/'results'
X=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
cols=['GLD','GDX','SLV','DXY','TIPS','SP500']
S={'2012–18':X.loc[:'2018',cols],'2019–25':X.loc['2019':,cols]}
for n,D in S.items():
    D.cov().to_csv(P/f'covariance_{n}.csv');D.corr().to_csv(P/f'correlation_{n}.csv')
    print(n,'weekly means',D.mean().round(4).to_dict())
    print(n,'std',D.std().round(4).to_dict())
rng=np.random.default_rng(85)
def corr(a,b):
    an=a-a.mean(axis=-1,keepdims=True); bn=b-b.mean(axis=-1,keepdims=True)
    return (an*bn).sum(-1)/np.sqrt((an**2).sum(-1)*(bn**2).sum(-1))
def indices(n):
    k=13; ix=(rng.integers(0,n,(4000,int(np.ceil(n/k)),1))+np.arange(k))%n
    return ix.reshape(len(ix),-1)[:,:n]
rows=[]
for k in cols[1:]:
    for lag in [0,1]:
        bs={};me={}
        for name,D in S.items():
            z=pd.concat([D.GLD,D[k].shift(lag)],axis=1).dropna().to_numpy()
            j=indices(len(z));bs[name]=corr(z[j,0],z[j,1]);me[name]=corr(z[:,0],z[:,1])
        vals=list(me.values()); ds=list(bs.values()); ci=np.quantile(ds[1]-ds[0],[.025,.975])
        rows.append([k,lag,*vals,vals[1]-vals[0],*ci])
a=pd.DataFrame(rows,columns=['variable','lead_weeks','r_train','r_test','change','lo','hi'])
a.to_csv(P/'correlation_stability.csv',index=False)
print(a.round(4).to_string(index=False))
# Time-aligned explanatory regressions, not forecasts. Market slope conditional on USD and real yield.
e=[]
models={'stock raw':['SP500'],'stock controlled':['SP500','DXY','TIPS'],'stock controlled plus metals':['SP500','DXY','TIPS','GDX','SLV']}
full=X[cols].copy();full['late']=(full.index>='2019').astype(int)
for label,v in models.items():
    f=['late']+v
    for c in v:
        k='new_'+c;full[k]=full[c]*full['late'];f.append(k)
    m=OLS(full.GLD,add_constant(full[f])).fit(cov_type='HAC',cov_kwds={'maxlags':6})
    delta=m.t_test('new_SP500 = 0');lo,hi=delta.conf_int()[0]
    e.append([label,m.params.SP500,m.params.SP500+m.params.new_SP500,m.params.new_SP500,float(delta.pvalue),lo,hi])
m=pd.DataFrame(e,columns=['model','beta_early','beta_late','delta','p','lo','hi'])
print(m.round(4).to_string(index=False));m.to_csv(P/'gold_equity_sensitivity.csv',index=False)
# Leave one whole calendar year out on both sides. No individual dates/events picked.
loo=[]
for year in sorted(full.index.year.unique()):
    th=full[full.index.year!=year]
    for label in ['stock raw','stock controlled']:
        v=models[label]; f=['late']+v+['new_'+i for i in v]
        r=OLS(th.GLD,add_constant(th[f])).fit()
        loo.append([year,label,r.params.new_SP500,r.params.SP500,r.params.SP500+r.params.new_SP500])
pd.DataFrame(loo,columns=['omitted_year','model','delta','early','late']).to_csv(P/'equity_leave_one_year.csv',index=False)
# Fixed trailing window for visualization only.
fig,axs=plt.subplots(2,1,figsize=(10,6.5),layout='constrained')
palette={'GDX':'#9c6625','SLV':'#657bbc','DXY':'#8e4d73','TIPS':'#4d6b75','SP500':'#207d74'}
for col in cols[1:]:
    axs[0].plot(X.GLD.rolling(52).corr(X[col]),label=col,color=palette[col],linewidth=1.25)
axs[0].legend(ncol=5,loc='upper left',frameon=False)
axs[0].set_title('The same-week relationship moves over time')
axs[0].set_ylabel('Trailing 52-week Pearson r')
b=a[a.lead_weeks==1].reset_index(drop=True)
j=np.arange(len(b));w=.32
for name,i,k,col in [('2012–18',-1,'r_train','#5c7b8d'),('2019–25',1,'r_test','#b97542')]:
    axs[1].bar(j+i*w/2,b[k],width=w,label=name,color=col)
axs[1].set_xticks(j,b.variable);axs[1].legend(loc='upper right',frameon=False)
axs[1].set_title('Cross-correlation when the other market leads by one week')
axs[1].set_ylabel('Pearson r')
for ax in axs:
    ax.axhline(0,color='#333333',linewidth=.6);ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.22)
fig.savefig(P/'weekly_cross_relationships.png',dpi=160)
