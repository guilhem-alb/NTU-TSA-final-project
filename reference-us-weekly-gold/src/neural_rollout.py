"""Direct and recursive RNN/LSTM forecasts on the exact classical rollout origins."""
from pathlib import Path
import numpy as np,pandas as pd
from recurrent import nn,forward,init,loss_grad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];P=R/'results'
base=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
M=pd.read_csv(R/'data'/'macro_weekly_input.csv',index_col=0,parse_dates=True)
X=base.join(pd.DataFrame({'BTC':100*np.log(M.BTC).diff(),'CPI':M.CPI_update_pp,'Curve':M.TermSpread_bp.diff(),'VIX':100*np.log(M.VIX).diff()},index=M.index),how='inner').loc['2015':].dropna()
W=13; H=np.array([1,4,13]);cut=len(X.loc[:'2018']);start_val=len(X.loc[:'2016'])
orig=np.arange(W-1,len(X)-H.max())
end=orig[:,None]+H
goal=np.stack([[X.GLD.iloc[t+1:t+1+h].sum() for h in H] for t in orig])
tr_direct=end[:,-1]<start_val;tr_rec=end[:,0]<start_val
va=(orig>=start_val-1)&(end[:,-1]<cut)
pre_direct=end[:,-1]<cut;pre_rec=end[:,0]<cut
te=orig>=cut-1
assert len(orig[te])==353
# Verify the new vector-output gradient as well as the scalar implementation.
g=np.random.default_rng(4)
for kind in ['RNN','LSTM']:
    xp=g.normal(size=(4,3,2));yp=g.normal(size=(4,3));v=init(kind,2,12,3)
    _,gr=loss_grad(v,xp,yp,kind)
    for a,b in zip(v,gr):
        old=a.flat[0];a.flat[0]=old+1e-5;l=((forward(v,xp,kind)[0]-yp)**2).mean()
        a.flat[0]=old-1e-5;r=((forward(v,xp,kind)[0]-yp)**2).mean();a.flat[0]=old
        assert np.isclose((l-r)/2e-5,b.flat[0],atol=1e-7)
def pack(x):return np.concatenate([x,abs(x)],axis=-1)
def scaler(x,y,b):
    z=x[b].reshape(-1,x.shape[-1]);mu=z.mean(0);sd=np.maximum(z.std(0),1e-10);m=y[b].mean(0);s=np.maximum(y[b].std(0),1e-10)
    return mu,sd,m,s
def pred(params,kind,x,M,pseudo):
    u,v,m,s=M
    if not pseudo:return forward(params,(pack(x)-u)/v,kind)[0]*s+m
    w=x.copy();paths=[]
    for h in range(1,14):
        n=forward(params,(pack(w)-u)/v,kind)[0]*s+m
        paths.append(n[:,0])
        w=np.concatenate([w[:,1:],n[:,None]],axis=1)
    return np.cumsum(np.stack(paths,axis=1),axis=1)[:,H-1]
def ci(x):
    n=len(x);r=np.random.default_rng(796);k=26
    i=(r.integers(0,n,(3500,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(np.asarray(x)[i.reshape(len(i),-1)[:,:n]].mean(1),[.025,.975])
cmp=pd.read_csv(P/'rollout_predictions.csv',parse_dates=['origin','target_end','fit_end'])
subset=cmp[(cmp.scheme=='fixed')&(cmp.model=='Zero return')]
assert np.array_equal(np.unique(subset.origin),X.index[orig[te]].to_numpy())
r=[];fs=[];se=[];placebo=[]
blocks={'Gold only':['GLD'],'Six market series':['GLD','GDX','SLV','DXY','TIPS','SP500'],
        'Seven with WTI':['GLD','GDX','SLV','DXY','TIPS','SP500','WTI'],
        'Full with macro and BTC':['GLD','GDX','SLV','DXY','TIPS','SP500','WTI','BTC','CPI','Curve','VIX']}
for block,cols in blocks.items():
    z=X[cols].to_numpy()
    xx=np.stack([z[t-W+1:t+1] for t in orig])
    v0=pack(xx)
    for pseudo in (False,True):
        mode='Recursive' if pseudo else 'Direct'
        tr=tr_rec if pseudo else tr_direct;pre=pre_rec if pseudo else pre_direct
        y=z[orig+1] if pseudo else goal
        scale=scaler(v0,y,tr);scale2=scaler(v0,y,pre)
        a,b,c,d=scale;aa,bb,cc,dd=scale2
        xx1=(v0-a)/b; yy1=(y-c)/d
        xx2=(v0-aa)/bb;yy2=(y-cc)/dd
        def valid(p):
            return np.mean(np.abs(goal[va]-p)/np.maximum(goal[va].std(0),1e-10))
        for kind in ['RNN','LSTM']:
            preds=[];cal=[]
            for seed in (71,72,73,74,75):
                options=[6,12,24,40];_,models=nn(kind,xx1[tr],yy1[tr],seed,max(options),options)
                epoch=min(options,key=lambda e:valid(pred(models[e],kind,xx[va],scale,pseudo)))
                params,_=nn(kind,xx2[pre],yy2[pre],seed,epoch)
                yyhat=pred(params,kind,xx[te],scale2,pseudo)
                preds.append(yyhat)
                if pseudo:cal.append(pred(params,kind,xx[pre_direct],scale2,pseudo).mean(axis=0))
                for j,h in enumerate(H):
                    se.append([block,mode,kind,seed,epoch,int(h),abs(yyhat[:,j]-goal[te,j]).mean()])
            est=np.mean(preds,axis=0)
            for ix,h in enumerate(H):
                j=goal[te,ix]; p=est[:,ix]; e=abs(j-p); dates=X.index[orig[te]]
                fixed=cmp.query("scheme=='fixed' and model=='Fitted historical mean' and horizon==@h").set_index('origin').reindex(dates)
                rolling=cmp.query("scheme=='rolling 209-week 4-week refit' and model=='Fitted historical mean' and horizon==@h").set_index('origin').reindex(dates)
                assert np.allclose(fixed.actual_cumulative,j) and fixed.fit_end.max()<=dates[0]
                d0=e-abs(j);dif=e-abs(j-fixed.forecast_cumulative);dif2=e-abs(j-rolling.forecast_cumulative)
                if pseudo:
                    mean=float(np.mean(cal,axis=0)[ix])
                    ec=abs(j-mean)
                    placebo.append([block,kind,h,mean,e.mean(),ec.mean(),(e-ec).mean(),*ci(e-ec)])
                r.append([block,mode,kind,h,len(j),e.mean(),d0.mean(),*ci(d0),dif.mean(),*ci(dif),dif2.mean(),*ci(dif2)])
                fs.append(pd.DataFrame(dict(origin=dates,target_end=X.index[end[te,ix]],horizon=h,block=block,method=mode,model=kind,actual=j,pred=p)))
q=pd.DataFrame(r,columns=['inputs','method','model','h','n','MAE','delta_zero','lo0','hi0','delta_fixed_mean','lo_fixed','hi_fixed','delta_rolling_mean','lo_rolling','hi_rolling'])
q.to_csv(P/'neural_rollout_scores.csv',index=False);pd.concat(fs).to_csv(P/'neural_rollout_predictions.csv',index=False)
pd.DataFrame(se,columns=['inputs','method','model','seed','epochs','h','MAE']).to_csv(P/'neural_rollout_seeds.csv',index=False)
pf=pd.concat(fs,ignore_index=True)
f13=pf.query("horizon==13 and method=='Recursive'").copy()
f13['err']=(f13.actual-f13.pred).abs()
sub=[]
for key,a in f13.groupby(['block','model']):
    for era,ds in [('2019-22',a[a.target_end.dt.year<2023]),('2023-25',a[a.origin.dt.year>=2023])]:
        sub.append([*key,era,len(ds),ds.err.mean(),ds.actual.mean(),ds.pred.mean()])
pd.DataFrame(sub,columns=['block','model','era','n','MAE','actual_mean','predicted_mean']).to_csv(P/'neural_rollout_subperiods.csv',index=False)
w=f13.pivot(index='origin',columns=['block','model'],values='err')
deltas=[]
for name in ('RNN','LSTM'):
    dif=w[('Full with macro and BTC',name)]-w[('Seven with WTI',name)]
    deltas.append([name,dif.mean(),*ci(dif)])
delta=pd.DataFrame(deltas,columns=['model','MAE_full_minus_WTI','lo','hi'])
delta.to_csv(P/'neural_rollout_added_macro.csv',index=False)
pl=pd.DataFrame(placebo,columns=['inputs','model','h','pretest_network_average','MAE_dynamic','MAE_frozen_network_average','delta','lo','hi'])
pl.to_csv(P/'neural_rollout_constant_check.csv',index=False)
print(pl.query("h==13 and inputs=='Full with macro and BTC'").round(4).to_string(index=False))
print(delta.round(4).to_string(index=False))
print(q.pivot(index=['inputs','method','model'],columns='h',values='MAE').round(4).to_string())
print(q[q.h.eq(13)].round(4).to_string(index=False))
print('Baseline MAEs')
for key in [('fixed','Zero return'),('fixed','Fitted historical mean'),('rolling 209-week 4-week refit','Fitted historical mean'),('fixed','Macro and BTC VAR(1)')]:
    gg=cmp[(cmp.scheme==key[0])&(cmp.model==key[1])]
    print(key,gg.assign(e=(gg.actual_cumulative-gg.forecast_cumulative).abs()).groupby('horizon').e.mean().round(4).to_dict())
fig,axs=plt.subplots(1,2,figsize=(10.6,4.8),sharey=True,layout='constrained')
colors={'RNN':'#a46937','LSTM':'#457789'}
for a,method in zip(axs,['Direct','Recursive']):
    for (label,kind),v in q[q.method.eq(method) & q.inputs.isin(['Gold only','Full with macro and BTC'])].groupby(['inputs','model']):
        a.plot(v.h,v.delta_fixed_mean,marker='o',color=colors[kind],ls='-' if label.startswith('Full') else ':',label=kind+' | '+('Full inputs' if label.startswith('Full') else 'Gold only'))
    a.axhline(0,color='#333333',lw=.8);a.set(title=method,xlabel='Horizon (weeks)',xticks=H)
axs[0].set_ylabel('MAE minus fixed historical-mean MAE (percentage points)')
axs[1].legend(frameon=False,fontsize=8)
fig.suptitle('RNN and LSTM on the same 353 forecast origins')
fig.savefig(P/'neural_rollout.png',dpi=160)
