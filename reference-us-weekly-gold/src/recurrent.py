"""Small NumPy RNN and LSTM for one-week-ahead gold return and magnitude."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
P=Path(__file__).resolve().parents[1]/'results'
D=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
W=13
SEEDS=(71,72,73,74,75)
def init(kind,d,seed,outputs=None):
    rng=np.random.default_rng(seed); h=8 if kind=='RNN' else 5
    k=1 if kind=='RNN' else 4
    b=np.zeros(k*h)
    if k==4:b[h:2*h]=1.
    return [rng.normal(size=(d+h,k*h))*np.sqrt(2/(d+h+k*h)),b,
            rng.normal(size=h if outputs is None else (h,outputs))*np.sqrt(1/h),np.zeros(1 if outputs is None else outputs)]
def forward(V,x,kind):
    a,b,w,c0=V;n,t,d=x.shape;h=len(w)
    s=np.zeros((n,h));c=s.copy();hist=[]
    for j in range(t):
        z=np.concatenate([x[:,j],s],axis=1)
        g=z@a+b
        if kind=='RNN':
            s=np.tanh(g);hist.append((z,s))
        else:
            i,f,o,gg=np.split(g,4,axis=1)
            i,f,o,v=expit(i),expit(f),expit(o),np.tanh(gg)
            last=c;c=f*c+i*v;s=o*np.tanh(c)
            hist.append((z,i,f,o,v,last,c,s))
    return s@w+(c0[0] if w.ndim==1 else c0),hist
def loss_grad(V,x,y,kind):
    a,b,w,c0=V;pred,H=forward(V,x,kind);dy=2*(pred-y)/y.size
    dw=H[-1][-1].T@dy
    if w.ndim==1:d0=np.array([sum(dy)]);ds=dy[:,None]*w
    else:d0=dy.sum(0);ds=dy@w.T
    dc=np.zeros_like(ds);da=np.zeros_like(a);db=np.zeros_like(b);d=x.shape[-1]
    for r in H[::-1]:
        if kind=='RNN':
            z,s=r;dg=ds*(1-s*s)
        else:
            z,i,f,o,v,prev,c,s=r;tc=np.tanh(c);dc=dc+ds*o*(1-tc*tc)
            dg=np.concatenate([dc*v*i*(1-i),dc*prev*f*(1-f),ds*tc*o*(1-o),dc*i*(1-v*v)],axis=1)
            dc=dc*f
        da+=z.T@dg;db+=dg.sum(0);ds=dg@a[d:].T
    return np.mean((pred-y)**2),[da,db,dw,d0]
def check_gradient():
    rng=np.random.default_rng(51);x=rng.normal(size=(4,3,2));y=rng.normal(size=4)
    for kind in ('RNN','LSTM'):
        v=init(kind,2,11);_,g=loss_grad(v,x,y,kind)
        for ar,gr in zip(v,g):
            for j in (0,ar.size//2,ar.size-1):
                old=ar.flat[j];ar.flat[j]=old+1e-5
                a=np.mean((forward(v,x,kind)[0]-y)**2);ar.flat[j]=old-1e-5
                b=np.mean((forward(v,x,kind)[0]-y)**2);ar.flat[j]=old
                assert np.isclose((a-b)/2e-5,gr.flat[j],atol=1e-7)
check_gradient()
def nn(kind,x,y,seed,epochs,watch=None):
    V=init(kind,x.shape[-1],seed,None if y.ndim==1 else y.shape[1]); mom=[np.zeros_like(v) for v in V];v2=[m.copy() for m in mom]
    rng=np.random.default_rng(seed+53); step=0; log={}
    for ep in range(1,epochs+1):
        ix=rng.permutation(len(x))
        for st in range(0,len(x),32):
            j=ix[st:st+32];_,G=loss_grad(V,x[j],y[j],kind);step+=1
            for k,(v,g) in enumerate(zip(V,G)):
                if k==0 or k==2:g=g+1e-3*v
                mom[k]=.9*mom[k]+.1*g;v2[k]=.999*v2[k]+.001*g*g
                v-=.003*(mom[k]/(1-.9**step))/(np.sqrt(v2[k]/(1-.999**step))+1e-8)
        if watch is not None and ep in watch:
            log[ep]=[v.copy() for v in V]
    return V,log
def data(f,t):
    raw=D[f].to_numpy()
    # All models with identical information: signed and absolute lagged features.
    raw=np.concatenate([raw,abs(raw)],axis=1)
    target=D.GLD.to_numpy()
    if t=='magnitude':target=abs(target)
    xx=np.stack([raw[i-W:i] for i in range(W,len(raw))]);yy=target[W:];dt=D.index[W:]
    tr=dt<'2016';va=(dt>='2016')&(dt<'2019');pre=dt<'2019';te=~pre
    assert np.all(dt[te]==D.index[D.index>='2019'])
    return xx,yy,dt,tr,va,pre,te
def scaled(x,y,t):
    X=x[t].reshape(-1,x.shape[-1]); mu,sd=X.mean(0),X.std(0)
    m,s=y[t].mean(),y[t].std()
    return (x-mu)/sd,(y-m)/s,m,s
def ridge(x,y,t,a):
    Z=x.reshape(len(x),-1)
    z=Z[t];mu=z.mean(0);yc=y[t]-y[t].mean()
    v=np.linalg.solve((z-mu).T@(z-mu)+a*np.eye(z.shape[1]),(z-mu).T@yc)
    return (Z-mu)@v+y[t].mean()
def ci(e):
    n=len(e);k=8;rng=np.random.default_rng(6)
    i=(rng.integers(0,n,(3000,int(np.ceil(n/k)),1))+np.arange(k))%n
    return np.quantile(e[i.reshape(len(i),-1)[:,:n]].mean(1),[.025,.975])
if __name__=="__main__":
    rows=[]; pred=[]; seedlog=[]
    for goal in ('signed','magnitude'):
        for f,feat in [('gold',['GLD']),('all',['GLD','GDX','SLV','DXY','TIPS','SP500'])]:
            x,y,dt,tr,va,pre,te=data(feat,goal)
            fix=(lambda a: np.maximum(a,0.)) if goal=='magnitude' else (lambda a:a)
            x1,y1,mu,s=scaled(x,y,tr);x2,y2,mu2,s2=scaled(x,y,pre)
            base=x[:,: ,0].__abs__().mean(1) if goal=='magnitude' else np.zeros(len(x))
            aa=min((1,10,100,1000),key=lambda a:np.mean(abs(fix(ridge(x1,y1,tr,a)[va]*s+mu)-y[va])))
            result={'simple baseline':base[te],'ridge':fix(ridge(x2,y2,pre,aa)[te]*s2+mu2)}
            for kind in ('RNN','LSTM'):
                candidates=[10,20,40,60]; pls=[]
                for seed in SEEDS:
                    _,models=nn(kind,x1[tr],y1[tr],seed,max(candidates),candidates)
                    epoch=min(candidates,key=lambda ep:np.mean(abs(fix(forward(models[ep],x1[va],kind)[0]*s+mu)-y[va])))
                    params,_=nn(kind,x2[pre],y2[pre],seed,epoch)
                    p=fix(forward(params,x2[te],kind)[0]*s2+mu2);pls.append(p)
                    seedlog.append([goal,f,kind,seed,epoch,np.mean(abs(p-y[te]))])
                result[kind]=np.mean(pls,axis=0)
            for name,p in result.items():
                e=abs(y[te]-p); delta=e-abs(y[te]-result['simple baseline'])
                rows.append([goal,f,name,len(e),e.mean(),delta.mean(),*ci(delta)])
                pred.append(pd.DataFrame({'week':dt[te],'target':goal,'features':f,'model':name,'actual':y[te],'forecast':p}))
        # Matched-date changes from adding the other five series, holding model fixed.
    scores=pd.DataFrame(rows,columns=['target','features','model','n','MAE','delta','lo','hi'])
    scores.to_csv(P/'recurrent_scores.csv',index=False)
    pd.DataFrame(seedlog,columns=['target','features','model','seed','chosen_epoch','MAE']).to_csv(P/'recurrent_seeds.csv',index=False)
    pd.concat(pred).to_csv(P/'recurrent_forecasts.csv',index=False)
    print(scores.round(5).to_string(index=False))
    for (t,m),d in pd.concat(pred).groupby(['target','model']):
        w=d.pivot(index='week',columns='features',values='forecast')
        y=d.groupby('week').actual.first()
        delta=abs(w['all']-y)-abs(w.gold-y)
        if m!='simple baseline':print('increment all vs gold',t,m,round(delta.mean(),5),ci(delta.to_numpy()).round(5))
