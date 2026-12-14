from scipy.signal import lfilter
from scipy.optimize import minimize, minimize_scalar
import numpy as np

def ar_radius(a):
    p=len(a)
    if p==0:return 0.
    m=len(a[0])
    K=np.zeros((p*m,p*m));K[:m]=np.hstack(a)
    if p>1:K[m:,:-m]=np.eye((p-1)*m)
    return max(abs(np.linalg.eigvals(K)))
def ma_invertible(v,minimum=1.001):
    return np.all(abs(np.polynomial.polynomial.polyroots(np.r_[1.,v]))>minimum)
def ev(x,p,q,n,burn=12,ma_minimum=1.001,ar_max=.999):
    Y=x[p:]
    Z=np.column_stack([np.ones(len(Y))]+[x[p-i:len(x)-i] for i in range(1,p+1)])
    T=slice(burn-p,n-p)
    def run(ma,details=False):
        if not ma_invertible(ma,ma_minimum):return 1e8
        filt=np.r_[1.,ma]
        y=lfilter([1],filt,Y,axis=0);w=lfilter([1],filt,Z,axis=0)
        b=np.linalg.lstsq(w[T],y[T],rcond=None)[0]
        m=x.shape[1];a=[b[1+i*m:1+(i+1)*m].T for i in range(p)]
        rad=ar_radius(a)
        if rad>=ar_max:return 1e8
        e=y-w@b
        S=e[T].T@e[T]/len(e[T])
        sign,logdet=np.linalg.slogdet(S)
        if sign<=0:return 1e8
        if details:return logdet,b,e,rad
        return logdet
    success=True
    if q==0:ma=np.empty(0)
    if q==1:
        r=minimize_scalar(run,bounds=(-.94,.94),method='bounded');ma=np.array([r.x]);success=r.success
    if q==2:
        starts=[[0.,0.],[.25,0.],[-.25,0.],[0.,.25],[0.,-.25]]
        rr=[minimize(run,start,method='Powell',bounds=[(-.94,.94)]*2,options={'maxiter':150}) for start in starts]
        rv=[r for r in rr if r.success and r.fun<1e7]
        if not rv:return None
        r=min(rv,key=lambda z:z.fun);ma=r.x;success=r.success
    ans=run(ma,True)
    if not isinstance(ans,tuple) or not success:return None
    logdet,b,e,rad=ans
    return logdet,e,ma,rad
