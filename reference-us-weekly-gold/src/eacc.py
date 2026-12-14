import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import chi2
O=Path(__file__).resolve().parent
def ac(x,k):
 x=np.asarray(x);x=x-x.mean()
 return float(x[k:]@x[:-k]/(x@x))
def lagmat(x,p):
 return np.concatenate([x[p-j:len(x)-j] for j in range(1,p+1)],axis=1)
def esacf(z,P=4,Q=6):
 x=np.asarray(z,dtype=float);x=x-x.mean()
 N=P+Q+1
 mat=np.zeros((N+1,N))
 for p in range(1,N+1):mat[:p,p-1]=np.linalg.lstsq(lagmat(x[:,None],p),x[p:],rcond=None)[0]
 A=np.empty((P+1,Q+1))
 for j in range(1,Q+2):
  u=mat[:,:-1].copy()
  for i in range(u.shape[1]):
   old=mat[:,i]
   aux=np.r_[-1.,old[:-1]]
   u[:,i]=mat[:,i+1]-aux*(mat[i+1,i+1]/mat[i,i])
   u[i+1,i]=0.
  mat=u
  A[0,j-1]=ac(x,j)
  for p in range(1,P+1):
   res=x[p:]-lagmat(x[:,None],p)@mat[:p,p-1]
   A[p,j-1]=ac(res,j)
 b=2/np.sqrt(len(x)-np.arange(P+1)[:,None]-np.arange(1,Q+2)[None,:])
 return A,np.where(abs(A)>b,'x','o')
def reverseQ(x,L):
 y=x-x.mean(axis=0); n,k=y.shape
 G0=y.T@y/(n-1)
 iv=np.linalg.inv(G0)
 m=[]
 for lag in range(1,L+1):
  g=y[lag:].T@y[:-lag]/(n-1)
  m.append(n*n*np.trace(g.T@iv@g@iv)/(n-lag))
 t=np.array(m)[::-1].cumsum()[::-1]
 return chi2.sf(t,k*k*np.arange(L,0,-1))
def eccm(z,P=4,Q=6):
 x=np.asarray(z,dtype=float);x=x-x.mean(axis=0)
 table=np.empty((P+1,Q+1))
 table[0,:]=reverseQ(x,Q+1)
 for p in range(1,P+1):
  y=x[p:]; base=lagmat(x,p); zreg=base.copy()
  beta=np.linalg.lstsq(zreg,y,rcond=None)[0]
  res=y-zreg@beta
  table[p,0]=reverseQ(res,Q+1)[0]
  for q in range(1,Q+1):
   # Vector lag blocks plus successive lagged residual regressors.
   y=y[1:]; zreg=np.c_[zreg[1:,:base.shape[1]],zreg[:-1,base.shape[1]:],res[:-1]]
   beta=np.linalg.lstsq(zreg,y,rcond=None)[0]
   w=y-zreg[:,:base.shape[1]]@beta[:base.shape[1],:]
   res=y-zreg@beta
   table[p,q]=reverseQ(w,Q+1)[q]
 return table
