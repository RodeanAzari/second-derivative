import numpy as np
from scipy.stats import norm
def fit(X,y,l2=1.0,it=30):
    """Logit with intercept, tiny ridge on slopes of standardised inputs."""
    m,s=X.mean(0),X.std(0)+1e-9; Z=np.c_[np.ones(len(X)),(X-m)/s]; b=np.zeros(Z.shape[1]); R=np.diag([1e-6]+[l2]*(Z.shape[1]-1))
    for _ in range(it):
        p=1/(1+np.exp(-Z@b)); W=np.maximum(p*(1-p),1e-6); st=np.linalg.solve((Z*W[:,None]).T@Z+R,Z.T@(y-p)-R@b); b+=np.clip(st,-3,3)
        if abs(st).max()<1e-8: break
    return lambda Q: 1/(1+np.exp(-np.c_[np.ones(len(Q)),(Q-m)/s]@b))
def ll(y,p): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
def hac_t(d,lag):
    d=np.asarray(d,float); u=d-d.mean(); n=len(d); v=u@u/n+2*sum((1-k/(lag+1))*(u[k:]@u[:-k])/n for k in range(1,min(lag,n-1)+1)); return d.mean()/np.sqrt(v/n) if v>0 else np.nan
def dm(base,new,lag): t=hac_t(base-new,lag); return t,norm.sf(t)   # one-sided: new has lower loss
