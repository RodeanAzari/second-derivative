"""Synthetic data only. Compare the current M3 test with (a) a faster identical-idea IAAFT and
(b) the analytic random-phase null (sum of independent cosines)."""
import time, numpy as np, pandas as pd
from scipy import stats
from scipy.special import j0
from second_derivative.validation import simulation_study as ss
from second_derivative.validation.metrics import auc, ranks
from second_derivative.validation.surrogates import iaaft, tail_p
from second_derivative.indicators.normalize import expanding_percentile

def fast_iaaft(x, reps, rng, iters=50, tol_same=True):
    n=len(x); sx=np.sort(x); amp=np.abs(np.fft.rfft(x))
    cur=rng.permuted(np.broadcast_to(x,(reps,n)),axis=1); rows=np.arange(reps)[:,None]
    prev=None; rk=np.empty((reps,n),dtype=np.int64); ar=np.broadcast_to(np.arange(n),(reps,n))
    active=np.arange(reps); out=np.empty((reps,n))
    for _ in range(iters):
        f=np.fft.rfft(cur,axis=1); a=np.abs(f); a[a==0]=1
        cur=np.fft.irfft(f/a*amp,n=n,axis=1)
        o=np.argsort(cur,axis=1)
        new=np.empty_like(cur); np.put_along_axis(new,o,np.broadcast_to(sx,cur.shape),axis=1)
        cur=new
        if prev is not None:
            same=(o==prev).all(axis=1)
            if same.any():
                out[active[same]]=cur[same]; keep=~same; active=active[keep]; cur=cur[keep]; o=o[keep]
                if len(active)==0: return out
        prev=o
    out[active]=cur
    return out

def contrast(y):
    """AUC-0.5 = c @ rank / n with c = +1/n1 on events, -1/n0 on non-events, 0 unknown."""
    ok=~np.isnan(y); c=np.zeros(len(y)); n1=(y[ok]==1).sum(); n0=(y[ok]==0).sum()
    c[ok&(y==1)]=1/n1; c[ok&(y==0)]=-1/n0
    return c

def cos_amps(c, r):
    n=len(r); C=np.fft.rfft(c); R=np.fft.rfft(r-r.mean())
    a=2*np.abs(C*np.conj(R))/n; a[0]=0
    if n%2==0: a[-1]/=2
    return a[1:]

def cos_sf(t, a, K=4096):
    """P(sum a_k cos U_k >= t), U_k iid uniform, by Gil-Pelaez on the product of J0."""
    s=np.sqrt((a**2).sum()/2); tm=12/s
    u=(np.arange(K)+.5)*tm/K
    phi=np.prod(j0(np.outer(u,a)),axis=1)
    return float(.5-np.sum(np.sin(u*t)*phi/u)*(tm/K)/np.pi)

if __name__=='__main__':
    n=1044; st=ss.Settings()
    rng=np.random.default_rng(1)
    raw=ss.ar1(520+n+522+52,.97,rng); lp=ss.market(np.zeros(len(raw)),0,rng)
    N=520+n+522; y=ss.drop_labels(lp,N)[520:520+n]; x=expanding_percentile(pd.Series(raw[:N])).to_numpy()[520:520+n]
    t=time.perf_counter(); s=np.concatenate([iaaft(x,200,rng,max_iter=50) for _ in range(5)]); t1=time.perf_counter()-t
    t=time.perf_counter(); null=np.array([auc(y,v) for v in s]); t2=time.perf_counter()-t
    t=time.perf_counter(); p=tail_p(auc(y,x),null); t3=time.perf_counter()-t
    print(f'current, 1000 surrogates: iaaft {t1:.2f}s auc {t2:.2f}s tail {t3:.2f}s  p={p:.4f}')
    t=time.perf_counter(); s2=np.concatenate([fast_iaaft(x,200,rng) for _ in range(5)]); f1=time.perf_counter()-t
    t=time.perf_counter(); r2=ranks(x)[np.argsort(np.argsort(x,kind='stable'))*0+np.arange(n)] ; c=contrast(y)
    # ranks of a surrogate = lookup of value -> average rank
    ux,inv=np.unique(x,return_inverse=True); rx=ranks(x); lut=np.zeros(len(ux)); lut[inv]=rx
    null2=.5+lut[np.searchsorted(ux,s2)]@c/n; f2=time.perf_counter()-t
    print(f'fast,    1000 surrogates: iaaft {f1:.2f}s auc {f2:.3f}s  p={tail_p(auc(y,x),null2):.4f}', 'null sd',null.std().round(4),null2.std().round(4))
    chk=np.array([auc(y,v) for v in s2[:50]]); print('fast auc identical:',np.allclose(chk,null2[:50]))
    t=time.perf_counter()
    for _ in range(20): a=cos_amps(c,rx); pa=cos_sf(c@rx,a)
    print(f'analytic: {(time.perf_counter()-t)/20*1e3:.1f} ms  p={pa:.4f}  sd={np.sqrt((a**2).sum()/2)/n:.4f}')
