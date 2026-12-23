import sys; sys.path.insert(0,'/tmp/claude-1000/s/019489790253/scratchpad')
import numpy as np, pandas as pd, time
from concurrent.futures import ProcessPoolExecutor
from bench import *
PH=[.7,.875,.9148,.9314,.95,.9631,.9695,.979,.9831,.9906,.994,.9983,.9991]
def one(a):
    kind,seed,mc=a
    rng=np.random.default_rng(seed); phi=float(rng.choice(PH)); n=1044; N=520+n
    st=float(rng.uniform(.2,1.0)) if kind=='signal' else 0.
    raw=ss.regime_null(N+52,phi,rng) if kind=='regime' else ss.ar1(N+52,phi,rng)
    lp=ss.market(raw if kind=='signal' else np.zeros(N+52),st,rng)
    y=ss.drop_labels(lp,N)[520:]; x=expanding_percentile(pd.Series(raw[:N])).to_numpy()[520:]
    if len(np.unique(y))<2: return None
    c=contrast(y); rx=ranks(x); pa=cos_sf(c@rx,cos_amps(c,rx)); pm=np.nan
    if mc:
        s=np.concatenate([fast_iaaft(x,250,rng) for _ in range(mc//250)])
        ux,inv=np.unique(x,return_inverse=True); lut=np.zeros(len(ux)); lut[inv]=rx
        pm=tail_p(auc(y,x),.5+lut[np.searchsorted(ux,s)]@c/n)
    return kind,phi,auc(y,x),pa,pm
if __name__=='__main__':
    jobs=[(k,10_000*i+j,2000) for i,(k,m) in enumerate((('ar1',120),('regime',60),('signal',180))) for j in range(m)]
    jobs+=[(k,900_000+100_000*i+j,0) for i,(k,m) in enumerate((('ar1',12000),('regime',6000))) for j in range(m)]
    t=time.time()
    with ProcessPoolExecutor(8) as ex: r=[v for v in ex.map(one,jobs,chunksize=8) if v]
    d=pd.DataFrame(r,columns='kind phi auc pa pm'.split()); m=d[d.pm.notna()]
    z=np.log10(m.pa.clip(1e-6))-np.log10(m.pm.clip(1e-6))
    print('compared',len(m),'corr p',np.corrcoef(m.pa,m.pm)[0,1].round(4),'mean |dp|',(m.pa-m.pm).abs().mean().round(4),'max',(m.pa-m.pm).abs().max().round(3))
    print('by phi mean dp (analytic-mc):'); print((m.pa-m.pm).groupby(m.phi).agg(['mean','std','size']).round(3).T.to_string())
    q=m[m.pm<.05]; print('p_mc<.05:',len(q),'median ratio pa/pm',(q.pa/q.pm).median().round(2),'IQR',(q.pa/q.pm).quantile([.25,.75]).round(2).tolist())
    print('decision disagreement at .05: %.3f, at .0062: %.3f'%(((m.pa<.05)!=(m.pm<.05)).mean(),((m.pa<.0062)!=(m.pm<.0062)).mean()))
    b=d[d.pm.isna()]
    for k,g in b.groupby('kind'): print('SIZE',k,len(g),{a:round(float((g.pa<a).mean()),4) for a in (.1,.05,.01,.0062,.00135)})
    b=b.assign(hi=b.phi>=.98)
    for k,g in b.groupby('hi'): print('SIZE phi>=.98' if k else 'SIZE phi<.98',len(g),{a:round(float((g.pa<a).mean()),4) for a in (.1,.05,.01,.0062)})
    print('secs',round(time.time()-t))
