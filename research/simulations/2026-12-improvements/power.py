import sys; sys.path.insert(0,'/tmp/claude-1000/s/019489790253/scratchpad')
from bench import *
from concurrent.futures import ProcessPoolExecutor
def P(x,c):
    r=ranks(x); return cos_sf(c@r,cos_amps(c,r),1024)
def W(seed):
    rng=np.random.default_rng(seed); n=1044*4; L=ss.ar1(n+52,.97,rng); lp=ss.market(L,.45,rng); L=L[:n]
    rho=.6; U=[rho*L+.8*ss.ar1(n,.97,rng) for _ in range(12)]; Z=[ss.ar1(n,.97,rng) for _ in range(30)]
    f=np.lib.stride_tricks.sliding_window_view
    o={}; r=np.diff(lp); y=ss.drop_labels(lp,n)
    for yrs in (20,50,74):
        m=52*yrs; c=contrast(y[:m])
        if not c.any(): return None
        o[f'1 weak, {yrs}y']=P(U[0][:m],c)
        for k in (3,6,12): o[f'mean of {k} weak, {yrs}y']=P(np.mean(U[:k],0)[:m],c)
        o[f'6 weak + 30 useless, {yrs}y']=P((np.sum(U[:6],0)+np.sum(Z,0))[:m],c)
    o['_auc1']=auc(y,U[0]); o['_auc6']=auc(y,np.mean(U[:6],0)); o['_aucdil']=auc(y,np.sum(U[:6],0)+np.sum(Z,0))
    m=1040
    for h in (4,13,26,52):
        w=f(lp[1:n+h],h); dd=np.minimum(w.min(1)-lp[:n],0)[:m]; rv=np.sqrt((f(r[:n+h-1],h)**2).mean(1))[:m]
        th=np.log(.9)*np.sqrt(h/52); b=(dd<=th).astype(float)
        if len(np.unique(b))>1: o[f'h={h}w drop label, 20y']=P(U[0][:m],contrast(b))
        for nm,v in (('depth',-dd),('vol',rv)):
            q=ranks(v); q=q-q.mean(); o[f'h={h}w {nm} (continuous), 20y']=P(U[0][:m],q/np.abs(q).sum())
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex: d=pd.DataFrame([v for v in ex.map(W,range(500),chunksize=5) if v])
    a=d.filter(regex='^_'); print(len(d),'worlds; mean AUC',a.mean().round(3).to_dict())
    d=d.drop(columns=a.columns); print(pd.DataFrame({'p<.05':(d<.05).mean(),'p<.0062':(d<.0062).mean(),'p<.001':(d<.001).mean()}).round(2).to_string())
