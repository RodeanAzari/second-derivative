"""sim.py real | sim.py <garch|boot> <seed> <seconds> [m3]: simulated markets with no predictability.
Real closes to 1949, simulated from 1950 on the same calendar; project transforms, labels, discovery window."""
from common import *; import time
from second_derivative.indicators.registry import apply_transform, input_series
I=pickle.load(open(H/'inputs.pkl','rb')); G=I['grid']; gi=pd.DatetimeIndex(G); D=disc(G)
px=I['data']['prices:^GSPC'].dropna(); px.index=pd.DatetimeIndex(px.index); vol=I['data']['prices:^GSPC:volume']; vol.index=pd.DatetimeIndex(vol.index)
y10=I['data']['fred:DGS10']; y10.index=pd.DatetimeIndex(y10.index)
pos=px.index.searchsorted(gi,side='right')-1; k0=int(px.index.searchsorted(pd.Timestamp('1950-01-01')))
lr=np.diff(np.log(px.to_numpy())); post=lr[k0-1:]; dv=np.diff(np.log(vol.reindex(px.index).to_numpy()))[k0-1:]
st=np.sqrt(pd.Series(post**2).ewm(halflife=20).mean().shift(1).bfill().to_numpy()); z=post/st; z=(z-z.mean())/z.std()
def draw(kind,rng):
    n=len(post)
    if kind=='boot':  # stationary bootstrap of (return, volume change), mean block 21 days
        new=rng.random(n)<1/21; new[0]=True; s=rng.integers(0,n,n); idx=np.empty(n,int)
        for i in range(n): idx[i]=s[i] if new[i] else (idx[i-1]+1)%n
        r=post[idx]; v=np.nan_to_num(dv[idx])
    else:             # GJR-GARCH, resampled innovations: constant mean, volatility clusters only
        a,g,b=.04,.07,.915; v0=post.var(); w=v0*(1-a-g/2-b); e=z[rng.integers(0,n,n)]; h=v0; r=np.empty(n)
        for i in range(n): q=e[i]*h**.5; r[i]=q; h=w+(a+g*(q<0))*q*q+b*h
        r=r+post.mean(); v=np.nan_to_num(dv[rng.integers(0,n,n)])
    c=px.to_numpy().copy(); c[k0:]=c[k0-1]*np.exp(np.cumsum(r)); vv=vol.reindex(px.index).to_numpy().copy(); vv[k0:]=1e6*np.exp(np.cumsum(v-v.mean()))
    return pd.Series(c,index=px.index),pd.Series(vv,index=px.index)
def feats(c,v):
    data={'prices:^GSPC':c,'prices:^GSPC:volume':v,'fred:DGS10':y10}; out={}
    for i,s in I['specs'].items():
        full=apply_transform(s.transform,input_series(s,data),data).dropna(); p=pd.DatetimeIndex(full.index)
        k=p.searchsorted(gi,side='right')-1; ok=k>=0; kk=np.clip(k,0,None); val=np.where(ok,full.to_numpy()[kk],np.nan)
        ok&=np.asarray(p[kk]>=p[0]+pd.DateOffset(months=s.min_history_months)); a=full.to_numpy(); pc=np.full(len(gi),np.nan)
        for w in np.flatnonzero(ok&D): h=a[:kk[w]+1]; q=a[kk[w]]; b=np.count_nonzero(h<q); e=np.count_nonzero(h==q); pc[w]=100*(b+.5*e)/len(h)
        out[i]=(val,pc)
    return out
def labels(c): return {'bottoming':L.bottoming_label(c).to_numpy()[pos],'rebound':L.rebound_label(c).to_numpy()[pos]}
def cf(x,y):
    xs,ys=sc._run(x,y,D); ok=~np.isnan(ys); return auc(ys[ok],xs[ok])
def spells(y): h=y[D&~np.isnan(y)]==1; return int((h&~np.r_[False,h[:-1]]).sum())
def one(c,v,m3=None):
    f,y,rows=feats(c,v),labels(c),[]
    for ind,score in TESTS:
        yy=y[score]; n=spells(yy)
        if n<sc.MIN_EVENTS: continue
        s=I['specs'][ind].feeds[score]; val,pc=f[ind]
        x=pc if s==1 else 100-pc; row=dict(ind=ind,score=score,n=n,base=np.nanmean(yy[D]))
        row['auc']=cf(x,yy)
        if ind in('coppock_curve','follow_through_day'):
            fl=np.where(np.isnan(pc),np.nan,val)*s
            row['auc_flag']=cf(fl,yy)
        if m3 and (ind,score) in (('coppock_curve','rebound'),('mood_safe_haven','bottoming')):
            xs,ys=sc._run(x,yy,D); row['p_m3']=sc._m3(xs,ys,199,m3,50)[1]
        rows.append(row)
    return rows
if __name__=='__main__':
    if sys.argv[1]=='real':
        f=feats(px,vol)
        for i,(v,p) in I['ref'].items():
            a,b=p.to_numpy(),f[i][1]; print(i,'max pct diff vs pipeline',np.nanmax(np.abs(a-b)[D]),'nan mismatch',int((np.isnan(a)!=np.isnan(b))[D].sum()))
        r=pd.DataFrame(one(px,vol)); print(r.round(5).to_string()); r.to_pickle(H/'real.pkl')
    else:
        kind,seed,secs=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); rng=np.random.default_rng([seed,hash(kind)%7 if 0 else {'garch':1,'boot':2}[kind]]); m3=rng if len(sys.argv)>4 else None
        t=time.time(); out=[]; m=0
        while time.time()-t<secs:
            for r in one(*draw(kind,rng),m3): out.append(dict(kind=kind,mkt=f'{seed}-{m}',**r))
            m+=1
        pd.DataFrame(out).to_pickle(H/f'out_{kind}_{seed}.pkl'); print(kind,seed,m,'markets',round(time.time()-t),'s')
