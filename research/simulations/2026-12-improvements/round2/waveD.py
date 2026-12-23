# Wave D: month-ends 1931-99, all 49 industries where present; worst fall over next 63/252 days, absolute and relative to the market
from waves import *; from lib import *
I=load(); d=I['days']; A=I['allind'].to_numpy(); M=np.nan_to_num(I['allmkt'].to_numpy()); n,m=A.shape; me=np.flatnonzero(np.r_[d.month[1:]!=d.month[:-1],True]); me=me[(d.year[me]>=1931)]
lA=np.log1p(A); lm=np.log1p(M); rows=[]; T={k:[] for k in ('abs63','abs252','rel63','rel252')}
for e in me:
    if e<504 : continue
    w=A[e-252:e]; ok=~np.isnan(A[e-504:e]).any(0)    # through the previous day (trading day after rule)
    c=np.where(np.isnan(lA[e-504:e]),0,lA[e-504:e]); mm=lm[e-504:e]; rel=np.cumsum(c-mm[:,None],0)
    mk=M[e-252:e]; b=np.array([np.cov(w[:,j],mk)[0,1]/mk.var(ddof=1) if ok[j] else np.nan for j in range(m)])
    P=dict(vol=w.std(0),beta=b,runup2y=rel[-1],mom12_1=c[-252:-21].sum(0),mom_neg=-c[-252:-21].sum(0),reldd=-(rel[-1]-rel[-252:].max(0)))
    for h in (63,252):
        if e+h>=n: continue
        f=np.cumsum(np.nan_to_num(lA[e+1:e+1+h]),0); r=f-np.cumsum(lm[e+1:e+1+h])[:,None]; good=ok&~np.isnan(A[e+1:e+1+h]).any(0)
        for kind,z in (('abs',f),('rel',r)):
            y=-np.minimum(z.min(0),0); rec={'t':d[e],'target':f'{kind}{h}'}
            for k,v in P.items():
                a,q=ranks(v[good]),ranks(y[good]); rec[k]=np.corrcoef(a,q)[0,1]
                if kind=='rel' and h==252: hit=(1-np.exp(-y[good]))>=.2; o=np.argsort(v[good]); f5=max(1,good.sum()//5); rec[k+'_top']=hit[o[-f5:]].mean(); rec[k+'_bot']=hit[o[:f5]].mean()
            rows.append(rec)
D=pd.DataFrame(rows); D.to_pickle(H/'waveD.pkl')
for t,g in D.groupby('target'):
    lag=int(t[3:])//21; print(t,len(g),"undefined months",int(g.vol.isna().sum()),{k:(round(g[k].mean(),3),round(hac_t(g[k].dropna(),lag),1)) for k in ('vol','beta','runup2y','mom12_1','reldd')})
g=D[D.target=='rel252']; print('share falling 20% vs market, top/bottom fifth',{k:(round(g[k+'_top'].mean(),2),round(g[k+'_bot'].mean(),2)) for k in ('vol','beta','runup2y','mom12_1','reldd')}); print('by era, vol rank corr rel252',g.groupby(g.t.dt.year//10*10).vol.mean().round(2).to_dict())
