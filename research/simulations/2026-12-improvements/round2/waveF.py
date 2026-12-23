# Wave F: log realised variance of the S&P 500 over the next 21/63 days; weekly, scored 1945-99, refitted each January
from waves import *; from lib import *
I=load(); d=I['days']; px=I['px']; r=np.r_[0,np.diff(np.log(px))]; n=len(r); wk=np.flatnonzero(np.r_[d.to_period('W-SUN')[1:]!=d.to_period('W-SUN')[:-1],True]); wk=wk[wk>=260]; yr=d.year.to_numpy()[wk]
def rm(x,k): c=np.r_[0,np.cumsum(x)]; o=np.full(n,np.nan); o[k-1:]=(c[k:]-c[:-k])/k; return o
def fw(x,h): c=np.r_[0,np.cumsum(x)]; o=np.full(n,np.nan); o[:n-h]=(c[1+h:]-c[1:n-h+1])/h; return o
lg=lambda x: np.log(np.maximum(x,1e-8)); V=r*r; ew=lfilt(V,.94,V[1:64].mean()); dd=(1-pd.Series(px)/pd.Series(px).rolling(252).max()).to_numpy()
own=np.c_[lg(rm(V,5)),lg(rm(V,21)),lg(rm(V,252))][wk]; J=I['ind']**2; iv=lg(np.r_[np.nan,rm(J.mean(1),21)[:-1]])[wk]
IX=np.stack([np.c_[lg(rm(J[:,j],5)),lg(rm(J[:,j],21)),lg(rm(J[:,j],252))][wk] for j in range(J.shape[1])])
def ols(X,y): return np.linalg.lstsq(np.c_[np.ones(len(X)),X],y,rcond=None)[0]
for h in (21,63):
    rv=fw(V,h)[wk]; y=lg(rv); IY=np.stack([lg(fw(J[:,j],h))[wk] for j in range(J.shape[1])]); end=np.minimum(wk+h,n-1); N=len(wk); F={k:np.full(N,np.nan) for k in ('HAR','pooled','+industry','+drawdown')}
    Xs={'HAR':own,'+industry':np.c_[own,iv],'+drawdown':np.c_[own,dd[wk]]}
    for Y in range(1945,2000):
        tr=(d.year.to_numpy()[end]<Y)&~np.isnan(y)&~np.isnan(iv); te=(yr==Y)&~np.isnan(y)
        if not te.any(): continue
        for k,X in Xs.items(): b=ols(X[tr],y[tr]); res=y[tr]-np.c_[np.ones(tr.sum()),X[tr]]@b; F[k][te]=np.exp(np.c_[np.ones(te.sum()),X[te]]@b)*np.exp(res).mean()
        XX=np.concatenate([own[tr][None],IX[:,tr]]); YY=np.concatenate([y[tr][None],IY[:,tr]]); a=XX-XX.mean(1,keepdims=True); q=YY-YY.mean(1,keepdims=True); b=np.linalg.lstsq(a.reshape(-1,3),q.ravel(),rcond=None)[0]; f=lambda X: y[tr].mean()+(X-own[tr].mean(0))@b; F['pooled'][te]=np.exp(f(own[te]))*np.exp(y[tr]-f(own[tr])).mean()
    F['average']=np.mean([F[k] for k in ('HAR','pooled','+industry','+drawdown')],0); F['EWMA']=ew[wk]; m=~np.isnan(F['HAR']); Q={k:(lambda z:z-np.log(z)-1)(np.maximum(rv[m],1e-8)/v[m]) for k,v in F.items()}
    print(f'{h} days, {m.sum()} weeks'); 
    for k,q in Q.items():
        print(f"  {k:10} QLIKE {q.mean():.4f}  vs EWMA t,p {np.round(dm(Q['EWMA'],q,h//5+1),4) if k!='EWMA' else ''}  vs HAR {np.round(dm(Q['HAR'],q,h//5+1),4) if k not in('HAR','EWMA') else ''}  halves",[round(float(q[(yr[m]>=a)&(yr[m]<=b)].mean()),3) for a,b in((1945,1969),(1970,1999))])
