# Wave B logits (vol alone vs vol + composite, 1945-99) and Wave C event tests, plus placebo and random-phase p
from waves import *; from lib import *
I=load(); res,x=pickle.load(open(H/'waves_real.pkl','rb')); d=I['days']; wk=x['wk']; wd=d[wk]; p,T=x['p'],x['T']; rng=np.random.default_rng(7); out={}
def rp(x_,y):
    ok=np.flatnonzero(~np.isnan(x_)&~np.isnan(y)); a,b=ok[0],ok[-1]+1; xs=pd.Series(x_[a:b]).ffill().to_numpy(); c=contrast(y[a:b]); r=ranks(xs); return float(max(cos_sf(c@r,cos_amps(c,r)),1e-6)),auc(y[a:b],xs)
pl={k:pct(v[wk],wk)[0] for k,v in I['ext'].items() if k.startswith('plac')}
for i in range(10):
    e=rng.normal(size=len(wk)); a=[.9,.97,.99,.995,.998][i%5]; z=np.zeros(len(wk))
    for t in range(1,len(z)): z[t]=a*z[t-1]+e[t]
    pl[f'plac_ar{i}_{a}']=pct(z,wk)[0]
for t,y in T.items():
    for k,v in {**p,**pl}.items(): out['rp',t,k]=rp(v,y)
yr=wd.year.to_numpy(); lagw={k:h//5 for k,(h,_) in TG.items()}; comps=[*COMP,'All','SxF']; rows=[]
for t,y in T.items():
    h=TG[t][0]; end=np.array([d[min(i+h,len(d)-1)].to_datetime64() for i in wk])
    for c in comps:
        A=np.c_[p['vol'],p[c]]; ok=~np.isnan(A).any(1)&~np.isnan(y); P=np.full((len(wk),3),np.nan)
        for Y in range(1945,2000):
            tr=ok&(end<np.datetime64(f'{Y}-01-01')); te=ok&(yr==Y)
            if te.any(): P[te,0]=y[tr].mean(); P[te,1]=fit(A[tr,:1],y[tr])(A[te,:1]); P[te,2]=fit(A[tr],y[tr])(A[te])
        m=~np.isnan(P[:,0]); L_=[ll(y[m],P[m,j]) for j in range(3)]; tt,pv=dm(L_[1],L_[2],lagw[t]); t0,p0=dm(L_[0],L_[1],lagw[t]); rows.append((t,c,L_[0].mean(),L_[1].mean(),L_[2].mean(),tt,pv,p0))
out['B']=pd.DataFrame(rows,columns='target comp base vol vol+comp t p p_vol_vs_base'.split()); print(out['B'].round(4).to_string())
e,st=x['e'],x['st']; rc=[]
for c,ev in x['E'].items():
    y=np.array([b for _,b in ev],float); q=np.searchsorted(st,[a for a,_ in ev]); n0=int(np.ceil(.4*len(ev)))
    for k,v in e.items():
        v=v[q]; ok=~np.isnan(v); a=auc(y[ok],v[ok]); r=ranks(v[ok]); n1=int(y[ok].sum()); nu=np.array([r[rng.permutation(len(r))[:n1]].mean() for _ in range(4000)]); o=r[y[ok]==1].mean(); out['perm',c,k]=(1+(nu>=o-1e-9).sum())/4001
    for nm,cols in dict(vol=['vol'],Stress=['Stress'],Fragility=['Fragility'],Policy=['Policy'],all3=['Stress','Fragility','Policy']).items():
        X=np.c_[tuple(e[k][q] for k in cols)]; g=[];
        for i in range(n0,len(y)):
            tr=np.arange(i); tr=tr[~np.isnan(X[tr]).any(1)]
            if len(set(y[tr]))==2 and not np.isnan(X[i]).any(): g.append((ll(y[i],y[:i].mean()),ll(y[i],fit(X[tr],y[tr])(X[i:i+1])[0])))
        g=np.array(g); df=g[:,0]-g[:,1]; tt=df.mean()/(df.std(ddof=1)/np.sqrt(len(df))); rc.append((f'{c}',nm,len(g),g[:,0].mean(),g[:,1].mean(),tt,norm.sf(tt)))
out['Cwf']=pd.DataFrame(rc,columns='dip model n base model t p'.split()); print(out['Cwf'].round(3).to_string()); pickle.dump(out,open(H/'evalB.pkl','wb'))
