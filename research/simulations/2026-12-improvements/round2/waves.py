"""Waves A-C of researchimprovements.md 2.1. Usage: waves.py real | sim <B|G> <seed> <seconds>. Pre-2000 only."""
import sys, time, pickle, bisect, warnings; from pathlib import Path
import numpy as np, pandas as pd
R=Path('/home/rodea/SecondDerivative-research'); H=Path('/tmp/claude-1000/s/715341959309/scratchpad/f1')
sys.path.insert(0,str(R/'research/simulations/2026-12-improvements')); warnings.filterwarnings('ignore')
from bench import contrast, cos_amps, cos_sf
from second_derivative.validation.metrics import auc, ranks
DEF=['Food','Beer','Smoke','Hshld','Drugs','Util']; CYC=['Autos','Steel','Mach','BldMt','Cnstr','ElcEq','Txtls']
def load():
    f=H/'waves_in.pkl'
    if f.exists(): return pickle.load(open(f,'rb'))
    o=pd.read_pickle(H/'obs1999.pkl'); o['period_date']=pd.to_datetime(o.period_date); o=o[o.period_date<='1999-12-31']
    g=dict(tuple(o.groupby('series_id'))); s=lambda k: g[k].sort_values(['period_date','available_at']).drop_duplicates('period_date').set_index('period_date').value
    px=s('yahoo:^GSPC:close').dropna(); px=px[px>0]; days=px.index
    P='french:49_Industry_Portfolios_daily:'; ind=pd.DataFrame({k[len(P):]:s(k) for k in g if k.startswith(P)}).reindex(days)/100
    F='french:F-F_Research_Data_Factors_daily:'; mkt=((s(F+'Mkt-RF')+s(F+'RF'))/100).reindex(days)
    miss=ind.isna().mean(); full=miss[miss<.002].index; print('industries with full history',len(full),'days',len(days),'french gaps',int(mkt.isna().sum()))
    ext={}
    def avail(k,f=lambda v:v):  # as known: first-published value, from its available_at (naive UTC -> day)
        d=g[k].sort_values(['period_date','available_at']).drop_duplicates('period_date'); v=f(d.set_index('period_date').value); return pd.Series(v.to_numpy(),index=pd.DatetimeIndex(d.available_at)).dropna()
    def on(x): x=x[~x.index.duplicated(keep='last')].sort_index(); p=x.index.searchsorted(days+pd.Timedelta(hours=23),side='right')-1; return np.where(p>=0,x.to_numpy()[np.clip(p,0,None)],np.nan)
    ext['dfy']=on(avail('goyal:kmz:dfy')); ext['dfy6']=on(avail('goyal:kmz:dfy',lambda v:v-v.shift(6)))
    ext['tms']=on(avail('goyal:kmz:tms')); tb='goyal:kmz:tbl' if 'goyal:kmz:tbl' in g else 'fred:TB3MS'; 
    ext['tbl12']=on(avail(tb,lambda v:v-v.shift(12))); ext['ntis']=on(avail('goyal:kmz:ntis')); ext['gpr']=on(avail('iacoviello:GPRH'))
    ext['infl12']=on(avail('shiller:cpi',lambda v:v/v.shift(12)-1))
    cd=g['shiller:cape'].sort_values('available_at').drop_duplicates('period_date'); pm=px.resample('MS').mean()
    ce=(cd.set_index('period_date').value/pm).dropna(); cape=(ce.index,ce.to_numpy(),pd.DatetimeIndex(cd.set_index('period_date').available_at.reindex(ce.index)))
    ext['plac_ap']=on(avail('gfz:Ap')) if 'gfz:Ap' in g else None
    t=avail('noaa:central_park_tmean'); d=g['noaa:central_park_tmean'].sort_values('available_at').drop_duplicates('period_date'); v=d.set_index('period_date').value; v=v-v.groupby(v.index.month).transform(lambda q:q.expanding().mean()); ext['plac_temp']=on(pd.Series(v.to_numpy(),index=pd.DatetimeIndex(d.available_at)).dropna())
    out=dict(days=days,px=px.to_numpy(),ind=ind[full].fillna(0).to_numpy(),names=list(full),mkt=mkt.fillna(0).to_numpy(),ext={k:v for k,v in ext.items() if v is not None},cape=cape,indpro=g['fred:INDPRO'],usrec=s('fred:USREC'),allind=ind,allmkt=mkt)
    pickle.dump(out,open(f,'wb')); return out
SIGN=dict(vol=1,dd=1,trend=-1,dfy=1,dfy6=1,tms=-1,tbl12=1,cape=1,ntis=1,infl12=1,gpr=1,breadth=1,corr=1,absorb=1,disp=1,banks=-1,runup=1,defens=1,hawkes=1,slowing=1,permen=-1,tail=1,semi=1)
EXT={'dfy','dfy6','tms','tbl12','ntis','infl12','gpr'}
COMP=dict(Stress=['vol','dd','dfy6','breadth'],Fragility=['cape','ntis','runup'],Policy=['tms','tbl12','infl12'],Contagion=['corr','hawkes','tail','absorb'])
def lfilt(x,a,init):
    from scipy.signal import lfilter
    return lfilter([1-a],[1,-a],x,zi=[a*init])[0]
def roll(x,n): c=np.r_[0,np.cumsum(x)]; o=np.full(len(x),np.nan); o[n-1:]=c[n:]-c[:-n]; return o
def signals(I,px,ind,mkt,at,ext=True):
    """Raw signals at day positions `at`; industry data only through the previous trading day."""
    n=len(px); lp=np.log(px); r=np.r_[0,np.diff(lp)]; o={}; P=pd.Series(px)
    v=lfilt(r*r,.94,np.mean(r[1:64]**2)); v[:63]=np.nan; o['vol']=np.sqrt(v)[at]
    o['dd']=(1-P/P.rolling(252).max()).to_numpy()[at]; o['trend']=(P/P.rolling(200).mean()-1).to_numpy()[at]
    hit=(r<-2*np.sqrt(np.r_[np.nan,v[:-1]])).astype(float); a=.5**(1/21); h=lfilt(hit,a,0.)/(1-a); h[:252]=np.nan; o['hawkes']=h[at]
    dt=(np.log(P)-np.log(P).rolling(50).mean()); ac=dt.rolling(250).corr(dt.shift(1)); o['slowing']=(ac-ac.shift(250)).to_numpy()[at]
    w=np.lib.stride_tricks.sliding_window_view(r,4); code=(np.argsort(w,axis=1,kind='stable')@np.array([64,16,4,1])); u,inv=np.unique(code,return_inverse=True)
    H_=np.zeros(n)
    for k in range(len(u)):
        q=roll(np.r_[np.zeros(3),(inv==k).astype(float)],250)/250; H_-=np.where(q>0,q*np.log(np.where(q>0,q,1)),0)
    H_[:254]=np.nan; o['permen']=H_[at]
    neg=roll(np.where(r<0,r*r,0),63); o['semi']=(neg/roll(r*r,63))[at]
    L=np.vstack([np.zeros(ind.shape[1]),np.cumsum(np.log1p(ind),axis=0)]); M=np.r_[0,np.cumsum(np.log1p(mkt))]  # L[k]: through day k-1
    A=np.exp(L); cs=np.vstack([np.zeros(A.shape[1]),np.cumsum(A,axis=0)]); E=at  # L row E = through the day before `at`
    def lag(k,x): return np.where((E-k>=1).reshape(-1,*[1]*(x.ndim-1)),np.exp(x[E]-x[np.clip(E-k,0,None)])-1,np.nan)
    ma=(cs[E+1]-cs[np.clip(E+1-200,0,None)])/200; b=(A[E]<ma).mean(1); b[E<200]=np.nan; o['breadth']=b
    r63=lag(63,L); o['disp']=r63.std(1); N=I['names']; o['defens']=r63[:,[N.index(x) for x in DEF]].mean(1)-r63[:,[N.index(x) for x in CYC]].mean(1)
    o['banks']=lag(126,L)[:,N.index('Banks')]-lag(126,M); o['runup']=(lag(504,L)-lag(504,M)[:,None]).max(1)
    m=ind.shape[1]; cor=np.full(len(at),np.nan); ab=cor.copy(); tl=cor.copy(); x32=ind.astype('f4'); k5=int(.05*21*m)
    for i,e in enumerate(E):
        if e>=127:
            z=x32[e-63:e]; z=z-z.mean(0); z/=np.sqrt((z*z).sum(0))+1e-12; s=z.sum(1); cor[i]=(s@s-m)/(m*(m-1))
            z=x32[e-126:e]; z=z-z.mean(0); z/=np.sqrt((z*z).sum(0))+1e-12; C=z.T@z; q=C.sum(0)
            for _ in range(12): q=C@q; q/=np.sqrt(q@q)
            ab[i]=q@C@q/m
            l=np.partition(-x32[e-21:e].ravel(),-k5-1)[-k5-1:]; l.sort(); tl[i]=np.log(l[1:]/l[0]).mean() if l[0]>0 else np.nan
    o['corr'],o['absorb'],o['tail']=cor,ab,tl
    mi,ce,av=I['cape']; pm=pd.Series(px,index=I['days']).resample('MS').mean().reindex(mi).to_numpy(); p=av.searchsorted(I['days'][at]+pd.Timedelta(hours=23),side='right')-1
    o['cape']=np.where(p>=0,(ce*pm)[np.clip(p,0,None)],np.nan)
    if ext:
        for k,x in I['ext'].items(): o[k]=x[at]
    return o
def pct(v,wk,ev=None):
    """Expanding percentile among weekly values (own value included); `ev`: (positions, values) ranked the same way."""
    out=np.full(len(v),np.nan); seen=[]; eo=[] ; j=0
    for i,x in enumerate(v):
        if ev is not None:
            while j<len(ev[0]) and ev[0][j]<wk[i]:
                q=ev[1][j]; eo.append(100*(bisect.bisect_left(seen,q)+bisect.bisect_right(seen,q)+1)/2/(len(seen)+1) if len(seen)>=104 and q==q else np.nan); j+=1
        if x==x:
            bisect.insort(seen,x)
            if len(seen)>=104: b=bisect.bisect_left(seen,x); out[i]=100*(b+bisect.bisect_right(seen,x))/2/len(seen)
    while ev is not None and j<len(ev[0]): eo.append(np.nan); j+=1
    return out,np.array(eo)
def compose(p):
    for c,m in COMP.items(): p[c]=np.mean([p[k] for k in m],axis=0)
    p['All']=(p['Stress']+p['Fragility']+p['Policy'])/3; p['SxF']=p['Stress']*p['Fragility']/100; return p
TG={'10% 21d':(21,.1),'10% 63d':(63,.1),'10% 252d':(252,.1),'20% 252d':(252,.2)}
def targets(px,wk):
    o={}
    for k,(h,d) in TG.items():
        f=pd.Series(px[::-1]).rolling(h).min().to_numpy()[::-1]; m=np.r_[f[1:],np.nan]; y=(m/px-1<=-d+1e-12).astype(float); y[np.isnan(m)]=np.nan; o[k]=y[wk]
    return o
def dips(px,a,b):
    """Dips of `a`: (start, 1 if it reached `b` before a new high). Unresolved last dip dropped."""
    ev=[]; pk=px[0]; st=None; low=None
    for i,p in enumerate(px):
        if low is not None:
            low=min(low,p)
            if p>=1.1*low: low=None; pk=p; st=None
            continue
        if p>=pk:
            if st is not None: ev.append((st,0)); st=None
            pk=p; continue
        if st is None and p<=(1-a)*pk: st=i; 
        if st is not None and p<=(1-b)*pk: ev.append((st,1)); st=None; low=p
    return ev
def peakdist(px,st): return np.array([s-(s-251+int(np.argmax(px[max(0,s-251):s+1])) if s>=251 else int(np.argmax(px[:s+1]))) for s in st],float)
def run(I,px,ind,mkt,real=False):
    n=len(px); d=I['days']; per=d.to_period('W-SUN'); wk=np.flatnonzero(np.r_[per[1:]!=per[:-1],True]); E={c:dips(px,*c) for c in ((.05,.10),(.10,.20))}
    st=np.unique([s for e in E.values() for s,_ in e]).astype(int); at=np.r_[wk,st]; s=signals(I,px,ind,mkt,at); W=len(wk); p={}; e={}
    for k,sg in SIGN.items(): p[k],e[k]=pct(sg*s[k][:W],wk,(st,sg*s[k][W:]))
    compose(p); compose(e); T=targets(px,wk); res={}
    for t,y in T.items():
        for k,x in p.items():
            ok=~np.isnan(x)&~np.isnan(y); res['AB',t,k]=auc(y[ok],x[ok]) if 0<y[ok].sum()<ok.sum() else np.nan
    e['speed']=-peakdist(px,st)
    for c,ev in E.items():
        y=np.array([b for _,b in ev],float); q=np.searchsorted(st,[a for a,_ in ev])
        for k,x in e.items():
            x=x[q]; ok=~np.isnan(x); res['C',f'{c[0]:.0%}->{c[1]:.0%}',k]=auc(y[ok],x[ok]) if 0<y[ok].sum()<ok.sum() else np.nan
    return (res,dict(wk=wk,p=p,T=T,E=E,st=st,e=e)) if real else res
def draw(I,kind,rng):
    r=np.diff(np.log(I['px'])); n=len(r); ind,mkt=I['ind'][1:],I['mkt'][1:]
    if kind=='B':
        new=rng.random(n)<1/21; new[0]=True; s=rng.integers(0,n,n); start=np.maximum.accumulate(np.where(new,np.arange(n),0)); ix=(s[start]+np.arange(n)-start)%n; f=np.ones(n)
    else:
        a,g,b=.04,.07,.915; v0=r.var(); w=v0*(1-a-g/2-b); m=r.mean(); h=v0; sg=np.empty(n)
        for i in range(n): sg[i]=h; q=r[i]-m; h=w+(a+g*(q<0))*q*q+b*h
        sg=np.sqrt(sg); z=(r-m)/sg; z/=z.std(); ix=rng.integers(0,n,n); h=v0; S=np.empty(n)
        for i in range(n): S[i]=h; q=z[ix[i]]*h**.5; h=w+(a+g*(q<0))*q*q+b*h
        f=np.sqrt(S)/sg[ix]
    mu,mi,mm=r.mean(),ind.mean(0),mkt.mean(); rr=mu+(r[ix]-mu)*f; px=I['px'][0]*np.exp(np.r_[0,np.cumsum(rr)])
    return px,np.vstack([I['ind'][:1],np.maximum(mi+(ind[ix]-mi)*f[:,None],-.95)]),np.r_[I['mkt'][0],np.maximum(mm+(mkt[ix]-mm)*f,-.95)]
if __name__=='__main__':
    I=load()
    if sys.argv[1]=='real':
        t=time.time(); res,x=run(I,I['px'],I['ind'],I['mkt'],True); print('one market',round(time.time()-t,2),'s'); pickle.dump((res,x),open(H/'waves_real.pkl','wb'))
        print({k:round(float(np.nanmean(y)),3) for k,y in x['T'].items()}); print({str(c):(len(e),sum(b for _,b in e)) for c,e in x['E'].items()})
        q=pd.Series(res).unstack(1); print(q.loc['AB'].round(3).to_string()); print(q.loc['C'].dropna(axis=1,how='all').round(3).to_string()); print({k:str(I['days'][x['wk'][np.flatnonzero(~np.isnan(v))[0]]].date()) for k,v in x['p'].items()})
    else:
        kind,seed,secs=sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); rng=np.random.default_rng([ord(kind),seed]); t=time.time(); out=[]
        while time.time()-t<secs: out.append(run(I,*draw(I,kind,rng)))
        pickle.dump(out,open(H/f'ws_{kind}_{seed}.pkl','wb')); print(kind,seed,len(out))
