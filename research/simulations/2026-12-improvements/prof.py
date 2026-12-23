import sys; sys.path.insert(0,'/tmp/claude-1000/s/019489790253/scratchpad')
import time, numpy as np, pandas as pd, dataclasses as dc
from bench import *
from second_derivative.validation import scorecard as sc
from second_derivative.validation.scorecard import *
rng=np.random.default_rng(5); N=2609; raw=ss.ar1(N+572,.97,rng); lp=ss.market(raw,.6,rng); M=N+520
y=ss.drop_labels(lp,M)[520:]; x=expanding_percentile(pd.Series(raw[:M])).to_numpy()[520:]; calm=ss.near_high(lp,M)[520:]
d=pd.date_range('1950-01-06',periods=N,freq='W-FRI'); s=UsSample(d,x,y,calm,(x>=80).astype(float),12)
tr=sc._years(d,1970,1999); T=time.perf_counter; st=Settings(surrogates=400,noise_reps=1,boot_reps=100)
t=T(); m3_on(s,sc._years(d,1970,1989),st,rng); a=(T()-t)*10000/400
t=T(); sc._replication(s,st,rng,400); b=(T()-t)*10000/400
t=T(); out_of_fold(x[tr],y[tr],cpcv(d[tr],12),firth=True); cv=T()-t
t=T(); skill(x[tr],y[tr],calm[tr],s.flag[tr],d[tr],12,100,rng); sk=T()-t; boot=(sk-cv)*20
t=T(); sc._replication(s,st,rng,199); nr=T()-t
t=T(); matched_alarm_test(y[tr],s.flag[tr],1000,rng,calm[tr]); m4=T()-t
print(f'per card, production sizes, 1 core (s): discovery M3 {a:.0f}; replication M3 {b:.0f}; CPCV {cv:.1f}; bootstrap {boot:.0f}; LOEO per window {a:.0f}; noise line 200x({cv:.1f}+{boot:.0f}+{nr:.1f})={200*(cv+boot+nr):.0f}; M4/1000 {m4:.2f}')
# vectorised AUC bootstrap via counts on sorted x
yy=y[tr]; xx=x[tr]; o=np.argsort(xx,kind='stable'); n=len(xx); B=2000
t=T(); W=np.stack([np.bincount(bs.stationary_indices(n,52,rng),minlength=n) for _ in range(B)])[:,o].astype(float)
ys=yy[o]; _,g=np.unique(xx[o],return_inverse=True); st_=np.r_[0,np.flatnonzero(np.diff(g))+1]
e=np.add.reduceat(W*ys,st_,axis=1); q=np.add.reduceat(W*(1-ys),st_,axis=1); A=(e*(np.cumsum(q,1)-q/2)).sum(1)/(e.sum(1)*q.sum(1)); tv=T()-t
t=T(); 
for _ in range(200): i=bs.stationary_indices(n,52,rng); auc(yy[i],xx[i])
print(f'AUC bootstrap 2000: loop {(T()-t)*10:.2f}s, count-matrix {tv:.2f}s')
# LOEO: 15 windows analytic vs MC(4000) from ONE surrogate set
dm=sc._years(d,1970,1989); X=x[dm]; Y=y[dm]; rx=ranks(X); n=len(X); sur=np.concatenate([fast_iaaft(X,250,rng) for _ in range(16)])
ux,inv=np.unique(X,return_inverse=True); lut=np.zeros(len(ux)); lut[inv]=rx; R=lut[np.searchsorted(ux,sur)]
C=[]
for k in range(15):
    yk=Y.copy(); yk[k*65:k*65+100]=np.nan; C.append(contrast(yk))
C=np.array(C).T; t=T(); null=R@C; pm=[(1+(null[:,k]>=rx@C[:,k]-1e-9).sum())/4001 for k in range(15)]; t1=T()-t
t=T(); pa=[cos_sf(rx@C[:,k],cos_amps(C[:,k],rx)) for k in range(15)]; t2=T()-t
print(f'LOEO 15 windows: one matrix product {t1*1e3:.0f} ms, analytic {t2*1e3:.0f} ms, max |dp| {np.max(np.abs(np.array(pm)-pa)):.3f}'); print(np.round(pm,3),np.round(pa,3))
# pooled, 8 markets, common rotation
T_=360; base=ss.ar1(T_,.9,rng); P=np.stack([.7*base+.7*ss.ar1(T_,.9,rng) for _ in range(8)],1); L=(ss.ar1(T_*8,.9,rng).reshape(8,T_).T+ss.ar1(T_,.9,rng)[:,None]>1).astype(float)
Rk=np.apply_along_axis(ranks,0,P); Cc=np.stack([contrast(L[:,j]) for j in range(8)],1)/8
F=np.fft.rfft(Cc,axis=0)*np.conj(np.fft.rfft(Rk-Rk.mean(0),axis=0)); am=2*np.abs(F.sum(1))/T_; am[-1]/=2
t=T(); su=np.concatenate([iaaft(P,100,rng,max_iter=50) for _ in range(20)]); nn=np.array([(np.apply_along_axis(ranks,0,v)*Cc).sum() for v in su]); t1=T()-t
ob=(Rk*Cc).sum(); print(f'pooled: MC2000 {t1:.0f}s p={(1+(nn>=ob).sum())/2001:.3f} sd {nn.std():.2f}; analytic p={cos_sf(ob,am[1:]):.3f} sd {np.sqrt((am[1:]**2).sum()/2):.2f}')
