from waves import *; import glob
from second_derivative.validation.surrogates import tail_p
res,x=pickle.load(open(H/'waves_real.pkl','rb')); ev=pickle.load(open(H/'evalB.pkl','rb')); sim={k:[r for f in glob.glob(str(H/f'ws_{k}_*.pkl')) for r in pickle.load(open(f,'rb'))] for k in 'BG'}; print({k:len(v) for k,v in sim.items()})
def sp(k,key): a=np.array([r.get(key,np.nan) for r in sim[k]],float); a=a[~np.isnan(a)]; return tail_p(res[key],a) if len(a)>50 else np.nan,a.mean(),np.quantile(a,.95)
rows=[]
for t in TG:
    for k in [*SIGN,*COMP,'All','SxF']:
        r,a=ev['rp',t,k]; ext=k in EXT or k=='Policy'; b,bm,b95=sp('B',('AB',t,k)); g,gm,_=sp('G',('AB',t,k)); rows.append(dict(target=t,sig=k,wave='A' if k in SIGN else 'B',auc=a,p_phase=r,p_B=np.nan if ext else b,p_G=np.nan if ext else g,B95=np.nan if ext else b95,Gmean=np.nan if ext else gm,p=r if ext else max(r,b)))
D=pd.DataFrame(rows); D['q']=np.nan
for w,g in D.groupby('wave'):
    s=g.sort_values('p'); m=len(s); q=(s.p*m/np.arange(1,m+1))[::-1].cummin()[::-1].clip(upper=1); D.loc[s.index,'q']=q
D.to_csv(H/'waveAB.csv',index=False); print('wave A tests',(D.wave=='A').sum(),'wave B',(D.wave=='B').sum()); print(D[(D.p<.05)|(D.q<.1)].sort_values(['wave','p']).round(4).to_string())
pl={k:v for k,v in ev.items() if k[0]=='rp' and str(k[2]).startswith('plac')}; print('placebo tests',len(pl),'p<.05:',sum(v[0]<.05 for v in pl.values()),{f'{k[1]} {k[2]}':round(v[0],3) for k,v in pl.items() if v[0]<.05})
rc=[]
for key,a in res.items():
    if key[0]!='C': continue
    c={'5%->10%':(.05,.10),'10%->20%':(.10,.20)}[key[1]]; k=key[2]; ext=k in EXT or k=='Policy'; b,bm,_=(np.nan,)*3 if ext else sp('B',key); g=np.nan if ext else sp('G',key)[0]; pp=ev['perm',c,k]; rc.append((key[1],k,a,pp,b,bm,g,pp if ext else max(pp,b)))
C=pd.DataFrame(rc,columns='dip sig auc p_perm p_B Bmean p_G p'.split()); C.to_csv(H/'waveC.csv',index=False); s=np.sort(C.p); print('wave C tests',len(C),'smallest BH q',round(float((s*len(s)/np.arange(1,len(s)+1)).min()),3)); print(C[C.p<.1].sort_values('p').round(3).to_string())
