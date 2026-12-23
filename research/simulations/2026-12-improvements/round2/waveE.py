# Wave E: months 1922-99 outside recessions; NBER start within 12 months
from waves import *; from lib import *
I=load(); o=pd.read_pickle(H/'obs1999.pkl'); o['period_date']=pd.to_datetime(o.period_date); u=I['usrec']; me=pd.date_range('1922-01-31','1999-12-31',freq='ME')
def known(k,f): # first-published values, as known at each month end
    g=o[o.series_id==k].sort_values(['period_date','available_at']).drop_duplicates('period_date'); v=f(g.set_index('period_date').value); z=pd.Series(v.to_numpy(),index=pd.DatetimeIndex(g.available_at)).dropna(); z=z[~z.index.duplicated(keep='last')].sort_index(); q=z.index.searchsorted(me+pd.Timedelta(hours=23),side='right')-1; return np.where(q>=0,z.to_numpy()[np.clip(q,0,None)],np.nan)
X={'tms':-known('goyal:kmz:tms',lambda v:v),'dfy6':known('goyal:kmz:dfy',lambda v:v-v.shift(6)),'tbl12':known('goyal:kmz:tbl',lambda v:v-v.shift(12))}
sp=o[o.series_id=='shiller:price'].set_index('period_date').value.sort_index(); s=(sp/sp.shift(6)-1).reindex(me.to_period('M').to_timestamp()).to_numpy(); X['spx6']=-s  # monthly average, known at month end
def indpro():
    g=o[o.series_id=='fred:INDPRO'].sort_values('available_at'); r=[]
    for t in me:
        k=g[g.available_at<=t+pd.Timedelta(hours=23)]; k=k[k.period_date>t-pd.DateOffset(months=14)].drop_duplicates('period_date',keep='last').set_index('period_date').value; b=k.get(k.index.max()-pd.DateOffset(months=6)) if len(k) else None; r.append(k.loc[k.index.max()]/b-1 if b else np.nan)
    return np.array(r)
X['indpro6']=-indpro(); m0=me.to_period('M').to_timestamp(); rec=u.reindex(m0).to_numpy()==1; starts=u.index[1:][(u.to_numpy()[1:]==1)&(u.to_numpy()[:-1]==0)]
y=np.array([float(((starts>t)&(starts<=t+pd.DateOffset(months=12))).any()) for t in me]); y[me>pd.Timestamp('1998-12-31')]=np.nan  # window must end by 1999-12
P={k:np.array([np.nan if np.isnan(v[i]) or (~np.isnan(v[:i+1])).sum()<24 else 100*(np.nanmean(v[:i+1]<v[i])+np.nanmean(v[:i+1]==v[i])/2) for i in range(len(v))]) for k,v in X.items()}
P['R3']=np.mean([P[k] for k in ('tms','dfy6','spx6')],0); use=~rec&~np.isnan(y); print('months',use.sum(),'recession starts',int(((starts>=me[0])&(starts<='1999-12-31')).sum()),'base',round(y[use].mean(),3))
for nm,(a,b) in {'1922-49':(1922,1949),'1950-69':(1950,1969),'1970-99':(1970,1999),'all':(1922,1999)}.items():
    q=use&(me.year>=a)&(me.year<=b); print(nm,{k:round(auc(y[q&~np.isnan(v)],v[q&~np.isnan(v)]),2) for k,v in P.items()})
S_={}
for nm,c in dict(curve=['tms'],R3=['R3'],both=['tms','R3']).items():
    Z=np.c_[tuple(P[k] for k in c)]; ok=use&~np.isnan(Z).any(1); pr=np.full((len(me),2),np.nan)
    for Y in range(1950,2000):
        tr=ok&(me+pd.DateOffset(months=12)<pd.Timestamp(f'{Y}-01-01')); te=ok&(me.year==Y)
        if te.any(): pr[te,0]=y[tr].mean(); pr[te,1]=fit(Z[tr],y[tr])(Z[te])
    S_[nm]=pr
m=np.all([~np.isnan(v[:,0]) for v in S_.values()],0); b=ll(y[m],S_['curve'][m,0]); c=ll(y[m],S_['curve'][m,1]); print('walk-forward 1950-99 months',m.sum(),'log loss base',b.mean().round(3))
for k,v in S_.items(): l=ll(y[m],v[m,1]); print(k,l.mean().round(3),'vs base t,p',np.round(dm(b,l,12),3),'vs curve',np.round(dm(c,l,12),3) if k!='curve' else '','AUC',round(auc(y[m],v[m,1]),3))
