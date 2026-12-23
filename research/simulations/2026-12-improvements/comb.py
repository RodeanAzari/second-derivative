import pandas as pd, numpy as np
from scipy import stats
d=pd.read_csv('reports/scorecards_v2.csv'); d=d[d.status=='tested'].copy(); d['control']=d.control.fillna('real')
def bh(p):
    p=np.asarray(p);o=np.argsort(p);n=len(p);q=np.minimum.accumulate((p[o]*n/np.arange(1,n+1))[::-1])[::-1];r=np.empty(n);r[o]=np.minimum(q,1);return r
def st(r):
    z=[];w=[]
    for c,y in (('p_disc_us',20),('p_rep_1990s',10),('p_rep_pre1970',20)):
        if pd.notna(r[c]): z.append(stats.norm.isf(np.clip(r[c],1e-7,1-1e-7)));w.append(y**.5)
    w=np.array(w);return stats.norm.sf(np.dot(z,w)/np.sqrt((w**2).sum()))
d['pc']=d.apply(st,axis=1)
for c in ('real','negative'):
    g=d[d.control==c]; print(c,len(g),'discovery p<.05 %.3f <.01 %.3f | combined p<.05 %.3f <.01 %.3f <.001 %.3f | share AUC>.5 disc %.2f 90s %.2f | pi0 disc %.2f comb %.2f'%((g.p_disc_us<.05).mean(),(g.p_disc_us<.01).mean(),(g.pc<.05).mean(),(g.pc<.01).mean(),(g.pc<.001).mean(),(g.auc_disc>.5).mean(),(g.auc_rep_1990s.dropna()>.5).mean(),min(1,2*(g.p_disc_us>.5).mean()),min(1,2*(g.pc>.5).mean())))
    print('  by score combined p<.05:',(g.pc<.05).groupby(g.score).agg(['sum','size']).T.to_dict())
g=d[d.control=='real'].copy(); g['q_all']=bh(g.pc); g['q_disc_by_score']=np.nan
for k,i in g.groupby(['score','tier']).groups.items(): g.loc[i,'q_disc_by_score']=bh(g.loc[i,'p_hurdle'])
print(g.sort_values('pc')[['indicator','score','tier','p_disc_us','p_rep_1990s','p_rep_pre1970','pc','q_all','q','q_disc_by_score','bss','grade']].head(22).round(4).to_string()); print('q_all<.1:',(g.q_all<.1).sum(),' q by score/tier <.1:',(g.q_disc_by_score<.1).sum(), 'negatives with BH q<.1:',(bh(d[d.control=='negative'].pc)<.1).sum())
