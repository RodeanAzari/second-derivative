from common import *; import glob
r=pd.read_pickle(H/'real.pkl').set_index(['ind','score']); d=pd.concat([pd.read_pickle(f) for f in glob.glob(str(H/'out_*.pkl')) if int(f.split('_')[-1][:-4])<100])
print(d.groupby('kind').mkt.nunique(),'markets with >=3 events')
for (i,s),g in d.groupby(['ind','score']):
    for k,h in g.groupby('kind'):
        o=r.loc[(i,s)]; a=h.auc.to_numpy(); m=f"{i:19}{s:10}{k:6} n={len(a):4} null AUC mean {a.mean():.2f} 95th {np.quantile(a,.95):.2f} | real {o.auc:.3f} p={(1+(a>=o.auc).sum())/(1+len(a)):.3f}"
        if h.auc_flag.notna().any(): f=h.auc_flag.dropna(); m+=f" | true flag: null {f.mean():.2f}, real {o.auc_flag:.3f} p={(1+(f>=o.auc_flag).sum())/(1+len(f)):.3f}"
        print(m)
