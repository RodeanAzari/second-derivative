from common import *; import duckdb,glob,os
from second_derivative.store.asof import asof
from second_derivative.indicators.registry import load_indicator, registry_ids
f=max(glob.glob('/home/rodea/SecondDerivative/data/derived/scores/*/recession_risk.parquet'),key=os.path.getmtime)
d=duckdb.sql(f"select * from '{f}'").df(); w=pd.DatetimeIndex(d.week)
con=duckdb.connect('/home/rodea/SecondDerivative/data/second_derivative.duckdb',read_only=True)
u=asof(con,'fred:USREC',TRAINING.label_as_of)['value']; con.close(); u.index=pd.DatetimeIndex(u.index)
y=L.recession_label(w,u,12,pd.Timestamp('2000-12-31')).to_numpy(); inrec=u.reindex(w.to_period('M').to_timestamp()).to_numpy()==1
D=np.array([1970<=t.year<=1989 for t in w]); ids=registry_ids(R/'research/indicator_registry.csv')
print('recession weeks among 1970-89 negatives:',round((inrec&D&(y==0)).sum()/(D&(y==0)).sum(),3))
X={'composite raw':d.raw.to_numpy(float)}
for c in d.columns:
    if c.startswith('pct:'):
        s=load_indicator(R/f'config/indicators/{c[4:]}.yaml',ids).feeds['recession_risk']; v=d[c].to_numpy(float); X[c[4:]]=v if s==1 else 100-v
rows=[]
for n,x in X.items():
    r=[n]
    for m in (D,D&~inrec):
        k=m&~np.isnan(x)&~np.isnan(y); r.append(auc(y[k],x[k]) if len(set(y[k]))==2 else np.nan)
    rows.append(r)
t=pd.DataFrame(rows,columns=['ind','all weeks','outside recession']).set_index('ind'); print(t.loc[['composite raw','curve_10y3m','anxious_index','permits','tpu_index','philly_future_activity']].round(3)); print('mean of',len(t)-1,'members',t.iloc[1:].mean().round(3).to_dict(),'rose',int((t.iloc[1:,1]>t.iloc[1:,0]).sum()),'fell',int((t.iloc[1:,1]<t.iloc[1:,0]).sum()))
