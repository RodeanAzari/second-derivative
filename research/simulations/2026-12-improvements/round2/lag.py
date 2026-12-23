# industry lag: the project's once path with publication 75 days late (as is) against 1 day after the period
from common import *; import duckdb,time
from datetime import date
from second_derivative.indicators.registry import load_indicator, apply_transform, input_series, registry_ids
con=duckdb.connect('/home/rodea/SecondDerivative/data/second_derivative.duckdb',read_only=True)
G=bl.grid(TRAINING); gi=pd.DatetimeIndex(G); last=G[-1]; px=pickle.load(open(H/'inputs.pkl','rb'))['data']['prices:^GSPC']; px.index=pd.DatetimeIndex(px.index)
k=px.index.searchsorted(gi,side='right')-1; Y=L.bottoming_label(px).to_numpy()[k]
eras={'1950-69':(1950,1969),'1970-89':(1970,1989)}; ind=sys.argv[1]
s=load_indicator(R/f'config/indicators/{ind}.yaml',registry_ids(R/'research/indicator_registry.csv')); sign=s.feeds['bottoming']
refs=input_refs(s); data={F.series_key(r):load_input(con,r,last,required=i==0) for i,r in enumerate(refs)}
full=apply_transform(s.transform,input_series(s,data),data).dropna(); av=[F._availability(con,r,last) for r in refs]; fresh=F._fresh_once(con,s,G,last); con.close()
for name,a in (('75 days',av),('1 day',[pd.Series(pd.DatetimeIndex(x.index).tz_localize('America/New_York').tz_convert('UTC')+pd.Timedelta(hours=34),index=x.index) for x in av])):
    v,p=F.read_weekly(s,full,a,G,np.ones(len(G),bool) if name!='75 days' else fresh); x=p if sign==1 else 100-p
    for e,(lo,hi) in eras.items():
        m=np.array([lo<=d.year<=hi for d in G])&~np.isnan(x)&~np.isnan(Y); print(ind,name,e,'AUC',round(auc(Y[m],x[m]),3),'weeks',m.sum(),flush=True)
