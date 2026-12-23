# real inputs up to 1999-12-31 only, plus the project's own weekly features (reference)
from common import *; import duckdb
from second_derivative.indicators.registry import load_indicators
from second_derivative.store.asof import asof
import inspect, second_derivative.indicators.registry as RG
print(inspect.signature(load_indicators))
con=duckdb.connect('/home/rodea/SecondDerivative/data/second_derivative.duckdb',read_only=True)
from second_derivative.backtest import scorecards as BS
from datetime import date
ids=set(pd.read_csv(R/'research/indicator_registry.csv').iloc[:,0].astype(str))
specs={}
from second_derivative.indicators.registry import load_indicator
for i in sorted({t[0] for t in TESTS}):
    specs[i]=load_indicator(R/f'config/indicators/{i}.yaml',ids)
last=date(1999,12,31); g=bl.grid(TRAINING)
data={}; ref={}
for i,s in specs.items():
    for r in input_refs(s): data[C.__dict__['input_refs'] and F.series_key(r)]=load_input(con,r,last,required=False)
    ref[i]=F.weekly_feature(con,s,g)
    print(i,ref[i].path,[F.series_key(r) for r in input_refs(s)],flush=True)
con.close()
pickle.dump(dict(specs=specs,data=data,grid=g,ref={k:(v.value,v.pct) for k,v in ref.items()}),open(H/'inputs.pkl','wb'))
