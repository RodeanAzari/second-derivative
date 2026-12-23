import duckdb, pandas as pd
c=duckdb.connect('data/second_derivative.duckdb',read_only=True)
print(c.sql('describe observations').df()[['column_name','column_type']].to_string())
O='/tmp/claude-1000/s/019489790253/scratchpad/x/'
ids="""series_id like 'goyal:%' or series_id like 'shiller:%' or series_id like 'yahoo:^GSPC:%' or series_id like 'french:49_Industry_Portfolios_daily:%'
 or series_id like 'french:F-F_Research_Data_Factors_daily:%' or series_id like 'french:49_Industry_Portfolios_avg_size:%' or series_id in ('fred:USREC','fred:BAA','fred:TB3MS','iacoviello:GPRH','gfz:Ap','noaa:central_park_tmean','fred:INDPRO','fred:AAA','fred:UNRATE','fred:PERMIT','fred:GS10') or series_id like 'yahoo:^IXIC:close'"""
d=c.sql(f"select * from observations where ({ids}) and period_date<='1999-12-31'").df()
c.close(); print(len(d), d.series_id.nunique()); d.to_pickle(O+'obs1999.pkl')
for s in ['fred:INDPRO','fred:BAA','fred:TB3MS','goyal:kmz:tms','goyal:kmz:ntis','shiller:cape','iacoviello:GPRH','fred:USREC','yahoo:^GSPC:close','french:49_Industry_Portfolios_daily:Banks']:
    g=d[d.series_id==s]; print(g.head(2).drop(columns=[k for k in g if 'hash' in k or 'raw' in k],errors='ignore').to_string(header=s=='fred:INDPRO'))
o=d[d.series_id.isin(['yahoo:^GSPC:open','yahoo:^GSPC:high','yahoo:^GSPC:low','yahoo:^GSPC:close'])].pivot_table(index='period_date',columns='series_id',values='value'); r=(o.iloc[:,1]>o.iloc[:,2]); print('first year daily range is real:',r.groupby(o.index.year).mean().loc[lambda v:v>.5].index[:3].tolist())
