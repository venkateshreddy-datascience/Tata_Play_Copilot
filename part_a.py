from pathlib import Path
import sqlite3, pandas as pd
ROOT=Path(__file__).resolve().parent; RAW=ROOT/'data/raw'; CLEAN=ROOT/'data/clean'; OUT=ROOT/'outputs'; SQL=ROOT/'sql'
for p in (CLEAN,OUT,SQL): p.mkdir(parents=True,exist_ok=True)
def audit(df,name):
    """Print shape, dtypes and per-column missing counts/percentages."""
    print(f'\n{name} shape={df.shape}')
    print(df.dtypes.to_string())
    m=pd.DataFrame({'missing':df.isna().sum(),'missing_pct':(df.isna().mean()*100).round(2)})
    print(m.to_string())
def main():
    """Run the Part A data foundation pipeline."""
    s=pd.read_csv(RAW/'subscribers.csv'); r=pd.read_csv(RAW/'recharges.csv'); p=pd.read_csv(RAW/'plans.csv')
    audit(s,'subscribers raw'); audit(r,'recharges raw')
    print('REFERENCE AUDIT',{'subs_rows':len(s),'subs_duplicates':int(s.duplicated().sum()),'distinct_subscribers':s.subscriber_id.nunique(),'recharge_rows':len(r),'recharge_duplicates':int(r.duplicated().sum()),'distinct_recharge_id':r.recharge_id.nunique()})
    s=s.drop_duplicates().copy(); s['city']=s.city.astype(str).str.strip().str.lower().replace({'bangalore':'bengaluru','bombay':'mumbai','madras':'chennai','calcutta':'kolkata','new delhi':'delhi','hyd':'hyderabad'}).str.title(); s['city']=s.city.replace({'Bengaluru':'Bengaluru','Mumbai':'Mumbai','Chennai':'Chennai','Kolkata':'Kolkata','Delhi':'Delhi','Hyderabad':'Hyderabad','Pune':'Pune'})
    s['auto_renew']=s.auto_renew.astype(str).str.strip().str.lower().replace({'y':'Yes','yes':'Yes','n':'No','no':'No'}).replace({'Yes':'Yes','No':'No'})
    s['age']=pd.to_numeric(s.age,errors='coerce'); s.loc[~s.age.between(10,100),'age']=pd.NA
    for c in ['tenure_months','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','churned']:
        s[c]=pd.to_numeric(s[c],errors='coerce')
    s['next_cycle_recharge_inr']=pd.to_numeric(s.next_cycle_recharge_inr,errors='coerce')
    r=r.drop_duplicates().copy(); r=r[r.subscriber_id.isin(s.subscriber_id)].copy(); r['status']=r.status.astype(str).str.strip().str.lower(); r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce')
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce')
    # Rebuild nonnumeric amounts using the subscriber monthly recharge amount.
    bad=r.amount_inr.isna(); monthly=s.set_index('subscriber_id').monthly_recharge_inr; r.loc[bad,'amount_inr']=r.loc[bad,'subscriber_id'].map(monthly)
    for df,path in [(s,CLEAN/'subscribers.csv'),(r,CLEAN/'recharges.csv'),(p,CLEAN/'plans.csv')]: df.to_csv(path,index=False)
    db=ROOT/'data/tataplay.db'
    with sqlite3.connect(db) as con:
        s.to_sql('subscribers',con,if_exists='replace',index=False); r.to_sql('recharges',con,if_exists='replace',index=False); p.to_sql('plans',con,if_exists='replace',index=False)
    queries='''-- Q1 revenue by plan\nSELECT p.plan_name, SUM(r.amount_inr) revenue_inr, AVG(r.amount_inr) avg_recharge_inr, COUNT(DISTINCT r.subscriber_id) subscribers FROM recharges r INNER JOIN subscribers s USING(subscriber_id) INNER JOIN plans p USING(plan_id) WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;\n\n-- Q2 subscribers who never successfully recharged\nSELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN (SELECT DISTINCT subscriber_id FROM recharges WHERE status='success') r USING(subscriber_id) WHERE r.subscriber_id IS NULL;\n\n-- Q3 ranking within city\nWITH spend AS (SELECT s.subscriber_id,s.city,SUM(r.amount_inr) total FROM subscribers s JOIN recharges r USING(subscriber_id) WHERE r.status='success' GROUP BY s.subscriber_id,s.city) SELECT subscriber_id,city,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) rnk,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rnk,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) row_num FROM spend ORDER BY city,total DESC,subscriber_id;\n\n-- Q4 running total for TP00010\nSELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) running_total FROM recharges WHERE subscriber_id='TP00010' AND status='success' ORDER BY recharge_date,recharge_id;\n'''
    (SQL/'queries.sql').write_text(queries,encoding='utf-8')
    grouped=r[r.status=='success'].merge(s[['subscriber_id','plan_id']],on='subscriber_id').merge(p[['plan_id','plan_name']],on='plan_id').groupby('plan_name').amount_inr.agg(['sum','mean'])
    print('Pandas groupby cross-check\n',grouped.to_string())
    with sqlite3.connect(db) as con:
        for q in [x.strip() for x in queries.split(';') if x.strip()]:
            q='\n'.join(line for line in q.splitlines() if not line.strip().startswith('--'))
            try:
                res=pd.read_sql_query(q,con); print('\nSQL RESULT\n',res.head(10).to_string(index=False))
            except Exception as e: print('SQL query skipped:',e)
    print('Part A complete:',len(s),'subscribers,',len(r),'recharges; rebuilt amounts:',int(bad.sum()))
if __name__=='__main__': main()
