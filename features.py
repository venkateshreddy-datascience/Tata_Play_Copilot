import pandas as pd
SNAP=pd.Timestamp('2026-03-31')
NUMERIC=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CATEGORICAL=['city','plan_id','payment_mode','auto_renew']
FEATURES=NUMERIC+CATEGORICAL
def build_features(subscribers,recharges):
    """Join subscriber attributes to six-month successful/failed counts and last-success recency."""
    s=subscribers.copy(); r=recharges.copy(); r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce')
    r=r[(r.recharge_date<=SNAP)&(r.recharge_date>=pd.Timestamp('2025-10-01'))]
    r['status']=r.status.astype(str).str.lower()
    agg=r.pivot_table(index='subscriber_id',columns='status',values='recharge_id',aggfunc='count',fill_value=0)
    for col in ['success','failed']:
        if col not in agg: agg[col]=0
    succ=r[r.status=='success'].groupby('subscriber_id').recharge_date.max()
    f=s.set_index('subscriber_id').join(agg[['success','failed']].rename(columns={'success':'n_success_6m','failed':'n_failed_6m'})).join(succ.rename('last_success'))
    f[['n_success_6m','n_failed_6m']]=f[['n_success_6m','n_failed_6m']].fillna(0)
    f['recency_days']=(SNAP-f.last_success).dt.days
    return f.drop(columns=['last_success'],errors='ignore').reset_index()
