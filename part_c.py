from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
FEATURES=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']
def main():
    """Run segmentation and revenue-at-risk analysis and persist required CSVs."""
    root=Path(__file__).resolve().parent; out=root/'outputs'; s=pd.read_csv(root/'data/clean/subscribers.csv'); test=pd.read_csv(out/'test_scores.csv')
    cluster_cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; scaler=StandardScaler(); Z=scaler.fit_transform(s[cluster_cols])
    rows=[]
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42); labels=km.fit_predict(Z); rows.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(Z,labels)})
    print('KMeans sweep\n',pd.DataFrame(rows).to_string(index=False)); K=4; km=KMeans(n_clusters=K,n_init=10,random_state=42); s['segment_id']=km.fit_predict(Z)
    profile=s.groupby('segment_id').agg(size=('subscriber_id','size'),mean_tenure=('tenure_months','mean'),mean_hours=('hours_watched_per_week','mean'),mean_monthly_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    premium=int(profile.loc[profile.mean_monthly_recharge.idxmax(),'segment_id']); risk=int(profile.loc[profile.churn_rate.idxmax(),'segment_id'])
    names={i:(('Premium' if i==premium else 'At-Risk' if i==risk else ('Established Viewers' if profile.loc[profile.segment_id==i,'mean_tenure'].iloc[0]>25 else 'Budget Subscribers'))) for i in profile.segment_id}
    profile['segment_name']=profile.segment_id.map(names); profile['recommended_action']=profile.segment_name.map({'Premium':'Protect with priority service and relevant premium add-ons','At-Risk':'Proactive outreach and tailored retention offer','Established Viewers':'Reward loyalty and encourage renewal','Budget Subscribers':'Offer affordable plan options'}); print('Segment profile\n',profile.to_string(index=False))
    new=scaler.transform([[4,15,520]])[0]; distances=np.linalg.norm(km.cluster_centers_-new,axis=1); nearest=int(np.argmin(distances)); print('New subscriber distances',distances,'nearest',nearest,names[nearest],'predict',int(km.predict([new])[0]))
    s[['subscriber_id','segment_id']].assign(segment_name=s.segment_id.map(names)).to_csv(out/'segments.csv',index=False)
    # Correlation analysis
    corr=s[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr(); print('Correlation matrix\n',corr.to_string())
    # Spend model: only known next-cycle values for non-churned customers.
    surv=s[(s.churned==0)&s.next_cycle_recharge_inr.notna()].copy(); X=surv[FEATURES]; y=surv.next_cycle_recharge_inr
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    alpha_grid={'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]}; cv=5
    models={'LinearRegression':Pipeline([('scale',StandardScaler()),('model',LinearRegression())])}
    tuned={}; reg_cv={}
    for label,est in [('Ridge',Ridge()),('Lasso',Lasso(max_iter=10000))]:
        gs=GridSearchCV(Pipeline([('scale',StandardScaler()),('model',est)]),alpha_grid,cv=cv,scoring='r2',n_jobs=-1); gs.fit(Xtr,ytr); tuned[label]=gs.best_estimator_; reg_cv[label]={'best_alpha':gs.best_params_['model__alpha'],'cv_r2':gs.best_score_}; print(label,'alpha',gs.best_params_,'CV R2',gs.best_score_)
    models.update(tuned)
    results={}
    for label,m in models.items():
        m.fit(Xtr,ytr); pred=m.predict(Xte); results[label]={'test_r2':r2_score(yte,pred),'mae':mean_absolute_error(yte,pred),'rmse':mean_squared_error(yte,pred)**.5}; print(label,results[label])
    lasso=tuned['Lasso'].named_steps['model']; print('Lasso zero coefficients',[f for f,c in zip(FEATURES,lasso.coef_) if c==0])
    # coefficient stability: standardised feature coefficient for weekly hours
    coefs={'LinearRegression':[],'Ridge':[]}
    for k in range(5):
        xs=Xtr.sample(frac=.8,random_state=k); ys=ytr.loc[xs.index]
        for label,est in [('LinearRegression',LinearRegression()),('Ridge',Ridge(alpha=30))]:
            pipe=Pipeline([('scale',StandardScaler()),('model',est)]).fit(xs,ys); coefs[label].append(pipe.named_steps['model'].coef_[FEATURES.index('hours_watched_per_week')])
    print('Coefficient std ddof=0',{k:float(np.std(v,ddof=0)) for k,v in coefs.items()})
    best_ridge=tuned['Ridge']; ids=test.subscriber_id.tolist(); testrows=s.set_index('subscriber_id').loc[ids].reset_index(); pred_next=best_ridge.predict(testrows[FEATURES]); merged=test.merge(testrows[['subscriber_id','segment_id']],on='subscriber_id').copy(); merged['predicted_next_recharge_inr']=pred_next; merged['revenue_at_risk_inr']=merged.churn_probability*merged.predicted_next_recharge_inr; merged['segment_name']=merged.segment_id.map(names)
    priority=merged.sort_values('revenue_at_risk_inr',ascending=False).head(15)[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']]; priority.to_csv(out/'retention_priority.csv',index=False)
    print('Priority risk sum',priority.revenue_at_risk_inr.sum(),'actual churners',int(priority.churned.sum()))
    (out/'part_c_summary.json').write_text(json.dumps({'chosen_k':K,'kmeans_sweep':rows,'profiles':profile.to_dict('records'),'new_subscriber_distances':distances.tolist(),'new_subscriber_segment':names[nearest],'correlation':corr.to_dict(),'regression':results,'regularization_cv':reg_cv,'lasso_zero':[f for f,c in zip(FEATURES,lasso.coef_) if c==0],'stability':{k:float(np.std(v,ddof=0)) for k,v in coefs.items()},'priority_risk_sum':float(priority.revenue_at_risk_inr.sum()),'priority_churners':int(priority.churned.sum())},indent=2,default=str))
if __name__=='__main__': main()
