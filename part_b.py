from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from features import build_features,NUMERIC,CATEGORICAL,FEATURES
def make_preprocessor():
    """Create numeric and categorical preprocessing fitted only on training rows."""
    num=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    cat=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num',num,NUMERIC),('cat',cat,CATEGORICAL)])
def cost_at(y,p,t):
    """Calculate business cost at a churn probability threshold."""
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); return 1200*fn+300*fp,(tn,fp,fn,tp)
def main():
    """Run reproducible churn model training and save selected model/test scores."""
    root=Path(__file__).resolve().parent; out=root/'outputs'; out.mkdir(exist_ok=True)
    s=pd.read_csv(root/'data/clean/subscribers.csv'); r=pd.read_csv(root/'data/clean/recharges.csv'); df=build_features(s,r)
    y=df.churned.astype(int); X=df[FEATURES]
    Xtrv,Xte,ytrv,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr,Xva,ytr,yva=train_test_split(Xtrv,ytrv,test_size=.25,stratify=ytrv,random_state=42)
    print('Split sizes:',len(Xtr),len(Xva),len(Xte),'churners:',int(ytr.sum()),int(yva.sum()),int(yte.sum()))
    # Leakage demonstration only; excluded columns never enter final pipeline.
    leakcols=FEATURES+['closure_request_logged','next_cycle_recharge_inr']; Xleak=df[leakcols]
    leakcat=CATEGORICAL+['closure_request_logged']; leaknum=NUMERIC+['next_cycle_recharge_inr']
    leakpre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),leaknum),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),leakcat)])
    lp=Pipeline([('prep',leakpre),('model',RandomForestClassifier(n_estimators=100,random_state=42))]); lp.fit(Xleak.loc[Xtr.index],ytr); pl=lp.predict(Xleak.loc[Xva.index]); leak_acc=accuracy_score(yva,pl); leak_f1=f1_score(yva,pl); print('Leakage experiment accuracy/F1:',leak_acc,leak_f1)
    prep=make_preprocessor(); baseline=Pipeline([('prep',prep),('model',LogisticRegression(max_iter=1000))]); baseline.fit(Xtr,ytr); pb=baseline.predict(Xva); log_metrics={'accuracy':accuracy_score(yva,pb),'precision':precision_score(yva,pb,zero_division=0),'recall':recall_score(yva,pb,zero_division=0),'f1':f1_score(yva,pb,zero_division=0)}; print('Logistic baseline:',log_metrics)
    majority=np.zeros(len(yva),dtype=int); majority_metrics={'accuracy':accuracy_score(yva,majority),'f1':f1_score(yva,majority,zero_division=0)}; print('Majority baseline accuracy/F1',majority_metrics)
    overfit_metrics={}
    for label,est in [('DecisionTree',DecisionTreeClassifier(random_state=42)),('RandomForest',RandomForestClassifier(n_estimators=100,random_state=42))]:
        pipe=Pipeline([('prep',make_preprocessor()),('model',est)]).fit(Xtr,ytr)
        overfit_metrics[label]={'train_accuracy':accuracy_score(ytr,pipe.predict(Xtr)),'validation_f1':f1_score(yva,pipe.predict(Xva),zero_division=0)}; print(label,overfit_metrics[label])
    tree_sweep=[]
    for depth in range(1,11):
        dt=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(max_depth=depth,random_state=42))]); dt.fit(Xtr,ytr); item={'depth':depth,'train_accuracy':accuracy_score(ytr,dt.predict(Xtr)),'validation_f1':f1_score(yva,dt.predict(Xva),zero_division=0)}; tree_sweep.append(item); print('Tree depth',item)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    lr=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]),{'model__C':[.01,.1,1,10,100]},scoring='f1',cv=cv,n_jobs=-1); lr.fit(Xtr,ytr)
    rf=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]},scoring='f1',cv=cv,n_jobs=-1); rf.fit(Xtr,ytr)
    print('LR best',lr.best_params_,lr.best_score_,lr.cv_results_['std_test_score'][lr.best_index_]); print('RF best',rf.best_params_,rf.best_score_,rf.cv_results_['std_test_score'][rf.best_index_])
    fitted_prep=lr.best_estimator_.named_steps['prep']; feature_names=fitted_prep.get_feature_names_out(); num_imp=fitted_prep.named_transformers_['num']; transformed_train=fitted_prep.transform(Xtr); assert np.isfinite(transformed_train).all(), 'Missing/non-finite values remain after preprocessing'
    preprocess_stats={'output_columns':len(feature_names),'median_age':float(num_imp.named_steps['imputer'].statistics_[NUMERIC.index('age')]),'scaler_mean_tenure':float(num_imp.named_steps['scaler'].mean_[NUMERIC.index('tenure_months')]),'full_mean_tenure':float(df.tenure_months.mean())}; print('Preprocessing',preprocess_stats)
    rf_model=rf.best_estimator_.named_steps['model']; rf_names=rf.best_estimator_.named_steps['prep'].get_feature_names_out(); top_idx=np.argsort(rf_model.feature_importances_)[::-1][:5]; rf_top=[(str(rf_names[i]),float(rf_model.feature_importances_[i])) for i in top_idx]; print('RF top features',rf_top)
    lr_model=lr.best_estimator_.named_steps['model']; lr_names=lr.best_estimator_.named_steps['prep'].get_feature_names_out(); lr_coefficients=[(str(n),float(c)) for n,c in zip(lr_names,lr_model.coef_[0]) if any(x in n for x in ['support_calls_90d','tenure_months','n_failed_6m'])]; print('LR coefficients',lr_coefficients)
    choices=[]; validation_costs=[]
    for name,gs in [('logistic',lr),('random_forest',rf)]:
        probs=gs.best_estimator_.predict_proba(Xva)[:,1]; vals=[(cost_at(yva.to_numpy(),probs,t)[0],t) for t in np.arange(.10,.901,.05)]; c,t=min(vals); print(name,'validation threshold/cost',t,c); validation_costs.append({'model':name,'threshold':float(t),'validation_cost':int(c)}); choices.append((c,name,t,gs.best_estimator_))
    _,name,threshold,model=min(choices,key=lambda z:z[0]); ptest=model.predict_proba(Xte)[:,1]; cost,counts=cost_at(yte.to_numpy(),ptest,threshold); pred=(ptest>=threshold).astype(int)
    print('SELECTED',name,'threshold',threshold,'test counts TN FP FN TP',counts,'precision',precision_score(yte,pred,zero_division=0),'recall',recall_score(yte,pred,zero_division=0),'F1',f1_score(yte,pred,zero_division=0),'cost',cost)
    model.threshold_=float(threshold); joblib.dump(model,out/'churn_model.joblib')
    reloaded=joblib.load(out/'churn_model.joblib'); assert np.array_equal(model.predict(Xte),reloaded.predict(Xte))
    pd.DataFrame({'subscriber_id':df.loc[Xte.index,'subscriber_id'].values,'churn_probability':ptest,'churned':yte.values}).to_csv(out/'test_scores.csv',index=False)
    # Persist machine-readable run summary for README construction.
    (out/'part_b_summary.json').write_text(json.dumps({'selected_model':name,'threshold':threshold,'test_cost':cost,'test_counts':counts,'test_precision':precision_score(yte,pred,zero_division=0),'test_recall':recall_score(yte,pred,zero_division=0),'test_f1':f1_score(yte,pred,zero_division=0),'lr_best_params':lr.best_params_,'lr_cv_mean':lr.best_score_,'lr_cv_std':lr.cv_results_['std_test_score'][lr.best_index_],'rf_best_params':rf.best_params_,'rf_cv_mean':rf.best_score_,'rf_cv_std':rf.cv_results_['std_test_score'][rf.best_index_],'leakage_accuracy':leak_acc,'leakage_f1':leak_f1,'logistic_validation':log_metrics,'majority_validation':majority_metrics,'overfit_models':overfit_metrics,'tree_sweep':tree_sweep,'preprocessing':preprocess_stats,'rf_top_features':rf_top,'lr_coefficients':lr_coefficients,'validation_costs':validation_costs,'split_sizes':{'train':len(Xtr),'validation':len(Xva),'test':len(Xte)},'split_churners':{'train':int(ytr.sum()),'validation':int(yva.sum()),'test':int(yte.sum())}},indent=2,default=str))
if __name__=='__main__': main()
