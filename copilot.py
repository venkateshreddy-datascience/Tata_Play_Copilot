from pathlib import Path
import json,sqlite3,pandas as pd,numpy as np,chromadb
from chromadb.utils import embedding_functions
from pydantic import BaseModel,ValidationError
from typing import Literal
import joblib,mock_llm
from llm_client import call_llm
from features import build_features
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'
class RetentionBrief(BaseModel):
    """Validated response schema for a retention brief."""
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str
def build_collection():
    """Build an in-memory cosine Chroma collection from the five policy files."""
    client=chromadb.Client(); ef=embedding_functions.ONNXMiniLM_L6_V2(); col=client.create_collection('brief_policies',metadata={'hnsw:space':'cosine'},embedding_function=ef); docs=[]; ids=[]; metas=[]
    for file in sorted((ROOT/'data/policies').glob('*.txt')):
        txt=file.read_text()
        for i in range(0,len(txt),340):
            if i+60>=len(txt): continue
            docs.append(txt[i:i+400]); ids.append(f'{file.name}_{i}'); metas.append({'source':file.name,'chunk':i})
    col.add(documents=docs,ids=ids,metadatas=metas); return col

def build_brief(subscriber_id,model=None,collection=None,feature_frame=None):
    """Build and validate one subscriber retention brief."""
    model=model or joblib.load(OUT/'churn_model.joblib'); collection=collection or build_collection()
    with sqlite3.connect(ROOT/'data/tataplay.db') as con:
        row=pd.read_sql_query('SELECT tenure_months FROM subscribers WHERE subscriber_id=?',con,params=(subscriber_id,))
        failed=pd.read_sql_query("SELECT COUNT(*) AS n FROM recharges WHERE subscriber_id=? AND status='failed' AND recharge_date BETWEEN '2025-10-01' AND '2026-03-31'",con,params=(subscriber_id,))
    tenure=int(row.iloc[0].tenure_months); n_failed=int(failed.iloc[0].n)
    scores=pd.read_csv(OUT/'test_scores.csv').set_index('subscriber_id'); prob=float(scores.loc[subscriber_id,'churn_probability']); band='High' if prob>=.40 else 'Medium' if prob>=.20 else 'Low'
    seg=pd.read_csv(OUT/'segments.csv').set_index('subscriber_id').loc[subscriber_id,'segment_name']
    if feature_frame is None:
        s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv'); feature_frame=build_features(s,r).set_index('subscriber_id')
    one=feature_frame.loc[[subscriber_id]].copy().replace({None:np.nan}); recalc=float(model.predict_proba(one[model.feature_names_in_] if hasattr(model,'feature_names_in_') else one[[c for c in one.columns if c not in ['closure_request_logged','next_cycle_recharge_inr','churned']]])[:,1][0])
    assert round(recalc,4)==round(prob,4),f'Model/file score mismatch for {subscriber_id}: {recalc} vs {prob}'
    query=f'retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges'
    q=collection.query(query_texts=[query],n_results=3,include=['documents','metadatas','distances']); blocks=[]
    for meta,doc in zip(q['metadatas'][0],q['documents'][0]): blocks.append(f"[{meta['source']}]\n{doc}")
    user=f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {n_failed}\nsegment: {seg}\n\nPOLICY CONTEXT:\n"+'\n\n'.join(blocks)
    msgs=[{'role':'system','content':'RETENTION BRIEF. Reply with one JSON object only. Use only the policy context.'},{'role':'user','content':user}]
    for attempt in range(3):
        reply=call_llm(msgs)
        try:
            brief=RetentionBrief.model_validate_json(reply)
            if brief.subscriber_id!=subscriber_id or brief.risk_band!=band or brief.policy_source not in {p.name for p in (ROOT/'data/policies').glob('*.txt')}: raise ValueError('Consistency check failed')
            return {'subscriber_id':subscriber_id,'risk_band':band,'tenure_months':tenure,'failed_recharges_6m':n_failed,'segment':seg,'churn_probability':prob,'recalculated_probability':recalc,'brief':brief.model_dump(),'attempts':attempt+1}
        except Exception as e:
            if attempt==2: raise
            msgs.extend([{'role':'assistant','content':reply},{'role':'user','content':'VALIDATION ERROR: '+str(e)}])

def main():
    """Generate the 15 validated retention briefs."""
    priority=pd.read_csv(OUT/'retention_priority.csv'); model=joblib.load(OUT/'churn_model.joblib'); col=build_collection(); s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv'); frame=build_features(s,r).set_index('subscriber_id').replace({None:np.nan})
    mock_llm.reset(); rows=[build_brief(sid,model,col,frame) for sid in priority.subscriber_id]
    with open(OUT/'retention_briefs.jsonl','w') as f:
        for row in rows: f.write(json.dumps(row)+'\n')
    bands=pd.Series([x['risk_band'] for x in rows]).value_counts().to_dict(); actions=pd.Series([x['brief']['recommended_action'] for x in rows]).value_counts().to_dict(); print('Retention briefs valid:',len(rows),'risk bands:',bands,'actions:',actions)
    (OUT/'part_d_brief_summary.json').write_text(json.dumps({'valid_briefs':len(rows),'risk_bands':bands,'actions':actions},indent=2))
if __name__=='__main__': main()
