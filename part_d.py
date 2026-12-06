from pathlib import Path
import json,re,csv, pandas as pd
from pydantic import BaseModel,Field,ValidationError
from typing import Optional,Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from llm_client import call_llm
import mock_llm
ROOT=Path(__file__).resolve().parent; RAW=ROOT/'data/raw'; OUT=ROOT/'outputs'
class TicketRecord(BaseModel):
    """Validated ticket extraction schema."""
    subscriber_id:Optional[str]=None
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool
def validation_examples():
    """Demonstrate Pydantic coercion and validation failures requested in the brief."""
    print('Pydantic string urgency:',TicketRecord(subscriber_id=None,category='billing',urgency='3',wants_refund=False).urgency)
    for data in [{'subscriber_id':None,'category':'billing','urgency':9,'wants_refund':False},{'subscriber_id':None,'category':'refund','urgency':3,'wants_refund':False}]:
        try: TicketRecord.model_validate(data)
        except ValidationError as exc: print('Pydantic validation error fields/types',[(e['loc'],e['type']) for e in exc.errors()])
classify_labels=['billing','signal','plan_change','cancellation']
def chain_for(system):
    """Build a LangChain prompt/function/parser chain over the mock client."""
    prompt=ChatPromptTemplate.from_messages([('system',system),('human','{ticket}')])
    def invoke(pv): return call_llm([{'role':{'system':'system','human':'user','ai':'assistant'}.get(m.type,'user'),'content':m.content} for m in pv.to_messages()])
    return prompt|invoke|StrOutputParser()
def main():
    """Run ticket classification, extraction, and policy retrieval evaluation."""
    OUT.mkdir(exist_ok=True); tickets=pd.read_csv(RAW/'tickets.csv'); examples=pd.read_csv(RAW/'few_shot_examples.csv'); validation_examples()
    # Client contract demonstrations: auth, URL, truncation, conversation context and retry recovery.
    mock_llm.reset(); bad_auth=mock_llm.post(mock_llm.URL,headers={},json={'model':'x','messages':[{'role':'user','content':'hi'}]}).status_code
    wrong_url=mock_llm.post('https://wrong.example',headers={'Authorization':'Bearer x'},json={'model':'x','messages':[{'role':'user','content':'hi'}]}).status_code
    mock_llm.reset(); short=mock_llm.post(mock_llm.URL,headers={'Authorization':'Bearer x'},json={'model':'openai/gpt-4o-mini','messages':[{'role':'system','content':'plain'},{'role':'user','content':'hello'}],'max_tokens':3}).json()['choices'][0]['finish_reason']
    mock_llm.reset(); alone=call_llm([{'role':'user','content':'What is my name?'}]); with_context=call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Nice to meet you.'},{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); [call_llm([{'role':'user','content':f'hello {i}'}]) for i in range(30)]; retry_calls=mock_llm._state['calls']-30
    print('Client demos',{'missing_auth':bad_auth,'wrong_url':wrong_url,'finish_reason':short,'no_memory':alone,'with_history':with_context,'rate_limit_recovered':retry_calls,'post_calls':mock_llm._state['calls']})
    readable=tickets[tickets.text!='...'].copy(); results={}
    prompts={'weak':'TICKET CLASSIFIER. Classify the ticket.','zero':'TICKET CLASSIFIER. You are a support ticket classifier. Classify each ticket into exactly one of these labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.','few':'TICKET CLASSIFIER. You are a support ticket classifier. Classify each ticket into exactly one of these labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.\n'+''.join(f'Ticket: {r.text}\nLabel: {r.label}\n' for r in examples.itertuples())}
    for key,system in prompts.items():
        mock_llm.reset(); chain=chain_for(system); pred=[]; before=mock_llm._state['calls']
        for t in readable.text: pred.append(chain.invoke({'ticket':t}))
        recovered=mock_llm._state['calls']-before-len(readable); print('Recovered rate limits',key,recovered)
        valid=sum(x in classify_labels for x in pred); correct=sum(a==b for a,b in zip(pred,readable.true_category)); print('Classifier',key,'valid',valid,'correct',correct,'accuracy',correct/len(pred)); results[key]=pred; results[key+'_recovered']=recovered
    pd.DataFrame({'ticket_id':readable.ticket_id,'true_category':readable.true_category,'zero_shot':results['zero'],'few_shot':results['few']}).to_csv(OUT/'ticket_classification.csv',index=False)
    # Extraction uses exactly ticket text as human content; retries append model reply and validation error.
    mock_llm.reset(); extraction_start=mock_llm._state['calls']; parser=PydanticOutputParser(pydantic_object=TicketRecord); system='TICKET EXTRACTOR. Extract ticket fields and return JSON only.\n{format_instructions}'
    prompt=ChatPromptTemplate.from_messages([('system',system),('human','{ticket}')]).partial(format_instructions=parser.get_format_instructions())
    def raw_chain(pv): return call_llm([{'role':{'system':'system','human':'user','ai':'assistant'}.get(m.type,'user'),'content':m.content} for m in pv.to_messages()])
    chain=prompt|raw_chain|parser; rows=[]; first_failure_kinds=[]
    for t in tickets.itertuples():
        attempts=0; status='manual_review'; record=None; messages=None
        # Use prompt chain first; then explicit assistant + VALIDATION ERROR repair turns.
        pv=prompt.invoke({'ticket':t.text}); messages=[{'role':{'system':'system','human':'user','ai':'assistant'}.get(m.type,'user'),'content':m.content} for m in pv.to_messages()]
        for attempt in range(3):
            attempts+=1
            try:
                reply=call_llm(messages); record=parser.parse(reply); status='valid'; break
            except Exception as e:
                if attempt==0:
                    try: json.loads(reply); first_failure_kinds.append('schema_error')
                    except Exception: first_failure_kinds.append('invalid_json')
                if attempt==2: break
                messages.extend([{'role':'assistant','content':reply if 'reply' in locals() else ''},{'role':'user','content':'VALIDATION ERROR: '+str(e)}])
        rows.append({'ticket_id':t.ticket_id,'status':status,'attempts':attempts,'record':record.model_dump() if record else None})
    with open(OUT/'ticket_extractions.jsonl','w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    extraction_recovered=mock_llm._state['calls']-extraction_start-sum(x['attempts'] for x in rows)
    valid_records=[x['record'] for x in rows if x['record'] is not None]
    print('Extraction status',pd.Series([x['status'] for x in rows]).value_counts().to_dict(),'first failures',pd.Series(first_failure_kinds).value_counts().to_dict(),'recovered rate limits',extraction_recovered)
    # Chroma retrieval using its built-in free ONNX embedding function.
    import chromadb
    from chromadb.utils import embedding_functions
    client=chromadb.Client(); ef=embedding_functions.ONNXMiniLM_L6_V2(); collection=client.create_collection('policies',metadata={'hnsw:space':'cosine'},embedding_function=ef)
    def chunk_text(text,size=400,overlap=60):
        """Split policy text into overlapping character chunks."""
        return [text[i:i+size] for i in range(0,len(text),size-overlap) if i+overlap<len(text)]
    docs=[]; ids=[]; metas=[]
    for file in sorted((ROOT/'data/policies').glob('*.txt')):
        for i,ch in enumerate(chunk_text(file.read_text())): docs.append(ch); ids.append(f'{file.name}_{i}'); metas.append({'source':file.name,'chunk':i})
    collection.add(documents=docs,ids=ids,metadatas=metas)
    def retrieve(query,k=3):
        """Retrieve top policy chunks with cosine similarity."""
        q=collection.query(query_texts=[query],n_results=k,include=['documents','metadatas','distances']); return [{'source':m['source'],'similarity':1-d,'text':doc} for m,d,doc in zip(q['metadatas'][0],q['distances'][0],q['documents'][0])]
    evaldf=pd.read_csv(RAW/'policy_eval.csv'); evalrows=[]; threshold=.32
    for row in evaldf.itertuples():
        hits=retrieve(row.question,3); top=hits[0]; context='\n\n'.join(f"[{h['source']}]\n{h['text']}" for h in hits)
        if top['similarity']<threshold: grounded="I don't have enough information to answer that."
        else: grounded=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise.'},{'role':'user','content':f'CONTEXT:\n{context}\n\nQUESTION:\n{row.question}'}])
        ungrounded=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer the question.'},{'role':'user','content':row.question}])
        evalrows.append({'question':row.question,'expected_file':row.expected_file,'top1_source':top['source'],'top1_similarity':top['similarity'],'hit_at_3':row.expected_file in [h['source'] for h in hits] if row.expected_file else False,'grounded_answer':grounded,'ungrounded_answer':ungrounded})
    pd.DataFrame(evalrows).to_csv(OUT/'rag_eval.csv',index=False)
    # Chunk-size experiment: rebuild collection at 200/30 and evaluate answerable policy facts.
    small=client.create_collection('policies_small',metadata={'hnsw:space':'cosine'},embedding_function=ef); sd=[]; si=[]; sm=[]
    for file in sorted((ROOT/'data/policies').glob('*.txt')):
        for i,ch in enumerate(chunk_text(file.read_text(),200,30)):
            sd.append(ch); si.append(f'{file.name}_{i}'); sm.append({'source':file.name,'chunk':i})
    small.add(documents=sd,ids=si,metadatas=sm); small_results=[]
    for row in evaldf[evaldf.expected_file.fillna('')!=''].itertuples():
        q=small.query(query_texts=[row.question],n_results=3,include=['documents','metadatas','distances'])
        chunks=q['documents'][0]; source_hits=[m['source'] for m in q['metadatas'][0]]
        context='\n\n'.join(f"[{m['source']}]\n{d}" for m,d in zip(q['metadatas'][0],chunks))
        ans=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise.'},{'role':'user','content':f'CONTEXT:\n{context}\n\nQUESTION:\n{row.question}'}])
        small_results.append({'question':row.question,'expected_file':row.expected_file,'expected_fact':row.expected_fact,'hit_at_3':row.expected_file in source_hits,'fact_in_top3':row.expected_fact.lower() in ' '.join(chunks).lower(),'grounded_fact':row.expected_fact.lower() in ans.lower()})
    small_summary={'chunk_count':len(sd),'top3_expected_file_hits':sum(x['hit_at_3'] for x in small_results),'top3_fact_hits':sum(x['fact_in_top3'] for x in small_results),'grounded_fact_hits':sum(x['grounded_fact'] for x in small_results)}
    (OUT/'rag_chunk_comparison.json').write_text(json.dumps(small_summary,indent=2))
    answerable=pd.DataFrame(evalrows); ans=answerable[answerable.expected_file.fillna('')!='']; unans=answerable[answerable.expected_file.fillna('')=='']
    policy_text={p.name:set(re.findall(r'[a-z]+',p.read_text().lower()))-mock_llm.STOP for p in (ROOT/'data/policies').glob('*.txt')}
    baseline=[]
    for qrow in evaldf[evaldf.expected_file.fillna('')!=''].itertuples():
        words=set(re.findall(r'[a-z]+',qrow.question.lower()))-mock_llm.STOP; ranked=sorted(policy_text,key=lambda n:(-len(words&policy_text[n]),n)); baseline.append(ranked[0]==qrow.expected_file)
    print("RAG evaluation columns:", evaldf.columns.tolist())
    print("RAG evaluation sample:")
    
    print(evaldf.head(2).to_string())
    print("\n--- RAG DEBUG ---")
    print("evaldf:", evaldf.columns.tolist())
    print("ans:", ans.columns.tolist())
    print("unans:", unans.columns.tolist())

    print("\nVariables containing RAG data:")
    for name, value in list(locals().items()):
        if hasattr(value, "columns"):
            print(name, value.columns.tolist())

# Attach expected facts to generated RAG answers
    ans = ans.merge(
        evaldf[["question", "expected_fact"]],
        on="question",
        how="left"
    )

    rag_summary = {
        "chunk_count_400_60": len(docs),
        "top3_file_hits": int(ans.hit_at_3.sum()),
        "top1_file_hits": int(
            (ans.top1_source == ans.expected_file).sum()
        ),
        "answerable_top1_similarity_min": float(
            ans.top1_similarity.min()
        ),
        "answerable_top1_similarity_max": float(
            ans.top1_similarity.max()
        ),
        "unanswerable_top1_similarity_min": float(
            unans.top1_similarity.min()
        ),
        "unanswerable_top1_similarity_max": float(
            unans.top1_similarity.max()
        ),
        "grounded_expected_facts": int(
            sum(
                str(r.expected_fact).lower() in str(r.grounded_answer).lower()
                for r in ans[
                    ans.expected_file.fillna("") != ""
             ].itertuples()
            )
        ),
        "unanswerable_fallbacks": int(
            sum(
                x == "I don't have enough information to answer that."
                for x in unans.grounded_answer
            )
        ),
        "ungrounded_unique_answers": int(
            unans.ungrounded_answer.nunique()
        ),
        "keyword_baseline_top1_correct": int(sum(baseline))
    }

    extraction_summary={'status':pd.Series([x['status'] for x in rows]).value_counts().to_dict(),'first_failure_kinds':pd.Series(first_failure_kinds).value_counts().to_dict(),'first_attempt_valid':sum(x['attempts']==1 and x['status']=='valid' for x in rows),'valid_after_retry':sum(x['attempts']==2 and x['status']=='valid' for x in rows),'manual_review':sum(x['status']=='manual_review' for x in rows),'recovered_rate_limits':extraction_recovered,'valid_records':len(valid_records),'wants_refund_true':sum(bool(x['wants_refund']) for x in valid_records),'null_subscriber_id':sum(x['subscriber_id'] is None for x in valid_records)}
    (OUT/'part_d_summary.json').write_text(json.dumps({'client_demos':{'missing_auth':bad_auth,'wrong_url':wrong_url,'finish_reason':short,'no_memory':alone,'with_history':with_context,'recovered_rate_limits':retry_calls,'total_post_calls':mock_llm._state['calls']},'classifier':{k:{'valid':sum(x in classify_labels for x in results[k]),'correct':sum(a==b for a,b in zip(results[k],readable.true_category)),'recovered_rate_limits':results[k+'_recovered']} for k in ['weak','zero','few']},'extraction':extraction_summary,'few_shot_mistakes':readable.loc[[a!=b for a,b in zip(results['few'],readable.true_category)],['ticket_id','text','true_category']].to_dict('records'),'rag':rag_summary,'rag_small_chunks':small_summary},indent=2,default=str))
    print('Policy RAG evaluation saved; chunks',len(docs),'rows',len(evalrows),'small chunk results',small_summary)
if __name__=='__main__': main()
