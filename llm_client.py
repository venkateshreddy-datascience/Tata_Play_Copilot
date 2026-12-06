import os,time
import mock_llm
BASE_DELAY=0.05
LIVE_URL=os.getenv('LLM_URL','https://openrouter.ai/api/v1/chat/completions')
def call_llm(messages,temperature=0.0,max_tokens=300):
    """Call the offline mock by default; optional live mode uses an environment key."""
    live=os.getenv('LLM_MODE','mock').lower()=='live'
    headers={'Content-Type':'application/json','Authorization':'Bearer '+(os.getenv('LLM_API_KEY','mock-token') if live else 'mock-token')}
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    if live:
        import requests
        post=lambda: requests.post(LIVE_URL,headers=headers,json=payload,timeout=60)
    else:
        post=lambda: mock_llm.post(mock_llm.URL,headers=headers,json=payload)
    for n in range(4):
        response=post()
        if response.status_code==200:
            body=response.json(); choice=body['choices'][0]
            if choice.get('finish_reason')=='length': print('WARNING: response truncated (finish_reason=length)')
            return choice['message']['content']
        if response.status_code==429 and n<3:
            time.sleep(BASE_DELAY*(2**n)); continue
        raise RuntimeError(f"LLM request failed: HTTP {response.status_code} {response.text}")
    raise RuntimeError('LLM request failed after 3 retries')
