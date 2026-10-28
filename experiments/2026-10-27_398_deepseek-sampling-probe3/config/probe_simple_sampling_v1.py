import asyncio
import json
import os
import urllib.request
from datetime import UTC,datetime
from pathlib import Path
import httpx
from gemma4_agent.task_curation import requests
from gemma4_agent.task_curation.contracts import save,sha_file,parse_object
from gemma4_agent.task_curation.simple_review import SimpleReview
from gemma4_agent.task_curation.costs import saved_cost
from gemma4_agent.task_curation.failures import failure_record
from gemma4_agent.trajectories.contracts import CollectionConfig
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v17';J=B/'simple-sampling-probe3-v1';OLD=B/'simple-corpus4812-v1'
original_builder=requests.request_body
def changed_builder(*args,**kwargs):
    body=original_builder(*args,**kwargs);assert body['temperature']==.6
    return body|{'temperature':1.0,'top_p':.95}
async def main():
    assert not J.exists()
    assert (OLD/'human-stop-verified-v1.json').exists()
    selected=[]
    for needle in ['kon-72:','OrcaRouter-Lite-149:','django-tenant-users-848:']:
        found=[]
        for p in OLD.glob('shards/*/outputs/**/result.json'):
            result=json.loads(p.read_text())
            if needle in result['task_id']:
                stage=result['technical_failure']['stage'];assert stage.endswith('-0')
                q=p.parent/stage/'request.json';body=json.loads(q.read_text());payload=json.loads(body['messages'][1]['content'])
                assert 'problems_to_fix' not in payload and len(body['messages'])==2
                found.append({'task_id':result['task_id'],'source_request':str(q),'source_request_sha256':sha_file(q),'kind':stage.removesuffix('-0'),'messages':body['messages']})
        assert len(found)==1;selected+=found
    pins={str(S/p):h for p,h in json.loads((B/'source-v17-manifest.json').read_text()).items()}
    for row in selected:pins[row['source_request']]=row['source_request_sha256']
    for p in [Path(__file__),B/'own_probe_simple_sampling_v1.py',B/'config-evidence-thinking-v1.json']:pins[str(p)]=sha_file(p)
    assert all(sha_file(Path(p))==h for p,h in pins.items())
    J.mkdir()
    save(J/'registration.json',{'experiment_id':'2026-10-27_398_deepseek-sampling-probe3','at_utc':datetime.now(UTC).isoformat(),'pins':pins,'cases':selected,'max_live_requests':3,'workers':1,'change':'Temperature0.6 and implicit top_p become explicit temperature1.0/top_p0.95; all source-only messages/schema/budgets/LOW thinking unchanged. Fresh diagnostic arm; no answer reuse or retry.','selection':'Three deliberately selected initial-review truncations from stopped397; development-exposed, no population/paired-RNG estimate. Saved source-only request messages, never old answers, verdicts or repair histories.','reason':'Official DeepSeek recipe uses1.0/0.95; test ordinary sampling before changing model or expanding pipeline.','native_calls':0})
    config=CollectionConfig.model_validate_json((B/'config-evidence-thinking-v1.json').read_text());requests.request_body=changed_builder
    def respond(req):
        body=json.loads(req.content);assert body['temperature']==1.0 and body['top_p']==.95 and body['chat_template_kwargs']['thinking'] and body['max_tokens']==65536
        return httpx.Response(200,json={'id':'synthetic-sampling-cpu','choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'{"problems":[],"missing_context":[]}','reasoning':'synthetic'}}],'usage':{'prompt_tokens':100,'completion_tokens':20,'completion_tokens_details':{'reasoning_tokens':10}}})
    await requests.call(config,J/'cpu'/'review',selected[0]['messages'],selected[0]['kind'],protocol='simple_review_v1',transport=httpx.MockTransport(respond),count_tokens=lambda body:100)
    save(J/'cpu-completed.json',{'passed':True,'model_calls':0,'synthetic_requests':1})
    srv=json.loads((B/'serving-v1/spawned.json').read_text());p=Path('/proc')/str(srv['pid']);assert p.stat().st_uid==1517 and p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]==srv['start_ticks']=='58674714'
    argv=p.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0');assert argv==json.loads((B/'serving-v1/registration.json').read_text())['argv'];assert p.joinpath('exe').resolve()==Path(argv[0]).resolve()
    env=dict(s.split('=',1) for s in p.joinpath('environ').read_bytes().decode().split('\0') if '=' in s);assert env['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    assert urllib.request.urlopen('http://127.0.0.1:9591/health',timeout=10).status==200
    models=json.load(urllib.request.urlopen('http://127.0.0.1:9591/v1/models',timeout=10));assert models['data'][0]['root']==argv[4]
    save(J/'server-prelaunch.json',{'server':srv,'argv':argv,'models':models,'cuda':env['CUDA_VISIBLE_DEVICES']})
    outcomes=[]
    for i,row in enumerate(selected):
        root=J/f'case-{i}';root.mkdir()
        try:
            answer=await requests.call(config,root/'review',row['messages'],row['kind'],protocol='simple_review_v1')
            review=SimpleReview.model_validate(parse_object(answer)).model_dump();outcome={'task_id':row['task_id'],'status':'completed_review','review':review}
        except Exception as exc:outcome={'task_id':row['task_id'],'status':'technical_failure','failure':failure_record(exc,row['kind'])}
        outcome['cost']=saved_cost(root);save(root/'result.json',outcome);outcomes.append(outcome)
    assert all(sha_file(Path(p))==h for p,h in pins.items())
    save(J/'completed.json',{'at_utc':datetime.now(UTC).isoformat(),'outcomes':outcomes,'pins_unchanged':len(pins),'live_requests':sum(x['cost']['requests'] for x in outcomes),'native_calls':0})
    print(json.dumps({'statuses':[x['status'] for x in outcomes],'costs':[x['cost'] for x in outcomes]}),flush=True)
if __name__=='__main__':
    try:asyncio.run(main())
    except Exception as exc:
        if J.exists():save(J/'failure.json',{'type':type(exc).__name__,'error':str(exc)})
        raise
