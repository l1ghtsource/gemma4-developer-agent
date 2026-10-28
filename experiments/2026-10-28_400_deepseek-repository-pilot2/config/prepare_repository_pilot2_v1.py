import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v19';J=B/'repository-pilot2-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False)
assert not J.exists()
assert json.loads((B/'repository-review-serving-cpu-v2/completed.json').read_text())['passed']
assert json.loads((B/'live-repository-review-controls-v1/selected-review-v1/report.json').read_text())['bounded_original_task_pilot_may_launch']
e=json.loads((B/'live-repository-review-controls-v1/controller-exit.json').read_text());assert e['owned_group_absent'] and not Path('/proc/'+str(e['pid'])).exists()
corpus=B/'corpus-v2/candidates.jsonl'
assert sha(corpus)=='47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
assert sha(B/'source-v19-manifest.json')=='c5821edde6ed71ed42a4274bcfe5ed9287ee56a433673866f750fb622b01a227'
ids=['own_mined:0xku__kon-72:626ac368d457','own_mined:Corvia__django-tenant-users-848:124d84ad8536']
with corpus.open() as f:rows={r['task_id']:r for line in f if line.strip() for r in [json.loads(line)]}
entries=[rows[k] for k in ids];assert all(not r.get('exclusion') for r in entries)
pins={str(S/p):h for p,h in json.loads((B/'source-v19-manifest.json').read_text()).items()}
for n in ('source-v19-manifest.json','config-evidence-thinking-v1.json','repository-review-serving-cpu-v2/completed.json','live-repository-review-controls-v1/selected-review-v1/report.json','live-repository-review-controls-v1/completed.json','prepare_repository_pilot2_v1.py','own_repository_pilot2_v1.py','corpus-v2/candidates.jsonl','corpus-v2/input-manifest.json','corpus-v2/deduplication.json'):pins[str(B/n)]=sha(B/n)
for r in entries:pins[r['snapshot']]=r['snapshot_sha256']
assert all(sha(Path(p))==h for p,h in pins.items())
J.mkdir()
with (J/'candidates.jsonl').open('x') as f:
    for r in entries:f.write(json.dumps(r,ensure_ascii=False)+'\n')
save(J/'task-ids.json',ids)
config=json.loads((B/'config-evidence-thinking-v1.json').read_text());config.update(tasks=2,workers=2);save(J/'config.json',config)
for n in ('task-ids.json','candidates.jsonl','config.json'):pins[str(J/n)]=sha(J/n)
reg={'scope':'task_issue_test_curation_v1','experiment_id':'2026-10-28_400_deepseek-repository-pilot2','registered_at_utc':datetime.now(UTC).isoformat(),'protocol':'repository_review_v1','candidates':str(J/'candidates.jsonl'),'output':str(J/'outputs'),'config':str(J/'config.json'),'task_ids':ids,'workers':2,'repair_rounds':1,'repository_limits':{'max_model_calls':12,'max_tool_calls':48},'max_model_requests':120,'call_timeout_seconds':3600,'controller_timeout_seconds':None,'completion_tokens_per_call_requested':65536,'minimum_context_headroom':16384,'serialization_reserve':1024,'context_tokens':131072,'temperature':1.0,'top_p':0.95,'reasoning_effort':'low','thinking':True,'seed':None,'input_hashes':pins,'hypothesis':'Repository list/search/read access resolves missing-local-source decisions while retaining separate test and reference review, minimal repairs and fresh source-only rejudge. Native interaction is a bundle, not isolated causality or paired RNG.','selection':'Two development-exposed original allowed tasks previously held for repository context: kon72 and django-tenant-users848. Original corpus rows only; no old answers or repaired tasks as inputs. Not heldout or representative.','decision_rule':'Inspect both full outcomes and all repairs, actual retrieval and costs. Missing local files should be found when present; genuine unresolved semantics may remain. Technical failure or invalid accepted repair blocks broadening. No full queue clearance.','native_execution':False,'training':False,'full_queue_authorized':False,'originals_immutable':True}
reg.update({k+'_policy':str(S/'src/gemma4_agent/task_curation'/v) for k,v in {'test_review':'repository_tests.md','reference_review':'repository_reference.md','repair':'repository_repair.md'}.items()})
save(J/'registration.json',reg)
print(json.dumps({'registration_sha256':sha(J/'registration.json'),'task_ids_sha256':sha(J/'task-ids.json'),'pins':len(pins),'tasks':len(entries)}))
