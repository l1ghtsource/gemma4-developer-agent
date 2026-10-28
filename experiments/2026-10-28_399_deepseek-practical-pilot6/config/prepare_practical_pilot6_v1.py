import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v18';J=B/'practical-pilot6-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False)
assert not J.exists()
assert json.loads((B/'practical-review-cpu-v1/completed.json').read_text())['passed']
assert json.loads((B/'practical-controls-selected-review-v1/report.json').read_text())['bounded_original_task_pilot_may_launch']
for n in ('live-practical-review-exit-v1.json','live-practical-positive-exit-v2.json'):
    e=json.loads((B/n).read_text());assert e['owned_group_absent'] and not Path('/proc/'+str(e['pid'])).exists()
corpus=B/'corpus-v2/candidates.jsonl'
assert sha(corpus)=='47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
assert sha(B/'source-v18-manifest.json')=='8ef14a56aabee37b27e500aa8f654fe77ad0a4bb06dc5958a9679cc90a4d1bfa'
ids=['own_mined:0xku__kon-72:626ac368d457','own_mined:Continuum-AI-Corp__OrcaRouter-Lite-149:0bd5a51072e2','own_mined:Corvia__django-tenant-users-848:124d84ad8536','own_mined:0xku__kon-20:f34b5a5793a5','own_mined:0xku__kon-107:d7d609e7ff7f','own_mined:3YOURMIND__django-migration-linter-300:44665dc2b3aa']
with corpus.open() as f:rows={r['task_id']:r for line in f if line.strip() for r in [json.loads(line)]}
entries=[rows[k] for k in ids];assert all(not r.get('exclusion') for r in entries)
pins={str(S/p):h for p,h in json.loads((B/'source-v18-manifest.json').read_text()).items()}
for n in ('source-v18-manifest.json','config-evidence-thinking-v1.json','practical-review-cpu-v1/completed.json','practical-controls-selected-review-v1/report.json','live-practical-positive-control-v2/completed.json','live-practical-review-controls-v1/completed.json','prepare_practical_pilot6_v1.py','own_practical_pilot6_v1.py','corpus-v2/candidates.jsonl','corpus-v2/input-manifest.json','corpus-v2/deduplication.json'):pins[str(B/n)]=sha(B/n)
for r in entries:pins[r['snapshot']]=r['snapshot_sha256']
assert all(sha(Path(p))==h for p,h in pins.items())
J.mkdir()
with (J/'candidates.jsonl').open('x') as f:
    for r in entries:f.write(json.dumps(r,ensure_ascii=False)+'\n')
save(J/'task-ids.json',ids)
config=json.loads((B/'config-evidence-thinking-v1.json').read_text());config.update(tasks=6,workers=2);save(J/'config.json',config)
for n in ('task-ids.json','candidates.jsonl','config.json'):pins[str(J/n)]=sha(J/n)
reg={'scope':'task_issue_test_curation_v1','experiment_id':'2026-10-28_399_deepseek-practical-pilot6','registered_at_utc':datetime.now(UTC).isoformat(),'protocol':'practical_review_v1','candidates':str(J/'candidates.jsonl'),'output':str(J/'outputs'),'config':str(J/'config.json'),'task_ids':ids,'workers':2,'repair_rounds':2,'max_model_requests':48,'call_timeout_seconds':3600,'controller_timeout_seconds':43200,'completion_tokens_per_call_requested':65536,'minimum_context_headroom':16384,'serialization_reserve':1024,'context_tokens':131072,'temperature':1.0,'top_p':0.95,'reasoning_effort':'low','thinking':True,'seed':None,'input_hashes':pins,'hypothesis':'Ordinary sampling plus explicit pre-fix context and complete root project metadata reduce repetitive reasoning and false missing-context decisions in the simple two-review pipeline. Bundle, not isolated causality or paired RNG.','selection':'Six development-exposed original allowed tasks: three prior loop sources and three context/semantic cases, including a genuine docs-versus-runtime mismatch. Not heldout or a population sample. Original corpus rows only; no previous answers or derived tasks in model inputs.','decision_rule':'Inspect every outcome and repair. Repeated truncation, newly invalid repairs or confirmed false acceptance blocks broadening. A conservative hold is not a technical error or proof of a bad task. Fewer technical errors on this selected sample does not clear a full queue.','native_execution':False,'training':False,'full_queue_authorized':False,'originals_immutable':True}
reg.update({k+'_policy':str(S/'src/gemma4_agent/task_curation'/v) for k,v in {'test_review':'practical_tests.md','reference_review':'practical_reference.md','repair':'practical_repair.md'}.items()})
save(J/'registration.json',reg)
print(json.dumps({'registration_sha256':sha(J/'registration.json'),'task_ids_sha256':sha(J/'task-ids.json'),'pins':len(pins),'tasks':len(entries)}))
