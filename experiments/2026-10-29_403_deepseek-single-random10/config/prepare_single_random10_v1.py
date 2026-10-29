import hashlib,json,shutil
from datetime import UTC,datetime
from pathlib import Path
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v21';J=B/'single-review-random10-v1';SEL=B/'single-review-random10-selection-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2)
assert not J.exists()
assert sha(B/'source-v21-manifest.json')=='ef4ce2c41a0faa45a23eacfc407c7fd305a8ec509d732b86b11a3ecb33aeea7a'
assert json.loads((B/'single-review-cpu-v1/official-result.json').read_text())['passed']
assert json.loads((B/'single-review-serving-cpu-v2/completed.json').read_text())['passed']
assert sha(B/'corpus-v2/candidates.jsonl')=='47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
selection=json.loads((SEL/'selection.json').read_text());assert sha(SEL/'candidates.jsonl')==selection['candidates_sha256']
with (SEL/'candidates.jsonl').open() as f:entries=[json.loads(x) for x in f]
ids=json.loads((SEL/'task-ids.json').read_text());assert ids==[e['task_id'] for e in entries] and len(ids)==10
with (B/'corpus-v2/candidates.jsonl').open() as f:originals={r['task_id']:r for line in f if (r:=json.loads(line))['task_id'] in ids}
assert entries==[originals[i] for i in ids]
pins={str(S/p):h for p,h in json.loads((B/'source-v21-manifest.json').read_text()).items()}
for p in [B/n for n in ['source-v21-manifest.json','single-review-cpu-v1/official-result.json','single-review-serving-cpu-v2/completed.json','single-review-serving-cpu-v2/serving-result.json','config-evidence-thinking-v1.json','prepare_single_random10_v1.py','own_single_random10_v1.py','corpus-v2/candidates.jsonl','corpus-v2/input-manifest.json','corpus-v2/deduplication.json']]+[SEL/n for n in ['selection.json','candidates.jsonl','task-ids.json']]:pins[str(p)]=sha(p)
for e in entries:pins[e['snapshot']]=e['snapshot_sha256']
assert all(sha(Path(p))==h for p,h in pins.items())
J.mkdir()
for n in ['candidates.jsonl','task-ids.json','selection.json']:shutil.copyfile(SEL/n,J/n);pins[str(J/n)]=sha(J/n)
shutil.copyfile(B/'config-evidence-thinking-v1.json',J/'config.json');pins[str(J/'config.json')]=sha(J/'config.json')
reg={'scope':'task_issue_test_curation_v1','experiment_id':'2026-10-29_403_deepseek-single-random10','registered_at_utc':datetime.now(UTC).isoformat(),'protocol':'repository_review_v3','candidates':str(J/'candidates.jsonl'),'output':str(J/'outputs'),'config':str(J/'config.json'),'task_ids':ids,'workers':2,'repair_rounds':1,'repository_limits':None,'max_model_requests':None,'test_review_policy':str(S/'src/gemma4_agent/task_curation/repository_single_tests.md'),'repair_policy':str(S/'src/gemma4_agent/task_curation/repository_repair.md'),'input_hashes':pins,'selection':selection,'reference_review_enabled':False,'hypothesis':'Smoke the single issue/test review and optional one-repair branch on10 seeded random originals from all4812 allowed rows. No outcome filtering, replacements, prior answers or reference consistency claim.'}
save(J/'registration.json',reg);print(json.dumps({'registration_sha256':sha(J/'registration.json'),'task_ids_sha256':sha(J/'task-ids.json'),'pins':len(pins)}))
