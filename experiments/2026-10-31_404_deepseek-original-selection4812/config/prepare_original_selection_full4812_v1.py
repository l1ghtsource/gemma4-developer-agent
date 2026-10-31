import hashlib,json,shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC,datetime
from pathlib import Path
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v22';J=B/'original-selection-full4812-v1'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2)
assert not J.exists()
assert json.loads((B/'original-selection-cpu-v1/completed.json').read_text())['passed']
candidates=B/'corpus-v2/candidates.jsonl'
assert sha(candidates)=='47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
with candidates.open() as f:entries=[json.loads(line) for line in f]
ids=[e['task_id'] for e in entries];assert len(ids)==len(set(ids))==4812
pins={str(S/p):h for p,h in json.loads((B/'source-v22-manifest.json').read_text()).items()}
for p in [B/n for n in ['source-v22-manifest.json','original-selection-cpu-v1/completed.json','original-selection-cpu-v1/official-result.json','original-selection-cpu-v1/serving-result.json','config-evidence-thinking-v1.json','prepare_original_selection_full4812_v1.py','own_original_selection_full4812_v1.py','corpus-v2/candidates.jsonl','corpus-v2/input-manifest.json','corpus-v2/deduplication.json']]:pins[str(p)]=sha(p)
for e in entries:
 old=pins.setdefault(e['snapshot'],e['snapshot_sha256']);assert old==e['snapshot_sha256']
print(json.dumps({'phase':'verifying_frozen_inputs','files':len(pins),'tasks':len(ids)}),flush=True)
def check(item):
 p,h=item;return p if sha(Path(p))!=h else None
with ThreadPoolExecutor(max_workers=4) as pool:bad=[p for p in pool.map(check,pins.items()) if p]
assert not bad,bad
J.mkdir();save(J/'task-ids.json',ids);pins[str(J/'task-ids.json')]=sha(J/'task-ids.json')
shutil.copyfile(B/'config-evidence-thinking-v1.json',J/'config.json');pins[str(J/'config.json')]=sha(J/'config.json')
selection={'kind':'all_frozen_allowed_originals','count':4812,'source_counts':{s:sum(e['provenance']['source']==s for e in entries) for s in sorted({e['provenance']['source'] for e in entries})},'order':'unchanged corpus-v2 physical JSONL order','original_candidates_sha256':sha(candidates),'old_answers_used':False,'repairs':False,'protected_isolation':'unchanged frozen corpus-v2','human_instruction_date':'2026-10-31'}
save(J/'selection.json',selection);pins[str(J/'selection.json')]=sha(J/'selection.json')
reg={'scope':'task_issue_test_curation_v1','experiment_id':'2026-10-31_404_deepseek-original-selection4812','registered_at_utc':datetime.now(UTC).isoformat(),'protocol':'repository_review_v3','selection_mode':'originals_only_full_corpus','human_authorized_full_corpus':True,'reference_review_enabled':False,'candidates':str(candidates),'output':str(J/'outputs'),'config':str(J/'config.json'),'task_ids':ids,'workers':2,'repair_rounds':0,'repository_limits':None,'max_model_requests':None,'test_review_policy':str(S/'src/gemma4_agent/task_curation/repository_single_tests.md'),'input_hashes':pins,'selection':selection,'hypothesis':'Select unchanged originals with no issue solution disclosure and issue-aligned tests from all4812 allowed corpus rows. No repair, reference judgment or previous-answer input. Incomplete review is not semantic invalidity; acceptance is not native/RL qualification.'}
save(J/'registration.json',reg);print(json.dumps({'registration_sha256':sha(J/'registration.json'),'task_ids_sha256':sha(J/'task-ids.json'),'pins':len(pins),'selection':selection}),flush=True)
