import hashlib,json,shutil
from datetime import UTC,datetime
from pathlib import Path
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v20';J=B/'direct-retention8-v1';OLD=B/'retention-original8-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False)
assert not J.exists()
assert sha(S.parent/'source-v20-manifest.json')=='a2772d0f727d96e1afb576f2cf34a08ccf0c120bee9e5ad3dba09965b7db4457'
assert json.loads((B/'direct-review-cpu-v1/completed.json').read_text())['passed']
assert json.loads((B/'live-direct-review-controls-v1/selected-review-v1/report.json').read_text())['passed']
for parent in [OLD,B/'live-direct-review-controls-v1']:
 e=json.loads((parent/'controller-exit.json').read_text());assert e['returncode']==0 and e['owned_group_absent'] and not Path('/proc',str(e['pid'])).exists()
old=json.loads((OLD/'registration.json').read_text());ids=old['task_ids'];assert len(ids)==8
assert sha(OLD/'task-ids.json')=='8d1aeabfad723f0ac4814d6a13653c647e08a54d44384809ac73481a449dc7c8'
assert sha(B/'retention-original8-labels-v1.json')=='8d3a2ef33fdd98df6c01679e26db66f7d588cfaae1725882901d66f100770c7a'
assert sha(B/'corpus-v2/candidates.jsonl')=='47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
rows={}
with (B/'corpus-v2/candidates.jsonl').open() as f:
 for line in f:
  row=json.loads(line)
  if row['task_id'] in ids:rows[row['task_id']]=row
entries=[rows[i] for i in ids]
assert entries==[json.loads(x) for x in (OLD/'candidates.jsonl').read_text().splitlines()]
pins={str(S/p):h for p,h in json.loads((B/'source-v20-manifest.json').read_text()).items()}
for n in ['source-v20-manifest.json','config-evidence-thinking-v1.json','direct-review-cpu-v1/completed.json','live-direct-review-controls-v1/selected-review-v1/report.json','prepare_direct_retention8_v1.py','own_direct_retention8_v1.py','corpus-v2/candidates.jsonl','corpus-v2/input-manifest.json','corpus-v2/deduplication.json','retention-original8-labels-v1.json']:
 pins[str(B/n)]=sha(B/n)
for row in entries:
 pins[row['snapshot']]=row['snapshot_sha256']
 asset=B/'corpus-v2/assets'/row['native_provenance']['task_id']
 for n in ['candidate.json','verification.json','export-checks.json']:
  p=asset/n;assert sha(p)==old['input_hashes'][str(p)];pins[str(p)]=sha(p)
assert all(sha(Path(p))==h for p,h in pins.items())
J.mkdir()
for n in ['candidates.jsonl','task-ids.json','config.json']:shutil.copyfile(OLD/n,J/n);pins[str(J/n)]=sha(J/n)
reg={k:v for k,v in old.items() if k!='input_hashes'}
reg.update(experiment_id='2026-10-29_402_deepseek-direct-retention8',registered_at_utc=datetime.now(UTC).isoformat(),protocol='repository_review_v2',candidates=str(J/'candidates.jsonl'),output=str(J/'outputs'),config=str(J/'config.json'),repository_limits=None,max_model_requests=None,input_hashes=pins,hypothesis='Measure unchanged-original retention on the exact8 prospective controls from401 using source20 direct source-first review without step caps. Zero repairs; all8 stay in denominator.',selection='Exact same8 development-exposed source rows and frozen prelabels as401, no re-selection or old answers supplied. Not heldout or a population estimate.',comparison='Bundle: complete core files up front, concise policies, whole-file default and no call caps. Same model/sampling, not isolated causality, paired random seeds or equal consumed compute.')
reg.update({k+'_policy':str(S/'src/gemma4_agent/task_curation'/v) for k,v in {'test_review':'repository_direct_tests.md','reference_review':'repository_direct_reference.md','repair':'repository_repair.md'}.items()})
save(J/'registration.json',reg)
print(json.dumps({'registration_sha256':sha(J/'registration.json'),'task_ids_sha256':sha(J/'task-ids.json'),'pins':len(pins),'tasks':8}))
