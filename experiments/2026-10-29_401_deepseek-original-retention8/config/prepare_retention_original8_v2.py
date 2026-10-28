import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v19';J=B/'retention-original8-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,ensure_ascii=False)
assert not J.exists()
assert (B/'repository-pilot2-v1/owner-completed.json').exists()
assert json.loads((B/'repository-pilot2-v1/controller-exit.json').read_text())['owned_group_absent']
assert json.loads((B/'repository-review-serving-cpu-v2/completed.json').read_text())['passed']
assert json.loads((B/'live-repository-review-controls-v1/selected-review-v1/report.json').read_text())['bounded_original_task_pilot_may_launch']
e=json.loads((B/'live-repository-review-controls-v1/controller-exit.json').read_text());assert e['owned_group_absent'] and not Path('/proc/'+str(e['pid'])).exists()
corpus=B/'corpus-v2/candidates.jsonl'
assert sha(corpus)=='47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
assert sha(B/'source-v19-manifest.json')=='c5821edde6ed71ed42a4274bcfe5ed9287ee56a433673866f750fb622b01a227'
ids=['own_mined:Bachmann1234__diff_cover-637:b671c1e3e647', 'own_mined:executablebooks__MyST-Parser-1133:e4ff67652bd8', 'own_mined:Fatal1ty__mashumaro-192:82c351f70856', 'own_mined:pre-commit__pre-commit-hooks-1014:19f1638e3455', 'own_mined:dottxt-ai__outlines-1795:e31894d86896', 'own_mined:asottile__pyupgrade-939:d6f0600d4321', 'own_mined:petl-developers__petl-721:b40d0c5e98cc', 'own_mined:danieldeer__seriousdb-180:7bf834529c50']
with corpus.open() as f:rows={r['task_id']:r for line in f if line.strip() for r in [json.loads(line)]}
entries=[rows[k] for k in ids];assert all(not r.get('exclusion') for r in entries)
pins={str(S/p):h for p,h in json.loads((B/'source-v19-manifest.json').read_text()).items()}
for n in ('source-v19-manifest.json','config-evidence-thinking-v1.json','repository-review-serving-cpu-v2/completed.json','live-repository-review-controls-v1/selected-review-v1/report.json','live-repository-review-controls-v1/completed.json','prepare_retention_original8_v2.py','own_retention_original8_v1.py','corpus-v2/candidates.jsonl','corpus-v2/input-manifest.json','corpus-v2/deduplication.json'):pins[str(B/n)]=sha(B/n)
for r in entries:pins[r['snapshot']]=r['snapshot_sha256']
labels=json.loads((B/'retention-original8-labels-v1.json').read_text())
assert [x['task_id'] for x in labels['items']]==ids
pins[str(B/'retention-original8-labels-v1.json')]=sha(B/'retention-original8-labels-v1.json')
for n in ['prepare_retention_original8_v1.py','retention-preparation-v1-failure.json']:pins[str(B/n)]=sha(B/n)
fields='task_id repo family pool domain pr_number pr_url issue_numbers issue_urls base_commit fix_commit first_fix_at created_at problem_statement problem_sha256 license_spdx patch_sha256 test_patch_sha256 production_paths test_paths snapshot_sha256 license_at_base_sha256 provenance'.split()
for r in entries:
    a=B/'corpus-v2/assets'/r['native_provenance']['task_id']
    c=json.loads((a/'candidate.json').read_text());v=json.loads((a/'verification.json').read_text())
    assert sha(a/'verification.json')==r['native_provenance']['verification_sha256']
    assert hashlib.sha256(json.dumps({k:c[k] for k in fields},ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==v['candidate_sha256']
    assert c['snapshot_sha256']==r['snapshot_sha256'] and c['base_commit']==r['task']['base_commit']
    for k,field in [('patch','patch_sha256'),('test_patch','test_patch_sha256'),('problem_statement','problem_sha256')]:assert hashlib.sha256(r['task'][k].encode()).hexdigest()==c[field]
    assert v['status']=='accepted' and v['required_f2p'] and not v['reasons']
    for repeat in [0,1]:
        stages={x['stage']:x for x in v['stages'] if x['repeat']==repeat}
        assert stages['base']['exit_code']==stages['gold']['exit_code']==0
        assert all(stages['test_only']['tests'][k]=='fail' and stages['gold']['tests'][k]=='pass' for k in v['required_f2p'])
        assert all(stages['base']['tests'][k]==stages['gold']['tests'][k]=='pass' for k in v['required_p2p'])
        assert all(stages['test_only']['tests'][k]=='pass' for k in set(v['required_p2p'])-set(v['required_f2p']))
    for n in ['candidate.json','verification.json','export-checks.json']:pins[str(a/n)]=sha(a/n)

assert all(sha(Path(p))==h for p,h in pins.items())
J.mkdir()
with (J/'candidates.jsonl').open('x') as f:
    for r in entries:f.write(json.dumps(r,ensure_ascii=False)+'\n')
save(J/'task-ids.json',ids)
config=json.loads((B/'config-evidence-thinking-v1.json').read_text());config.update(tasks=8,workers=2);save(J/'config.json',config)
for n in ('task-ids.json','candidates.jsonl','config.json'):pins[str(J/n)]=sha(J/n)
reg={'scope':'task_issue_test_curation_v1','experiment_id':'2026-10-29_401_deepseek-original-retention8','registered_at_utc':datetime.now(UTC).isoformat(),'protocol':'repository_review_v1','candidates':str(J/'candidates.jsonl'),'output':str(J/'outputs'),'config':str(J/'config.json'),'task_ids':ids,'workers':2,'repair_rounds':0,'repository_limits':{'max_model_calls':12,'max_tool_calls':48},'max_model_requests':192,'call_timeout_seconds':3600,'controller_timeout_seconds':None,'completion_tokens_per_call_requested':65536,'minimum_context_headroom':16384,'serialization_reserve':1024,'context_tokens':131072,'temperature':1.0,'top_p':0.95,'reasoning_effort':'low','thinking':True,'seed':None,'input_hashes':pins,'hypothesis':'Measure original-task retention of unchanged source19 on8 prospectively source-reviewed and historically native-verified positive controls. Repair is disabled; only original acceptance counts.','selection':'Eight own-mined originals selected from deterministic short-change candidate order after source review; prospective labels and old native verification never sent to model. Not heldout, random population estimate or exhaustive correctness.','decision_rule':'Count every nonaccept as operational retention loss, then adjudicate semantic refusal against original source. Do not exclude failures post hoc. Any unexplained loss blocks full queue. Eight passes cannot establish near-perfect corpus recall.','native_execution':False,'training':False,'full_queue_authorized':False,'originals_immutable':True}
reg.update({k+'_policy':str(S/'src/gemma4_agent/task_curation'/v) for k,v in {'test_review':'repository_tests.md','reference_review':'repository_reference.md','repair':'repository_repair.md'}.items()})
save(J/'registration.json',reg)
print(json.dumps({'registration_sha256':sha(J/'registration.json'),'task_ids_sha256':sha(J/'task-ids.json'),'pins':len(pins),'tasks':len(entries)}))
