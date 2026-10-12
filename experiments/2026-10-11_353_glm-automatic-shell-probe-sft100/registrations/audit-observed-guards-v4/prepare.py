import hashlib,json,os,shutil,subprocess,tarfile
from datetime import UTC,datetime
from pathlib import Path
base=Path('/data/projects/ryzhichkin/gemma4-developer-agent')
exp=base/'experiments/2026-10-11_353_glm-automatic-shell-probe-sft100'
diag=base/'.runtime/diagnostics/teacher-factory/20261012/compression-refinement'
reg=exp/'registrations/audit-observed-guards-v4'
assert not reg.exists()
state=json.loads((base/'.runtime/diagnostics/teacher-factory/20261011/scalable-state.json').read_text())
assert state['status']=='full100_complete' and state['experiment']==exp.name
assert not (Path('/proc')/str(state['pid'])/'cmdline').exists()
shutil.copytree(exp/'registrations/audit-observed-guards-v3/source',reg/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copy2(diag/'audit-run.py',reg/'run.py');shutil.copy2(diag/'prepare-audit.py',reg/'prepare.py');shutil.copy2(diag/'audit-source-check.log',reg/'checks.log')
root=Path(state['root'])
inputs=[exp/'run.json',root/'config.json',root/'manifest.json',root/'automatic-approval.json',root/'sft-audit.json',root/'sft-approved.jsonl',reg/'run.py',reg/'prepare.py',reg/'checks.log']
inputs+=[p for tree in [reg/'source',exp/'config/official-sdk'] for p in tree.rglob('*') if p.is_file()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan={'schema':'registered_derived_audit_v4','registered_at_utc':datetime.now(UTC).isoformat(),'parent_run_sha256':sha(exp/'run.json'),'parent_approved_sha256':sha(root/'sft-approved.jsonl'),'failed_prior_registrations':['audit-observed-guards-v1','audit-observed-guards-v2','audit-observed-guards-v3'],'operational_correction':'Wait for owned Docker daemon and restore registered socket owner after daemon restart. Correct the diagnostic SDK counter: two guard denials plus read/edit count; official submit_patch does not count.','change':'Recognize only declared public guard denials with recomputed path/anchor/error evidence; no altered actions, observations, patches, tests, reviews or labels. Original63 and100 outcomes remain unchanged.','manual_selection':False,'judging_unchanged':True,'teacher_unchanged':True,'source':'source','destination':'output','required_gate':'Actual SDK denied write/unread edit, real source recovery, five ledger actions versus four SDK-counted actions, and forged/undeclared origin negatives, then full automatic source/native/provider/token/mask audit. No fixture outcome reused.','input_hashes':{str(p):sha(p) for p in inputs}}
(reg/'registration.json').write_text(json.dumps(plan,indent=2)+'\n')
env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1','LITELLM_LOCAL_MODEL_COST_MAP':'True','PYTHONPATH':str(base/'.runtime/teacher-deps')+':'+str(exp/'config/official-sdk')+':src:.'}
with (reg/'controller.log').open('w') as log:
 proc=subprocess.Popen([str(base/'.venv-eval/bin/python'),str(reg/'run.py')],cwd=reg/'source',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(reg/'controller.json').write_text(json.dumps({'pid':proc.pid,'registration_sha256':sha(reg/'registration.json')})+'\n')
print(json.dumps({'pid':proc.pid,'registration':str(reg)}))
