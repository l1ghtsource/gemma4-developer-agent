import hashlib,json,os,shutil,subprocess
from datetime import UTC,datetime
from pathlib import Path

BASE=Path('/data/projects/ryzhichkin/gemma4-developer-agent')
DIAG=BASE/'.runtime/diagnostics/teacher-factory/20261013/reasoning-restart'
GATE=DIAG/'capability-v14'
PACKAGE=DIAG/'full1000-package-v1'
ROOT=BASE/'data/trajectories/glm-w4-causal-reasoning-1000-v1'
PARENT=BASE/'data/trajectories/glm-w4-automatic-guarded-action-1000-v1'


def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')

def main():
 assert not PACKAGE.exists() and not ROOT.exists(),'No prepared or registered replacement'
 registration=json.loads((GATE/'registration.json').read_text())
 for group in ['source_hashes','inputs']:
  for name,expected in registration[group].items():assert sha(GATE/name)==expected,name
 for folder in ['source','official-sdk','policy']:
  shutil.copytree(GATE/folder,PACKAGE/'config'/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc','._*'))
 config=json.loads((GATE/'config.json').read_text())|{'tasks':1000,'workers':8,'teacher_attempts':3}
 save(PACKAGE/'config/collection.json',config)
 source=PACKAGE/'config/source'
 env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1','LITELLM_LOCAL_MODEL_COST_MAP':'True','PYTHONPATH':':'.join([str(BASE/'.runtime/teacher-deps'),str(PACKAGE/'config/official-sdk'),str(source/'src'),str(source)])}
 with (DIAG/'prepare-full1000.log').open('w') as log:
  subprocess.run([str(BASE/'.venv-eval/bin/python'),'-m','scripts.trajectories.collect','revise','--parent',str(PARENT),'--output',str(ROOT),'--config',str(PACKAGE/'config/collection.json'),'--policy',str(PACKAGE/'config/policy')],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 ids=[r['instance_id'] for r in map(json.loads,(ROOT/'tasks.jsonl').read_text().splitlines())]
 assert len(ids)==len(set(ids))==1000
 assert (ROOT/'tasks.jsonl').read_bytes()==(PARENT/'tasks.jsonl').read_bytes()
 assert (ROOT/'evaluator/tasks.jsonl').read_bytes()==(PARENT/'evaluator/tasks.jsonl').read_bytes()
 manifest=json.loads((ROOT/'manifest.json').read_text());old=json.loads((PARENT/'manifest.json').read_text())
 for iid,binding in manifest['bindings'].items():
  archive=json.loads((Path(binding['evidence'])/'image-archive.json').read_text())
  before=json.loads((Path(old['bindings'][iid]['evidence'])/'image-archive.json').read_text())
  assert {k:v for k,v in archive.items() if k!='path'}=={k:v for k,v in before.items() if k!='path'}
 save(PACKAGE/'splits/task_ids.json',ids)
 shutil.copy2(ROOT/'manifest.json',PACKAGE/'splits/cohort-manifest.json')
 save(DIAG/'full1000-prepared.json',{'prepared_not_registered':True,'inference_started':False,'root':str(ROOT),'package':str(PACKAGE),'planned':1000,'families':manifest['n_families'],'same_exact_ids_order_issues_patches_environments':True,'fresh_all_stages':True,'teacher_or_fixture_outcomes_reused':False,'source_registration_sha256':sha(GATE/'registration.json'),'tasks_sha256':sha(ROOT/'tasks.jsonl'),'manifest_sha256':sha(ROOT/'manifest.json'),'at_utc':datetime.now(UTC).isoformat()})
 print((DIAG/'full1000-prepared.json').read_text())


if __name__=='__main__':main()
