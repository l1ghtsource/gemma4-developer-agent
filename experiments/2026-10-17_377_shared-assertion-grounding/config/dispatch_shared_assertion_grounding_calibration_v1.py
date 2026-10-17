import subprocess,os,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/teacher-factory/20261014/natural-restart';O=B/'shared-assertion-grounding-calibration-owned-attempt-v1';J=B/'shared-assertion-grounding-calibration-v1';L=B/'launch_shared_assertion_grounding_calibration_once_v1.py';receipt=B/'shared-assertion-grounding-calibration-dispatch-v1.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not receipt.exists() and not J.exists() and not O.exists()
assert sha(L)=='93095335fb1144ba3c99e28fcd0098c8c839fc507b6535fd10e93c9c800a3bd2'
assert sha(R/'experiments/2026-10-17_377_shared-assertion-grounding/run.json')=='29175d74ad3fa4ac5bfabf4bc3211536c08e807651bffd95acd61f11edfc22e2'
assert sha(B/'state.json')=='7cf934ac6ededeac1081be77ecfe79bf93efea76160493a23c94126db5a01ab4'
O.mkdir()
with (B/'shared-assertion-grounding-calibration-dispatch-stdout-v1.log').open('xb') as out,(B/'shared-assertion-grounding-calibration-dispatch-stderr-v1.log').open('xb') as err:
 p=subprocess.Popen([str(R/'.venv-eval/bin/python'),'-B',str(L)],cwd=R,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),stdout=out,stderr=err,start_new_session=True)
v={'dispatched_at_utc':datetime.now(timezone.utc).isoformat(),'launcher_pid':p.pid,'launcher_pgid':p.pid,'launcher_start_ticks':Path('/proc',str(p.pid),'stat').read_text().rsplit(')',1)[1].split()[19],'launcher_sha256':sha(L),'run_sha256':sha(R/'experiments/2026-10-17_377_shared-assertion-grounding/run.json'),'single_dispatch_no_restart':True,'actual_model_calls_require_preparer_registration_and_server_identity_check':True}
with receipt.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps({'dispatch':v,'dispatch_sha256':sha(receipt)}))
