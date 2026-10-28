import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v17'
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2)
assert not (B/'simple-sampling-probe3-owner-v1.json').exists()
script=B/'probe_simple_sampling_v1.py'
save(B/'simple-sampling-probe3-owner-v1.json',{'pid':os.getpid(),'pgid':os.getpgid(0),'start_ticks':Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19],'helper_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'owner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'wall_bound':12000})
env=os.environ|{'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1','PYTHONPATH':':'.join([str(S/'src'),str(S),str(B),str(R/'.runtime/teacher-deps'),str(R/'experiments/2026-10-14_359_glm-causal-reasoning-sft1000/config/official-sdk')])}
start=time.monotonic()
with (B/'simple-sampling-probe3-v1.log').open('x') as log:
    child=subprocess.Popen([str(R/'.venv-eval/bin/python'),'-B',str(script)],cwd=S,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(B/'simple-sampling-probe3-started-v1.json',{'pid':child.pid,'pgid':os.getpgid(child.pid),'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]})
    try:code=child.wait(timeout=12000)
    except subprocess.TimeoutExpired:
        child.terminate();code=child.wait(timeout=60)
absent=True
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():continue
    try:
        if int((entry/'stat').read_text().rsplit(')',1)[1].split()[2])==child.pid:absent=False
    except (FileNotFoundError,ProcessLookupError):pass
save(B/'simple-sampling-probe3-exit-v1.json',{'returncode':code,'seconds':time.monotonic()-start,'pid':child.pid,'pid_absent':not Path(f'/proc/{child.pid}').exists(),'owned_group_absent':absent})
print(json.dumps({'returncode':code,'seconds':time.monotonic()-start}))
