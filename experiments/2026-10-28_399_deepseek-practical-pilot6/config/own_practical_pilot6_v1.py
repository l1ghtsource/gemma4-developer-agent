import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

R=Path('/data/projects/ryzhichkin/gemma4-developer-agent');B=R/'.runtime/diagnostics/task-curation/20261026/corpus-v1';S=B/'source-v18';J=B/'practical-pilot6-v1'
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2)
def now():return datetime.now(UTC).isoformat()
def main():
    reg=json.loads((J/'registration.json').read_text())
    assert len(reg['task_ids'])==6 and reg['max_model_requests']==48
    assert not (J/'owner-entered.json').exists() and not (J/'outputs').exists()
    save(J/'owner-entered.json',{'at_utc':now(),'pid':os.getpid(),'pgid':os.getpgid(0),'start_ticks':Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19],'registration_sha256':hashlib.sha256((J/'registration.json').read_bytes()).hexdigest()})
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in reg['input_hashes'].items())
    srv=json.loads((B/'serving-v1/spawned.json').read_text());p=Path('/proc')/str(srv['pid'])
    assert p.stat().st_uid==1517 and p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]==srv['start_ticks']
    argv=p.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    assert p.joinpath('exe').resolve()==Path(argv[0]).resolve()
    assert argv==json.loads((B/'serving-v1/registration.json').read_text())['argv']
    env0=dict(v.split('=',1) for v in p.joinpath('environ').read_bytes().decode().split('\0') if '=' in v)
    assert env0['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    assert urllib.request.urlopen('http://127.0.0.1:9591/health',timeout=10).status==200
    models=json.load(urllib.request.urlopen('http://127.0.0.1:9591/v1/models',timeout=10));assert models['data'][0]['root']==argv[4]
    save(J/'server-prelaunch.json',{'at_utc':now(),'server':srv,'argv':argv,'exe':str(p.joinpath('exe').resolve()),'cuda':env0['CUDA_VISIBLE_DEVICES'],'models':models})
    env=os.environ|{'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1','PYTHONPATH':':'.join([str(S/'src'),str(S),str(R/'.runtime/teacher-deps'),str(R/'experiments/2026-10-14_359_glm-causal-reasoning-sft1000/config/official-sdk')])}
    start=time.monotonic()
    with (J/'controller.log').open('x') as log:
        child=subprocess.Popen([str(R/'.venv-eval/bin/python'),'-B','-m','scripts.task_curation.run','--registration',str(J/'registration.json')],cwd=S,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        pid=child.pid;tick=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        save(J/'controller-started.json',{'at_utc':now(),'pid':pid,'pgid':os.getpgid(pid),'start_ticks':tick})
        def stop(signum,frame):
            raise InterruptedError('Human stop signal '+str(signum))
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        interrupted=None
        try:code=child.wait(timeout=43200)
        except subprocess.TimeoutExpired:
            proc=Path(f'/proc/{pid}');assert proc.stat().st_uid==1517 and proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]==tick
            os.killpg(pid,signal.SIGTERM);code=child.wait(timeout=60)
            save(J/'timeout.json',{'at_utc':now(),'seconds':43200})
        except InterruptedError as exc:
            interrupted=str(exc)
            proc=Path(f'/proc/{pid}');assert proc.stat().st_uid==1517 and proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]==tick
            os.killpg(pid,signal.SIGTERM);code=child.wait(timeout=60)
            save(J/'human-stop.json',{'at_utc':now(),'reason':interrupted})
    absent=True
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if int((p/'stat').read_text().rsplit(')',1)[1].split()[2])==pid:absent=False
        except (FileNotFoundError,ProcessLookupError):pass
    save(J/'controller-exit.json',{'at_utc':now(),'returncode':code,'seconds':time.monotonic()-start,'pid':pid,'owned_group_absent':absent})
    return code
if __name__=='__main__':
    try:code=main()
    except Exception as exc:
        save(J/'owner-failure.json',{'at_utc':now(),'type':type(exc).__name__,'error':str(exc)});raise
    save(J/'owner-completed.json',{'at_utc':now(),'controller_returncode':code})
