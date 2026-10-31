import hashlib
import json
import os
import signal
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

J=Path(__file__).resolve().parent
R=J/'runtime-v3'
A=Path('/data/projects/a_akifev/gemma4-agent')
OUR=Path('/data/projects/ryzhichkin/gemma4-developer-agent')
PY=R/'.venv-v29/bin/python'
PORTS=[9604,9605,9606,9607]
CHILDREN=[]
SERVERS=[]
WORKSPACE=Path('/data/projects/ryzhichkin')
NATIVE=WORKSPACE/'t405d'
IPC=WORKSPACE/'i405d'
sys.path.insert(0,str(J/'own-source'))
from storage import check_working_storage,check_ipc_path

def now():return datetime.now(UTC).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    with (J/name).open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
def identity(pid):
    p=Path('/proc')/str(pid)
    return {'pid':pid,'uid':p.stat().st_uid,'start_ticks':p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19],'pgid':os.getpgid(pid),'argv':p.joinpath('cmdline').read_bytes().split(b'\0')[:-1],'exe':str(p.joinpath('exe').resolve())}
def serial_id(pid):
    d=identity(pid);d['argv']=[x.decode() for x in d['argv']];return d

def spawn(name,argv,env):
    log=(J/(name+'.log')).open('xb')
    p=subprocess.Popen([str(x) for x in argv],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    log.close();CHILDREN.append(p)
    save(name+'-start.json',{'at_utc':now(),'pid':p.pid,'pgid':p.pid,'argv':[str(x) for x in argv]})
    return p

def wait(name,p,allowed=(0,)):
    while p.poll() is None:
        if shutil.disk_usage(NATIVE).free < 40 * 2**30:
            raise RuntimeError('Working volume below40GiB reserve; stop own work without retry')
        time.sleep(5)
    rc=p.returncode;save(name+'-exit.json',{'at_utc':now(),'returncode':rc})
    if rc not in allowed:raise RuntimeError(f'{name} exited {rc}; retained log, no automatic retry')

def command(name,argv,env):wait(name,spawn(name,argv,env))
def stop_children():
    for p in reversed(CHILDREN):
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    # Evaluators create their own sessions; identify only this exact runtime.
    detached=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            argv=proc.joinpath('cmdline').read_bytes().split(b'\0')
            if b'scripts/swegemma_eval.py' not in argv:continue
            if ('POOL_ROOT='+str(R)).encode() not in proc.joinpath('environ').read_bytes().split(b'\0'):continue
            pid=int(proc.name)
            if os.getpgid(pid)!=pid:continue
            os.killpg(pid,signal.SIGTERM);detached.append(pid)
        except (FileNotFoundError,ProcessLookupError):continue
    if detached and not (J/'stopped-detached-evaluators.json').exists():save('stopped-detached-evaluators.json',{'at_utc':now(),'pgids':detached})
    deadline=time.monotonic()+60
    while any(p.poll() is None for p in CHILDREN) and time.monotonic()<deadline:time.sleep(1)
    for p in CHILDREN:
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass

def interrupted(signum,frame):raise RuntimeError(f'Human stop signal {signum}')

def serving(name,adapter,env):
    assert not SERVERS
    for gpu,port in zip([4,5,6,7],PORTS,strict=True):
        with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0
        e=env|{'GPUS':str(gpu),'TP':'1','PORT':str(port),'MAX_SEQS':'32','MEM_UTIL':'0.88','LORA_MODULES':f'pi1={adapter}','VLLM_CACHE_ROOT':str(J/'vllm-cache'/str(port)),'VLLM_RPC_BASE_PATH':str(IPC/f'{name}-{port}')}
        check_ipc_path(Path(e['VLLM_RPC_BASE_PATH']))
        Path(e['VLLM_RPC_BASE_PATH']).mkdir(exist_ok=False)
        p=spawn(name+f'-gpu{gpu}', ['bash','serve/serve_gemma.sh'],e);SERVERS.append((name+f'-gpu{gpu}',p))
    deadline=time.monotonic()+1200
    ready={}
    while len(ready)<4:
        if time.monotonic()>deadline:raise RuntimeError('Gemma serving health timeout')
        for (_,p),port in zip(SERVERS,PORTS,strict=True):
            if p.poll() is not None:raise RuntimeError(f'Gemma server {port} exited {p.returncode}')
            if port in ready:continue
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:d=json.load(f)
                assert 'pi1' in {x['id'] for x in d['data']}
                entry=next(x for x in d['data'] if x['id']=='pi1')
                assert Path(entry['root']).resolve()==adapter.resolve(),entry
                ready[port]=d
            except Exception:continue
        if len(ready)<4:time.sleep(3)
    for (_,p),gpu in zip(SERVERS,[4,5,6,7],strict=True):
        ident=serial_id(p.pid);assert ident['uid']==1517
        assert f'CUDA_VISIBLE_DEVICES={gpu}'.encode() in Path(f'/proc/{p.pid}/environ').read_bytes().split(b'\0')
    save(name+'-ready.json',{'at_utc':now(),'models':ready,'processes':[serial_id(p.pid) for _,p in SERVERS]})

def stop_serving():
    for _,p in SERVERS:
        if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
    for name,p in SERVERS:
        try:rc=p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
        save(name+'-exit.json',{'at_utc':now(),'returncode':rc,'intentional_resource_release':True})
    SERVERS.clear()
    deadline=time.monotonic()+120
    while True:
        used=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
        if all(int(l.split(',')[1])<1000 for l in used.splitlines() if int(l.split(',')[0]) in [4,5,6,7]):break
        if time.monotonic()>deadline:raise RuntimeError('Owned GPUs not released; do not start trainer')
        time.sleep(2)

def group_env(g,env):
    e=env|{'SWE_EXT_LOCKS':g['locks'],'SANDBOX_PYTHON':f"/home/a_akifev/.pyenv/versions/{ {'3.10':'3.10.18','3.11':'3.11.13','3.12':'3.12.11','3.13':'3.13.7'}[g['python']] }/bin/python{g['python']}"}
    if g.get('scm'):e['SWE_SCM_SCOPED']='1'
    else:e.pop('SWE_SCM_SCOPED',None)
    return e

def pool(name,g,runs,agent,env):
    e=group_env(g,env)
    command(name+'-stubs',[PY,'scripts/ext/graph_stubs.py','--tasks',g['tasks'],*[f'agents/{agent}={run}' for run in runs]],e)
    argv=[PY,'scripts/ext/run_pool.py','--tasks',g['tasks'],'--tag',name,'--ports',' '.join(map(str,PORTS)),'--workers','24','--max-total','48','--snapshots-dir',g['snapshots'],'--models-dir','agents/models-405','--retries','0','--lpt','shared',*[f'agents/{agent}={run}' for run in runs]]
    wait(name,spawn(name,argv,e),allowed=(0,3))

def collect(stage,adapter,manifest,env):
    collection=J/(stage+'-collection.json')
    with collection.open('x') as f:json.dump({'at_utc':now(),'policy_sha256':digest(adapter/'adapter_model.safetensors'),'groups':manifest['stages'][stage],'replicates':4,'sampling_temperature':0.7,'reward':'native binary resolved; censor infrastructure'},f,indent=2)
    retained=json.loads((J/'retained-observations.json').read_text())
    for g in manifest['stages'][stage]:
        if stage=='pilot32' and g['name'] in retained['entered_groups']:
            save(stage+'-'+g['name']+'-retained.json',{'at_utc':now(),'source_job':retained['source_job'],'audit_sha256':retained['audit_sha256'],'new_requests':0,'interrupted_attempts_censored_not_retried':True})
            continue
        runs=[f"{stage}-{g['name']}-k{k}" for k in range(1,5)]
        pool(stage+'-'+g['name'],g,runs,'collect',env)
    return collection

def validate(name,manifest,env):
    g=manifest['validation'];pool(name,g,[name],'validate',env)

def train(stage,adapter,collection,env):
    data=J/(stage+'-export')
    command(stage+'-export',[R/'serve-gemma/.venv/bin/python',J/'export_round.py','--plan',J/'prepared-v3.json','--stage',stage,'--collection',collection,'--out',data],env|{'CUDA_VISIBLE_DEVICES':''})
    stop_serving()
    out=J/(stage+'-ppo')
    command(stage+'-train',[R/'train/.venv/bin/accelerate','launch','--num_processes','4','--main_process_port','29605','--mixed_precision','no','--dynamo_backend','no','sft/train_lora.py','--data',data/'train.jsonl.gz','--out-dir',out,'--epochs','1','--eff-batch','16','--lr','0.00005','--r','16','--alpha','32','--min-layer','28','--max-len','20480','--seed','20261031','--objective','ppo','--ppo-eps','0.2','--eps-high','0.28','--dual-clip','3','--logprob-temp','0.7','--anchor-lambda','0.2','--anchor-on','anchor','--ref-nll-max','5','--init-adapter',adapter,'--ref-adapter',adapter],env|{'CUDA_VISIBLE_DEVICES':'4,5,6,7','G4_MODEL_DIR':str(A/'models/gemma-4-31b-it-qat-w4a16-ct')})
    result=out/'adapter_e1'
    assert result.is_dir() and digest(result/'adapter_model.safetensors')!=digest(adapter/'adapter_model.safetensors')
    # Both actor directories use the newly trained weights; prompts and sampling stay fixed.
    for agent in ['collect','validate']:
        dest=R/'agents'/agent/'adapters/pi1'
        backup=J/f'{stage}-{agent}-previous-adapter'
        dest.rename(backup)
        import shutil
        shutil.copytree(result,dest)
    return result

def main():
    assert os.getuid()==1517
    assert not (J/'owner-started.json').exists()
    save('owner-started.json',{'at_utc':now(),'identity':serial_id(os.getpid()),'script_sha256':digest(Path(__file__))})
    manifest=json.loads((J/'prepared-v3.json').read_text())
    registration=json.loads((J/'registration.json').read_text())
    assert digest(J/'prepared-v3.json')==registration['prepared_sha256']
    for name,pin in registration['operational_pins'].items():assert digest(J/name)==pin,name
    for name,pin in manifest['source_code'].items():assert digest(R/name)==pin,name
    assert not Path('/proc/2323692').exists() and not Path('/proc/2324467').exists()
    storage=check_working_storage(WORKSPACE,{'native':NATIVE,'ipc':IPC,'outputs':J,'uv_cache':OUR/'.runtime/external-uv-cache-v0816','cache':J/'cache'},80*2**30)
    save('storage-prelaunch.json',{'at_utc':now(),'directories':storage,'minimum_free_gib':80,'runtime_reserve_gib':40})
    retained=json.loads((J/'retained-observations.json').read_text())
    for name,pin in retained['pins'].items():assert digest(R/name)==pin,name
    env=dict(os.environ,**json.loads((J/'working-environment.json').read_text()),POOL_ROOT=str(R),STAND_EPOCH='v29lora',SWE_L4_PACE='virtual',SWE_L4_PACE_FACTOR='1.0',SFT_LOG_REQUESTS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',LITELLM_LOCAL_MODEL_COST_MAP='True')
    for k in ['SWE_L4_TOKEN_FACTOR','SANDBOX_CPUS','UV_OFFLINE','STAND_MODEL']:env.pop(k,None)
    command('models-yaml',[PY,'scripts/ext/make_models_yaml.py','--ports',' '.join(map(str,PORTS)),'--adapter','pi1','--glm-port','0','--out-dir','agents/models-405'],env)
    assert not Path('/proc/2439233').exists(), 'Previous owner has not exited'
    assert not Path('/proc/3871974').exists(), 'Old DeepSeek unexpectedly active; refuse launch'
    deadline=time.monotonic()+120
    while True:
        used=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
        if all(int(l.split(',')[1])<1000 for l in used.splitlines() if int(l.split(',')[0]) in [4,5,6,7]):break
        if time.monotonic()>deadline:raise RuntimeError('DeepSeek workers did not release GPUs; refuse Gemma start')
        time.sleep(2)
    save('gpu-resource-release-complete.json',{'at_utc':now(),'memory':used})
    adapter=R/'agents/collect/adapters/pi1'
    serving('initial-pi1',adapter,env)
    collection=collect('pilot32',adapter,manifest,env)
    # Baseline and updated model use exactly the same Andrey TUNE file and evaluator.
    validate('tune159-rft-baseline',manifest,env)
    trained=train('pilot32',adapter,collection,env)
    serving('pilot32-rl',trained,env)
    validate('tune159-pilot32-rl',manifest,env)
    # Native round completion, finite updates and same-policy provenance precede expansion.
    collection=collect('andrey1752',trained,manifest,env)
    trained=train('andrey1752',trained,collection,env)
    serving('andrey1752-rl',trained,env)
    validate('tune159-andrey1752-rl',manifest,env)
    save('completed.json',{'at_utc':now(),'adapter':str(trained),'adapter_sha256':digest(trained/'adapter_model.safetensors'),'next':'Separate registered expansion to all permitted training tasks, same validation; no automatic split change'})
    stop_serving()

if __name__=='__main__':
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,interrupted)
    try:main()
    except BaseException as exc:
        if not (J/'failure.json').exists():save('failure.json',{'at_utc':now(),'type':type(exc).__name__,'error':str(exc)})
        stop_children()
        raise
