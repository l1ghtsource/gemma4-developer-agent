import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

BASE=Path('/data/projects/ryzhichkin/gemma4-developer-agent')
GATE=Path(__file__).parent


def tree_hash(root: Path) -> str:
    value=hashlib.sha256()
    for p in sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and not p.name.startswith('._')):
        value.update(str(p.relative_to(root)).encode()); value.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return value.hexdigest()


def main() -> None:
    lock=(GATE/'controller.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (GATE/'controller.json').exists(): raise ValueError('No duplicate gate')
    reg=json.loads((GATE/'registration.json').read_text()); source=Path(reg['source'])
    if tree_hash(source)!=reg['source_sha256']: raise ValueError('Gate source changed')
    for name,value in reg['scripts'].items():
        if hashlib.sha256((GATE/name).read_bytes()).hexdigest()!=value: raise ValueError('Gate scripts changed')
    if Path('/proc/1958805').exists(): raise ValueError('Previous controller must clean up first')
    server=json.loads((BASE/'.runtime/diagnostics/teacher-factory/20261012/compression-refinement/server/server.json').read_text())
    envbytes=Path(f"/proc/{server['pid']}/environ").read_bytes().split(b'\0')
    if b'CUDA_VISIBLE_DEVICES=4,5,6,7' not in envbytes: raise ValueError('Server GPU assignment changed')
    env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1','LITELLM_LOCAL_MODEL_COST_MAP':'True','PYTHONPATH':os.pathsep.join([str(BASE/'.runtime/teacher-deps'),str(BASE/'experiments/2026-10-12_356_evidence-review-compression100/config/official-sdk'),str(source/'src'),str(source)])}
    state={'pid':os.getpid(),'status':'running','diagnostic_only':True,'steps':{}}
    def save(): (GATE/'controller.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    commands=[('synthetic',[str(GATE/'run-authority-synthetic.py')]),('replay',['-m','scripts.trajectories.collect','run','--output',str(GATE/'replay'),'--ids-file',str(GATE/'ids.json')]),('audit',['-m','scripts.trajectories.collect','audit','--output',str(GATE/'replay')])]
    for name,args in commands:
        with (GATE/(name+'.log')).open('w') as log:
            result=subprocess.run([str(BASE/'.venv-eval/bin/python'),*args],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
        state['steps'][name]=result.returncode; save()
        if result.returncode: state['status']='failed'; save(); return
    state['status']='complete'; save()


if __name__=='__main__': main()
