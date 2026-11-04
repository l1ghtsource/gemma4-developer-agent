import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from gemma4_agent.evaluation.repeated import summarize_repeated
from gemma4_agent.training.rl_native import NativeRL

ROOT = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
JOB = ROOT / '.runtime/diagnostics/repeated-validation/20261104-base-final5-v1'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def save(name, data):
    with (JOB / name).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description='Run the registered base/final TUNE159 five-repeat comparison once.')
    parser.add_argument('--registration-sha256', required=True)
    args = parser.parse_args()
    assert os.getuid() == 1517 and not (JOB/'entered.json').exists()
    assert sha(JOB/'registration.json') == args.registration_sha256
    reg = json.loads((JOB/'registration.json').read_text())
    assert sha(Path(__file__)) == reg['controller_sha256']
    save('owner-entered.json',{'at_utc':datetime.now(UTC).isoformat(),'pid':os.getpid(),'pgid':os.getpgrp(),'start_ticks':Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19], 'registration_sha256':args.registration_sha256,'phase':'preflight_before_model_or_task_calls'})
    assert sha(JOB/'runtime-job/config.json') == reg['config_sha256']
    assert sha(JOB/'source-manifest.json') == reg['source_manifest_sha256']
    assert sha(JOB/'prepared.json') == reg['prepared_sha256']
    for name in ['task-metadata.json','task-ids.txt','actor-pins.json']:
        assert sha(JOB/name) == reg['input_sha256'][name]
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() == '59ea5bc4c027114a8c9c6050e48311c6768434c8'
    assert hashlib.sha256(subprocess.check_output(['git','diff','--binary'],cwd=ROOT)).hexdigest() == 'f27978be6af057e065e208c7f22379c0c454259911538e68eb27b21588e04c05'
    cfg = json.loads((JOB/'runtime-job/config.json').read_text())
    assert sha(Path(cfg['checkpoint'])/'adapter_model.safetensors')==reg['candidate_sha256']
    assert sha(JOB/'base-source.json')==reg['base_source_manifest_sha256']
    base=json.loads((JOB/'base-source.json').read_text())
    assert Path(cfg['base']).resolve()==Path(base['resolved_root']).resolve()
    for name,info in base['files'].items():
        path=Path(cfg['base'])/name
        assert path.stat().st_size==info['bytes'] and sha(path)==info['sha256']
    save('base-preflight-completed.json',{'at_utc':datetime.now(UTC).isoformat(),'base_source_manifest_sha256':reg['base_source_manifest_sha256'],'files_checked':len(base['files']),'model_or_task_calls':0})
    for name, expected in json.loads((JOB/'source-manifest.json').read_text()).items():
        assert sha(Path(cfg['project_root'])/name) == expected
    for port in cfg['server_ports']:
        with socket.socket() as s: s.bind(('127.0.0.1',port))
    os.environ.update(json.loads(Path(cfg['environment']).read_text()))
    import tempfile
    tempfile.tempdir = None
    assert Path(tempfile.gettempdir()).resolve().is_relative_to(Path(cfg['workspace']))
    runner = NativeRL(cfg)
    data = json.loads((JOB/'task-metadata.json').read_text())
    ids = (JOB/'task-ids.txt').read_text().splitlines()
    assert len(ids)==159 and len(set(ids))==159 and set(ids)==set(data)
    save('entered.json',{'at_utc':datetime.now(UTC).isoformat(),'pid':os.getpid(),'pgid':os.getpgrp(),'start_ticks':Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19], 'registration_sha256':args.registration_sha256,'repeats':5,'arms':['base','rft_rl'],'planned_attempts':1590,'model_or_task_calls_before_entry':0})
    try:
        runner.reload(Path(cfg['checkpoint']))
        assert runner.actor is not None
        actors = {'base':Path(cfg['base_actor']), 'rft_rl':runner.actor}
        assert not (actors['base']/'adapters').exists()
        pins = json.loads(Path(cfg['actor_pins']).read_text())
        for key, expected in pins.items():
            arm,name=key.split('/',1)
            assert sha(actors[arm]/name)==expected
        native=runner.runtime;py=str(native/'.venv-v29/bin/python');group=runner.plan['validation'];tasks=native/group['tasks'];models=native/'agents/comparison-models'
        runner.command([py,'scripts/ext/make_models_yaml.py','--ports',' '.join(map(str,cfg['server_ports'])),'--adapter','policy','--glm-port','0','--out-dir',str(models)],JOB/'models.log')
        observations=[]
        common_manifest=None
        for replicate in range(5):
            order=['base','rft_rl'] if replicate%2==0 else ['rft_rl','base']
            names={arm:f'repeat407-{arm}-r{replicate}' for arm in order}
            specs=[f'{actors[arm]}={names[arm]}' for arm in order]
            env=runner.environment | {'SWE_EXT_LOCKS':group['locks'], 'SANDBOX_PYTHON':cfg['sandbox_pythons'][group['python']]}
            env.pop('SWE_SCM_SCOPED',None)
            runner.command([py,'scripts/ext/graph_stubs.py','--tasks',str(tasks),*specs],JOB/f'rep-{replicate}-stubs.log',env)
            runner.command([py,'scripts/ext/run_pool.py','--tasks',str(tasks),'--tag',f'repeat407-r{replicate}','--ports',' '.join(map(str,cfg['server_ports'])),'--workers','24','--max-total','96','--snapshots-dir',group['snapshots'],'--models-dir',str(models),'--retries','0',*specs],JOB/f'rep-{replicate}-pool.log',env,(0,3))
            summary={}
            for arm in order:
                result=native/'results'/names[arm]/'task_results.jsonl'
                manifest=json.loads((result.parent/'pool_manifest.json').read_text())
                comparable={k:manifest.get(k) for k in ['limits','snapshots_dir','SWE_EXT_LOCKS','stand_epoch','harness_versions','pace_factor']}
                if common_manifest is None:common_manifest=comparable
                assert comparable==common_manifest
                lora=manifest['lora']
                if arm=='base':
                    assert lora['role']=='none' and lora['adapters']==[]
                else:
                    assert lora['role']=='adapter' and len(lora['adapters'])==1
                    assert lora['adapters'][0]['sha256']==reg['candidate_sha256'][:16]
                rows=[json.loads(line) for line in result.read_text().splitlines()]
                assert len(rows)==159 and {r['instance_id'] for r in rows}==set(ids)
                for row in rows:
                    assert 'resolved' in row and (type(row['resolved']) is bool or row['resolved'] is None)
                    iid=row['instance_id']
                    observations.append({'arm':arm,'replicate':replicate,'instance_id':iid,**data[iid],'resolved':row['resolved'] is True,'native_resolved':row['resolved'],'native_result_path':str(result),'native_outcome':row.get('outcome'),'native_error':row.get('error')})
                summary[arm]={'solved':sum(row['resolved'] is True for row in rows),'total':159,'native_unresolved_or_infrastructure':sum(row['resolved'] is None for row in rows),'results_sha256':sha(result)}
            save(f'replicate-{replicate}-completed.json',{'at_utc':datetime.now(UTC).isoformat(),'replicate':replicate,'arms':summary,'model_rng_paired':False})
        with (JOB/'per-task.jsonl').open('x') as f:
            for row in observations:f.write(json.dumps(row)+'\n')
        result=summarize_repeated(observations,ids,repeats=5,bootstrap_seed=20261104,bootstrap_replicates=10000)
        save('comparison.json',result)
        save('completed.json',{'at_utc':datetime.now(UTC).isoformat(),'observations':len(observations),'comparison_sha256':sha(JOB/'comparison.json'),'cost_audit_complete':False,'automatic_kaggle_submission':False})
    finally:
        runner.close()


def stop(signum, frame):
    raise KeyboardInterrupt(f'Controlled signal{signum}')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    try:main()
    except BaseException as e:
        if not (JOB/'failure.json').exists():save('failure.json',{'at_utc':datetime.now(UTC).isoformat(),'error':f'{type(e).__name__}: {e}','automatic_retry':False})
        raise
