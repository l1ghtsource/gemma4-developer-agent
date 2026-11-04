import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from gemma4_agent.training.rl_prepare import prepare_native_runtime

ROOT = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
JOB = ROOT / '.runtime/diagnostics/repeated-validation/20261104-base-final5-v1'
PREVIOUS = ROOT / '.runtime/diagnostics/andrey-rl/20261101-exact-online-v1'
FINAL = '07f2d0cbfc0606ecf7d251c07967d59fb59c66e1a56cbbaabf994d4e3f2a243a'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert os.getuid() == 1517
    assert not (JOB / 'prepared.json').exists()
    old = json.loads((PREVIOUS / 'runtime-job/config.json').read_text())
    final = json.loads((PREVIOUS / 'completed.json').read_text())
    assert final['checkpoint_sha256'] == FINAL
    checkpoint = Path(final['checkpoint'])
    assert sha(checkpoint / 'adapter_model.safetensors') == FINAL
    source = JOB / 'source'
    shutil.copytree(Path(old['project_root']), source)
    target = source / 'src/gemma4_agent/evaluation'
    target.mkdir(parents=True, exist_ok=True)
    for name in ['repeated.py', '__init__.py']:
        shutil.copyfile(JOB / name, target / name)
    pins = {str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()}
    (JOB / 'source-manifest.json').write_text(json.dumps(pins, indent=2) + '\n')
    cfg = prepare_native_runtime(Path(old['actor_template']).parents[1], Path(old['native_plan']),
        checkpoint, Path(old['base']), JOB / 'runtime-job', source,
        Path('/data/projects/ryzhichkin'), iterations=1, tasks_per_update=16)
    cfg.update(server_ports=[9760,9761,9762,9763], proxy_ports=[9770,9771,9772,9773],
        max_total_node_evals=96, research_registered=True)
    native = Path(cfg['native_runtime'])
    template = native / 'agents/final-template'
    template.mkdir()
    original = PREVIOUS / 'runtime-job/native/agents/exact-rl-0104'
    files = ['agent.yaml','eval_config.yaml','configs/sampling.yaml','prompts/system.md']
    base = native / 'agents/base'
    base.mkdir()
    actor_pins = {}
    for name in files:
        for destination in [template / name, base / name]:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / name, destination)
        actor_pins['rft_rl/' + name] = sha(template / name)
    text = (base / 'agent.yaml').read_text()
    assert text.count('adapter: policy\n') == 1
    (base / 'agent.yaml').write_text(text.replace('adapter: policy\n',''))
    assert not (base / 'adapters').exists()
    for name in files: actor_pins['base/' + name] = sha(base / name)
    cfg['actor_template'] = str(template)
    (JOB / 'actor-pins.json').write_text(json.dumps(actor_pins,indent=2)+'\n')
    cfg['actor_pins'] = str(JOB / 'actor-pins.json')
    cfg['base_actor'] = str(base)
    (JOB / 'runtime-job/config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    cache = Path(old['native_runtime']).parent / 'cache/vllm_cache_root'
    shutil.copytree(cache, JOB / 'runtime-job/cache/vllm_cache_root', dirs_exist_ok=True)
    plan = json.loads(Path(cfg['native_plan']).read_text())
    taskfile = native / plan['validation']['tasks']
    tasks = [json.loads(line) for line in taskfile.read_text().splitlines()]
    assert len(tasks) == 159 and len({t['instance_id'] for t in tasks}) == 159
    (JOB / 'task-ids.txt').write_text('\n'.join(t['instance_id'] for t in tasks)+'\n')
    (JOB / 'task-metadata.json').write_text(json.dumps({t['instance_id']: {'repo':t['repo'],'base_commit':t['base_commit']} for t in tasks},indent=2)+'\n')
    env = os.environ | json.loads(Path(cfg['environment']).read_text()) | {'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
    raw = subprocess.check_output([str(native / '.venv-v29/bin/python'), str(native / 'serve/lora_flags.py'), 'agent', str(base)],env=env,text=True)
    role = json.loads(raw)
    assert role['adapters'] == []
    proof = {'at_utc':datetime.now(UTC).isoformat(),'base_manifest':role,'base_has_no_adapter_declaration':True,'actor_files_equal_except_adapter':True,'model_or_task_calls':0,'config_sha256':sha(JOB/'runtime-job/config.json'),'source_manifest_sha256':sha(JOB/'source-manifest.json'),'task_file_sha256':sha(taskfile),'final_checkpoint_sha256':FINAL}
    (JOB/'prepared.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__ == '__main__':
    main()
