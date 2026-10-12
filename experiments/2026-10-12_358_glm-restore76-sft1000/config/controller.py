import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

BASE = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
EXP = BASE / 'experiments/2026-10-12_358_glm-restore76-sft1000'
DIAG = BASE / '.runtime/diagnostics/teacher-factory/20261012/restore76/scale1000'
STATE = DIAG / 'state.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def verify(run):
    registration = json.loads((EXP / 'registrations/initial.json').read_text())
    assert sha(EXP / 'run.json') == registration['run_sha256'], 'Run registration changed'
    for name, expected in run['input_hashes'].items():
        assert sha(EXP / name) == expected, 'Frozen package changed: ' + name
    root = Path(run['cohort_root'])
    for name, expected in run['cohort_input_hashes'].items():
        assert sha(root / name) == expected, 'Frozen cohort changed: ' + name
    command = Path('/proc/650294/cmdline').read_bytes().replace(b'\0', b' ')
    environment = Path('/proc/650294/environ').read_bytes().split(b'\0')
    assert b'vllm serve' in command and b'--port 9590' in command
    assert b'glm-5-3-flash' in command and b'--max-model-len 131072' in command
    assert b'CUDA_VISIBLE_DEVICES=4,5,6,7' in environment
    assert json.loads((EXP / 'artifacts/restore76-gate.json').read_text())['passed']
    assert len(json.loads((EXP / 'splits/task_ids.json').read_text())) == 1000


def docker(host, *args):
    return subprocess.run(['docker', '--host', host, *args], capture_output=True, text=True, timeout=60)


def evict_completed_images(root, ids, done, removed):
    manifest = json.loads((root / 'manifest.json').read_text())
    host = json.loads((root / 'config.json').read_text())['docker_host']
    archives = {iid: json.loads((Path(b['evidence']) / 'image-archive.json').read_text()) for iid, b in manifest['bindings'].items()}
    pending_images = {archives[i]['image_id'] for i in ids if i not in done}
    for iid in done - removed:
        image = archives[iid]['image_id']
        if image in pending_images:
            continue
        # Only completed task images on the registered owned daemon. Never force
        # deletion, remove running containers or touch original archive bytes.
        tag = 'gemma4-teacher:' + image.split(':')[-1][:24]
        inspected = docker(host, 'image', 'inspect', tag)
        if inspected.returncode:
            removed.add(iid)
            continue
        record = json.loads(inspected.stdout)[0]
        owned = {tag, archives[iid].get('tag')}
        tags = record.get('RepoTags') or []
        if any(t not in owned for t in tags):
            continue
        result = docker(host, 'image', 'rm', *tags) if tags else docker(host, 'image', 'rm', record['Id'])
        with (DIAG / 'image-cache.jsonl').open('a') as stream:
            stream.write(json.dumps({'instance_id': iid, 'image_id': image, 'exit_code': result.returncode, 'stderr': result.stderr, 'at_utc': now()}) + '\n')
        if result.returncode == 0:
            removed.add(iid)


def main():
    run = json.loads((EXP / 'run.json').read_text())
    verify(run)
    if '--preflight' in os.sys.argv:
        print(json.dumps({'passed': True, 'planned': 1000, 'inference_started': False}))
        return
    DIAG.mkdir(parents=True, exist_ok=True)
    lock = (DIAG / 'controller.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not STATE.exists(), 'Never duplicate a registered collection controller'
    root = Path(run['cohort_root'])
    ids = json.loads((EXP / 'splits/task_ids.json').read_text())
    assert not list(root.glob('artifacts/*/result.json')), 'Fresh research outcomes required'
    source = EXP / 'config/source'
    python = str(BASE / '.venv-eval/bin/python')
    env = os.environ | {
        'PYTHONDONTWRITEBYTECODE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1', 'RAYON_NUM_THREADS': '8',
        'PYTHONPATH': ':'.join([str(BASE / '.runtime/teacher-deps'), str(EXP / 'config/official-sdk'), str(source / 'src'), str(source)]),
    }
    state = {'schema': 'restore76_scale1000_controller_v1', 'status': 'running', 'experiment': EXP.name,
        'pid': os.getpid(), 'server_pid': 650294, 'planned': 1000, 'completed': 0,
        'provisional_accepted': 0, 'workers': 8, 'gpus': [4, 5, 6, 7],
        'root': str(root), 'run_sha256': sha(EXP / 'run.json'), 'started_at_utc': now(),
        'manual_record_selection': False, 'fresh_all_stages': True}
    save(STATE, state)
    removed = set()
    try:
        with (DIAG / 'collection.log').open('w') as log:
            child = subprocess.Popen([python, '-m', 'scripts.trajectories.collect', 'run', '--output', str(root)], cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
            state['worker_pool_parent_pid'] = child.pid
            save(STATE, state)
            while child.poll() is None:
                done = {i for i in ids if (root / 'artifacts' / i / 'result.json').exists()}
                state.update(completed=len(done), provisional_accepted=sum(json.loads((root / 'artifacts' / i / 'result.json').read_text())['accepted'] for i in done), updated_at_utc=now())
                save(STATE, state)
                try:
                    evict_completed_images(root, ids, done, removed)
                except Exception as exc:
                    with (DIAG / 'image-cache.jsonl').open('a') as stream:
                        stream.write(json.dumps({'error': str(exc), 'at_utc': now()}) + '\n')
                time.sleep(30)
        assert child.returncode == 0, 'Collection failed; preserve every checkpoint and unknown cost'
        done = {i for i in ids if (root / 'artifacts' / i / 'result.json').exists()}
        assert len(done) == 1000, 'Incomplete denominator'
        verify(run)
        with (DIAG / 'final-audit.log').open('w') as log:
            subprocess.run([python, '-m', 'scripts.trajectories.collect', 'audit', '--output', str(root), '--require-complete'], cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (DIAG / 'final-report.log').open('w') as log:
            subprocess.run([python, '-m', 'scripts.trajectories.report', '--output', str(root), '--experiment', str(EXP), '--require-complete'], cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        approval = json.loads((root / 'automatic-approval.json').read_text())
        audit = json.loads((root / 'sft-audit.json').read_text())
        assert approval['complete'] and approval['dataset_sha256'] == sha(root / 'sft-approved.jsonl')
        state.update(status='complete', completed=1000, accepted=audit['accepted'], approved_dataset=str(root / 'sft-approved.jsonl'), approved_sha256=sha(root / 'sft-approved.jsonl'), finished_at_utc=now())
        save(EXP / 'artifacts/final-summary.json', state)
        evict_completed_images(root, ids, done, removed)
        # Collection-owned inference server only, after complete automatic export.
        assert os.getpgid(650294) == 650294
        os.killpg(650294, signal.SIGTERM)
        state['owned_server_stop_requested'] = True
    except Exception as exc:
        state.update(status='failed', error=type(exc).__name__ + ': ' + str(exc), failed_at_utc=now())
        raise
    finally:
        save(STATE, state)
        lock.close()


if __name__ == '__main__':
    main()
