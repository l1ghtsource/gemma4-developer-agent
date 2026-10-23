import hashlib
import json
import os
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).parent
REPO = Path('/data/projects/ryzhichkin/gemma4-developer-agent')


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def main():
    job = ROOT / 'blind-effort-quality6-v1'
    assert not (job / 'launcher-entered.json').exists()
    registration = json.loads((job / 'registration.json').read_text())
    experiment = json.loads((job / 'experiment-run.json').read_text())
    assert experiment['technical_registration_sha256'] == hashlib.sha256((job / 'registration.json').read_bytes()).hexdigest()
    assert json.loads((ROOT / 'live-native-wire-v2/completed.json').read_text())['passed']
    for path, sha in registration['input_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    save(job / 'launcher-entered.json', {'at_utc': datetime.now(UTC).isoformat(), 'pid': os.getpid(), 'experiment_run_sha256': hashlib.sha256((job / 'experiment-run.json').read_bytes()).hexdigest()})
    env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        'PYTHONPATH': ':'.join([str(ROOT / 'source-local-v2/src'), str(ROOT / 'source-local-v2'),
            str(REPO / '.runtime/teacher-deps'), str(REPO / 'experiments/2026-10-14_359_glm-causal-reasoning-sft1000/config/official-sdk')])}
    argv = [str(REPO / '.venv-eval/bin/python'), '-B', str(ROOT / 'run_blind_effort_quality6_v1.py')]
    started = time.monotonic()
    with (job / 'controller.log').open('xb') as log:
        child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ticks = (Path('/proc') / str(child.pid) / 'stat').read_text().split(') ', 1)[1].split()[19]
    save(job / 'controller-started.json', {'at_utc': datetime.now(UTC).isoformat(), 'pid': child.pid, 'pgid': child.pid, 'start_ticks': ticks, 'argv': argv, 'uid': os.getuid()})
    killed = False
    try:
        code = child.wait(timeout=registration['outer_wall_seconds'])
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        killed = True
        try:
            code = child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait()
    save(job / 'controller-exit.json', {'at_utc': datetime.now(UTC).isoformat(), 'returncode': code, 'outer_wall_s': time.monotonic() - started, 'outer_timeout_termination': killed})
    host = json.loads((Path(registration['cohort']) / 'config.json').read_text())['docker_host']
    cleaned = []
    for effort, sha in registration['arm_registration_hashes'].items():
        owner = sha[:16]
        cli = ['docker', '--host', host]
        found = subprocess.run(cli + ['ps', '-aq', '--filter', 'label=gemma4.teacher.owner=' + owner],capture_output=True,text=True,check=True).stdout.split()
        for container in found:
            inspected = json.loads(subprocess.run(cli + ['inspect', container],capture_output=True,text=True,check=True).stdout)[0]
            assert inspected['Config']['Labels']['gemma4.teacher.owner'] == owner
            subprocess.run(cli + ['rm', '-f', container],check=True,capture_output=True)
        remaining = subprocess.run(cli + ['ps', '-aq', '--filter', 'label=gemma4.teacher.owner=' + owner],capture_output=True,text=True,check=True).stdout.split()
        cleaned.append({'arm': effort, 'owner': owner, 'emergency_removed': found, 'remaining': remaining})
    save(job / 'owned-cleanup.json', {'arms': cleaned, 'remaining_empty': all(not row['remaining'] for row in cleaned)})
    raise SystemExit(code)


if __name__ == '__main__':
    main()
