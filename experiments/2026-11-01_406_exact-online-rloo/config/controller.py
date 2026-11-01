import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from gemma4_agent.training.rl_native import run_native_online
from gemma4_agent.training.rl_online import checkpoint_digest

ROOT = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
JOB = ROOT / '.runtime/diagnostics/andrey-rl/20261101-exact-online-v1'


def save(name, value):
    with (JOB / name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def interrupt(signum, frame):
    raise KeyboardInterrupt(f'Controlled signal {signum}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--registration-sha256', required=True)
    args = parser.parse_args()
    assert os.getuid() == 1517 and not (JOB / 'entered.json').exists()
    assert hashlib.sha256(args.registration.read_bytes()).hexdigest() == args.registration_sha256
    registration = json.loads(args.registration.read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == registration['controller_sha256']
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == '59ea5bc4c027114a8c9c6050e48311c6768434c8'
    assert hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT)).hexdigest() == 'f27978be6af057e065e208c7f22379c0c454259911538e68eb27b21588e04c05'
    config_path = JOB / 'runtime-job/config.json'
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == registration['config_sha256']
    config = json.loads(config_path.read_text())
    assert config['research_registered'] and config['gpus'] == [4,5,6,7]
    assert shutil.disk_usage(ROOT.parent).free >= 80 * 2**30
    capacity = json.loads((ROOT / '.runtime/diagnostics/andrey-rl/20261101-context32k-proof-v1/completed.json').read_text())
    assert capacity['maximum_context'] == 32768 and capacity['headroom_bytes'] >= 4 * 2**30
    cpu = json.loads((Path(config['project_root']).parent / 'cpu-exit.json').read_text())
    assert cpu['returncode'] == 0
    os.environ.update(json.loads(Path(config['environment']).read_text()))
    import tempfile
    tempfile.tempdir = None
    assert Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT.parent)
    source_manifest = Path(config['project_root']).parent / 'exact-rl-source-v10.json'
    assert hashlib.sha256(source_manifest.read_bytes()).hexdigest() == registration['source_manifest_sha256']
    for path, expected in json.loads(source_manifest.read_text())['files'].items():
        assert hashlib.sha256((Path(config['project_root']) / path).read_bytes()).hexdigest() == expected
    smoke_job = ROOT / '.runtime/diagnostics/andrey-rl/20261101-native-rl-smoke-v4'
    smoke = json.loads((smoke_job / 'completed.json').read_text())
    assert smoke['status'] == 'passed' and smoke['world_size'] == 4 and smoke['optimizer_steps'] == 1 and smoke['infrastructure'] == 0
    smoke_entered = json.loads((smoke_job / 'entered.json').read_text())
    proc = Path('/proc') / str(smoke_entered['pid'])
    if proc.exists():
        assert b'own_native_smoke_v4b.py' not in proc.joinpath('cmdline').read_bytes()
    assert checkpoint_digest(Path(config['checkpoint'])) == 'b19967088253536a4941b068ae9d5eeec02c9833c0735fa3aced17569e5103fb'
    save('entered.json', {'at_utc': datetime.now(UTC).isoformat(), 'pid': os.getpid(), 'pgid': os.getpgrp(), 'start_ticks': Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19], 'argv': sys.argv, 'registration_sha256': args.registration_sha256, 'source_manifest_sha256': registration['source_manifest_sha256'], 'initial_checkpoint_sha256': checkpoint_digest(Path(config['checkpoint'])), 'phase': 'baseline_then_fresh_online_rl', 'training_task_count': 1752, 'attempts_per_task': 4, 'maximum_update_opportunities': 110})
    cache = smoke_job / 'runtime-job/cache/vllm_cache_root'
    shutil.copytree(cache, Path(config['native_runtime']).parent / 'cache/vllm_cache_root', dirs_exist_ok=True)
    result = run_native_online(config)
    save('completed.json', {'at_utc': datetime.now(UTC).isoformat(), 'checkpoint': str(result), 'checkpoint_sha256': checkpoint_digest(result), 'scientific_cost_and_quality_audit_complete': False, 'automatic_kaggle_submission': False})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except BaseException as error:
        if not (JOB / 'failure.json').exists():
            save('failure.json', {'at_utc': datetime.now(UTC).isoformat(), 'error': f'{type(error).__name__}: {error}', 'automatic_retry': False})
        raise
