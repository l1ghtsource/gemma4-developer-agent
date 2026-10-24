import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from native6_policy_protocol_v1 import (
    BASE, JOB, ROOT, await_record, checked_identity, load, registration, save, sha, timestamp,
)


def main():
    argv = [str(ROOT / '.venv-eval/bin/python'), '-B', str(BASE / 'launch_native6_disciplined_policy_once_v1.py')]
    own = checked_identity(os.getpid(), argv)
    save(JOB / 'launcher-entered.json', {'at_utc': timestamp(), **own, 'waiting_for_dispatch_approval': True, 'experiment_run_sha256': sha(JOB / 'experiment-run.json')})
    approved = await_record(JOB / 'dispatch-approved.json')
    assert approved['launcher_identity'] == own and approved['experiment_run_sha256'] == sha(JOB / 'experiment-run.json')
    item = registration()
    serving = BASE / 'serving-tp4-v5'
    assert sha(serving / 'registration.json') == '7328d4e5679c1f8ac18bd340c12981841454e846eef511f548cd06948bdd5edd'
    assert sha(serving / 'started.json') == 'c13d25e2a1aec769c4727820ea7415380061d69132dfebf999f892b16ad3a8b9'
    original, start = load(serving / 'registration.json'), load(serving / 'started.json')
    assert start['pid'] == 487129 and str(start['start_ticks']) == '35727843'
    proc = Path('/proc') / str(start['pid'])
    assert proc.stat().st_uid == 1517
    assert proc.joinpath('stat').read_text().split(') ', 1)[1].split()[19] == start['start_ticks']
    server_argv = proc.joinpath('cmdline').read_bytes().decode().strip(chr(0)).split(chr(0))
    assert server_argv == start['argv'] == original['argv']
    assert proc.joinpath('exe').resolve() == Path(server_argv[0]).resolve()
    environment = dict(v.split('=', 1) for v in proc.joinpath('environ').read_bytes().decode().strip(chr(0)).split(chr(0)) if '=' in v)
    for key, expected in {'CUDA_VISIBLE_DEVICES': '4,5,6,7', 'VLLM_USE_BREAKABLE_CUDAGRAPH': '1', 'VLLM_USE_V2_MODEL_RUNNER': '1'}.items():
        assert environment[key] == expected
    for path, expected in original['source_pins'].items():
        assert sha(Path(path)) == expected
    model_root = ROOT / '.runtime/models/deepseek-v41-flash-314113f8'
    for name, expected in original['model_status'].items():
        path = model_root / name
        assert path.resolve() == Path(expected['target']) and path.stat().st_size == expected['bytes'] and path.stat().st_mtime_ns == expected['mtime_ns']
    metadata = 'import importlib.metadata,json,platform;print(json.dumps({"python":platform.python_version(),**{n:importlib.metadata.version(n) for n in ["vllm","transformers","torch"]}}))'
    runtime = json.loads(subprocess.check_output([server_argv[0], '-B', '-c', metadata], env=os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}, text=True, timeout=30))
    assert runtime == item['expected_serving_runtime_metadata'] and runtime['python'] == '3.12.11'
    with urllib.request.urlopen('http://127.0.0.1:9591/health', timeout=15) as response:
        assert response.status == 200
    with urllib.request.urlopen('http://127.0.0.1:9591/v1/models', timeout=15) as response:
        models = json.load(response)
    actual = [row for row in models['data'] if row['id'] == 'deepseek-v4.1-flash-local']
    assert len(actual) == 1 and actual[0]['root'] == str(model_root) and actual[0]['max_model_len'] == 131072
    save(JOB / 'actual-server-prelaunch.json', {'at_utc': timestamp(), 'passed': True, 'pid': start['pid'], 'start_ticks': start['start_ticks'], 'uid': 1517, 'argv': server_argv, 'actual_executable': str(proc.joinpath('exe').resolve()), 'runtime_metadata': runtime, 'actual_cuda_visible_devices': environment['CUDA_VISIBLE_DEVICES'], 'server_registration_sha256': sha(serving / 'registration.json'), 'model': actual[0]['id'], 'actual_model_root': actual[0]['root'], 'health_status': 200, 'model_stat_bindings_unchanged': True, 'upstream_weight_hashes_recomputed_now': False, 'new_model_calls': 0})
    env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONPATH': ':'.join([str(BASE / 'source-local-v7/src'), str(BASE / 'source-local-v7'), str(ROOT / '.runtime/teacher-deps'), str(ROOT / 'experiments/2026-10-14_359_glm-causal-reasoning-sft1000/config/official-sdk')])}
    child_argv = [str(ROOT / '.venv-eval/bin/python'), '-B', str(BASE / 'run_native6_disciplined_policy_v1.py')]
    before = time.monotonic()
    with (JOB / 'controller.log').open('xb') as log:
        child = subprocess.Popen(child_argv, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        entered = await_record(JOB / 'controller-entered.json')
        identity = checked_identity(child.pid, child_argv, entered['start_ticks'])
        assert identity == {k: entered[k] for k in identity}
        save(JOB / 'controller-started.json', {'at_utc': timestamp(), **identity, 'actual_full_argv_verified_before_calls': True})
        save(JOB / 'controller-approved.json', {'at_utc': timestamp(), 'controller_identity': identity, 'experiment_run_sha256': sha(JOB / 'experiment-run.json')})
        timed_out = False
        try:
            code = child.wait(timeout=item['outer_wall_seconds'])
        except subprocess.TimeoutExpired:
            timed_out = True
            checked_identity(child.pid, child_argv, identity['start_ticks'])
            os.killpg(child.pid, signal.SIGTERM)
            try:
                code = child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                checked_identity(child.pid, child_argv, identity['start_ticks'])
                os.killpg(child.pid, signal.SIGKILL)
                code = child.wait(timeout=20)
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        absent = True
    else:
        absent = False
    save(JOB / 'controller-exit.json', {'at_utc': timestamp(), 'returncode': code, 'timed_out': timed_out, 'owned_group_absent': absent, 'wall_s': time.monotonic()-before})
    assert absent
    host = load(Path(item['cohort']) / 'config.json')['docker_host']
    cli = ['docker', '--host', host]
    cleanups = []
    for arm, expected in item['arm_registration_hashes'].items():
        assert sha(JOB / arm / 'registration.json') == expected
        owner = expected[:16]
        found = subprocess.check_output(cli + ['ps', '-aq', '--filter', 'label=gemma4.teacher.owner=' + owner], text=True, timeout=30).split()
        for identifier in found:
            value = json.loads(subprocess.check_output(cli + ['inspect', identifier], text=True, timeout=30))[0]
            assert value['Config']['Labels']['gemma4.teacher.owner'] == owner
            subprocess.run(cli + ['rm', '-f', identifier], capture_output=True, check=True, timeout=30)
        remaining = subprocess.check_output(cli + ['ps', '-aq', '--filter', 'label=gemma4.teacher.owner=' + owner], text=True, timeout=30).split()
        cleanups.append({'arm': arm, 'owner': owner, 'emergency_removed': found, 'remaining': remaining})
    save(JOB / 'owned-cleanup.json', {'at_utc': timestamp(), 'arms': cleanups, 'remaining_empty': all(not row['remaining'] for row in cleanups)})
    assert code == 0 and not timed_out and all(not row['remaining'] for row in cleanups)


if __name__ == '__main__':
    main()
