import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

R = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
B = R / '.runtime/diagnostics/task-curation/20261026/corpus-v1'
S = B / 'source-v17'
J = B / 'simple-corpus4812-v1'


def now():
    return datetime.now(UTC).isoformat()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def identity(pid):
    path = Path('/proc') / str(pid)
    stat = path.joinpath('stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'pgid': int(stat[2]), 'start_ticks': stat[19], 'uid': path.stat().st_uid}


def stop(child, owned):
    if child.poll() is not None:
        return
    assert identity(child.pid) == owned and owned['pgid'] == child.pid
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        assert identity(child.pid) == owned
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=30)


def supervise(root, commands, env, cwd, parallel, seconds):
    active = {}
    exits = []
    next_index = 0
    start = time.monotonic()
    deadline = start + seconds if seconds is not None else None
    interrupted = False
    try:
        while next_index < len(commands) or active:
            if deadline is not None and time.monotonic() >= deadline:
                interrupted = True
                break
            while next_index < len(commands) and len(active) < parallel:
                index = next_index
                directory = root / f'{index:03d}'
                directory.mkdir(exist_ok=True)
                assert not (directory / 'controller-started.json').exists()
                log = (directory / 'controller.log').open('x')
                child = subprocess.Popen(commands[index], cwd=cwd, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                owned = identity(child.pid)
                active[index] = (child, owned, log, time.monotonic())
                save(directory / 'controller-started.json', {'at_utc': now(), **owned, 'argv': commands[index]})
                next_index += 1
            for index, (child, owned, log, entered) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                log.close()
                record = {'at_utc': now(), **owned, 'returncode': code, 'seconds': time.monotonic()-entered, 'stopped_by_campaign': False}
                save(root / f'{index:03d}' / 'controller-exit.json', record)
                exits.append({'shard': index, **record})
                del active[index]
            temp = root / 'campaign-progress.tmp'
            temp.write_text(json.dumps({'at_utc': now(), 'launched_shards': next_index, 'active_shards': list(active), 'closed_shards': len(exits), 'planned_shards': len(commands)}))
            temp.replace(root / 'campaign-progress.json')
            if active:
                time.sleep(5 if deadline is None else min(5, max(0, deadline-time.monotonic())))
    finally:
        for index, (child, owned, log, entered) in active.items():
            stop(child, owned)
            log.close()
            record = {'at_utc': now(), **owned, 'returncode': child.returncode, 'seconds': time.monotonic()-entered, 'stopped_by_campaign': True}
            save(root / f'{index:03d}' / 'controller-exit.json', record)
            exits.append({'shard': index, **record})
    return {'at_utc': now(), 'launched_shards': next_index, 'unstarted_shards': len(commands)-next_index, 'wall_limit_reached': interrupted, 'seconds': time.monotonic()-start, 'exits': exits}


def preflight(reg):
    assert reg['full_queue_authorized'] is True and reg['task_count'] == 4812
    assert all(sha(Path(p)) == h for p, h in reg['input_hashes'].items())
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = proc.joinpath('cmdline').read_bytes().split(b'\0')
            assert b'scripts.task_curation.run' not in argv, 'Another curation controller is active'
        except (FileNotFoundError, ProcessLookupError):
            pass
    srv = json.loads((B / 'serving-v1/spawned.json').read_text())
    proc = Path('/proc') / str(srv['pid'])
    actual = identity(srv['pid'])
    assert actual['uid'] == 1517 and actual['start_ticks'] == srv['start_ticks'] == '58674714'
    argv = proc.joinpath('cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    assert argv == json.loads((B / 'serving-v1/registration.json').read_text())['argv']
    assert proc.joinpath('exe').resolve() == Path('/home/a_akifev/.pyenv/versions/3.12.11/bin/python3.12')
    environment = dict(v.split('=', 1) for v in proc.joinpath('environ').read_bytes().decode().split('\0') if '=' in v)
    assert environment['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    assert urllib.request.urlopen('http://127.0.0.1:9591/health', timeout=10).status == 200
    models = json.load(urllib.request.urlopen('http://127.0.0.1:9591/v1/models', timeout=10))
    assert models['data'][0]['root'] == argv[4]
    save(J / 'server-prelaunch.json', {'at_utc': now(), **actual, 'argv': argv, 'exe': str(proc.joinpath('exe').resolve()), 'cuda': environment['CUDA_VISIBLE_DEVICES'], 'models': models})


def main():
    assert not (J / 'owner-entered.json').exists()
    reg = json.loads((J / 'registration.json').read_text())
    save(J / 'owner-entered.json', {'at_utc': now(), **identity(os.getpid()), 'registration_sha256': sha(J / 'registration.json')})
    preflight(reg)
    env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '1', 'PYTHONPATH': ':'.join([str(S / 'src'), str(S), str(R / '.runtime/teacher-deps'), str(R / 'experiments/2026-10-14_359_glm-causal-reasoning-sft1000/config/official-sdk')])}
    commands = [[str(R / '.venv-eval/bin/python'), '-B', '-m', 'scripts.task_curation.run', '--registration', p] for p in reg['shard_registrations']]
    result = supervise(J / 'shards', commands, env, S, 4, None)
    result['registration_sha256'] = sha(J / 'registration.json')
    result['scope'] = 'Candidate collection only; not semantic quality, execution or training qualification'
    save(J / 'owner-completed.json', result)


def interrupted(signum, frame):
    raise InterruptedError(f'Campaign received signal {signum}')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        main()
    except BaseException as exc:
        if J.exists() and not (J / 'owner-failure.json').exists():
            save(J / 'owner-failure.json', {'at_utc': now(), 'type': type(exc).__name__, 'error': str(exc)})
        raise
