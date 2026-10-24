import hashlib
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
BASE = ROOT / '.runtime/diagnostics/teacher-migration/20261022/deepseek-native-v1'
JOB = BASE / 'native6-disciplined-policy-comparison-v1'
ARMS = ['compact_control', 'disciplined']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_name(path.name + '.writing-' + str(os.getpid()))
    with temp.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temp, path)
    temp.unlink()


def identity(pid):
    proc = Path('/proc') / str(pid)
    return {'pid': pid, 'pgid': os.getpgid(pid), 'uid': proc.stat().st_uid,
        'start_ticks': proc.joinpath('stat').read_text().split(') ', 1)[1].split()[19],
        'argv': proc.joinpath('cmdline').read_bytes().decode().strip(chr(0)).split(chr(0)),
        'executable': str(proc.joinpath('exe').resolve())}


def checked_identity(pid, argv, ticks=None):
    assert platform.python_version() == '3.12.15'
    actual = identity(pid)
    assert actual['uid'] == 1517 and actual['pgid'] == pid
    assert actual['argv'] == argv
    assert actual['executable'] == str(Path(argv[0]).resolve())
    if ticks is not None:
        assert actual['start_ticks'] == ticks
    return actual


def await_record(path, seconds=60):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Owned start gate did not appear: ' + str(path))
        time.sleep(.05)
    return load(path)


def registration():
    item = load(JOB / 'registration.json')
    experiment = load(JOB / 'experiment-run.json')
    assert experiment['exp_id'] == '2026-10-24_389_deepseek-disciplined-blind-native6'
    assert experiment['schema_version'] == 'experiment_v2' and experiment['run_type'] == 'trace_collection'
    assert experiment['technical_registration_sha256'] == sha(JOB / 'registration.json')
    assert experiment['no_sft_export'] and experiment['permanent_pilot_quarantine']
    assert item['arms'] == ARMS and item['planned_outcomes'] == 12
    assert item['source_attempts_max'] == 24 and item['global_task_workers'] == 2
    assert item['generation_settings'][ARMS[0]] == item['generation_settings'][ARMS[1]]
    assert item['generation_settings'][ARMS[0]]['public_review_context'] == 'actor_tools_v1'
    assert item['generation_settings'][ARMS[0]]['completion_control'] == 'budgeted_blind_v1'
    for name, expected in item['source_hashes'].items():
        assert sha(Path(name)) == expected, name
    return item


def timestamp():
    return datetime.now(UTC).isoformat()
