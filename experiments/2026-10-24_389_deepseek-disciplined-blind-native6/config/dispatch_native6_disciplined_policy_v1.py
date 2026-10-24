import os
import subprocess
import time
from pathlib import Path

from native6_policy_protocol_v1 import (
    BASE, JOB, ROOT, await_record, checked_identity, registration, save, sha, timestamp,
)


def main():
    assert os.getuid() == 1517
    item = registration()
    assert sha(ROOT / '.runtime/diagnostics/teacher-factory/20261014/natural-restart/state.json') == '642e1393df07b3715f8413375d14de7ce3d9cc6a23a39aefedb3115bbe992524'
    for name in ['dispatch.json', 'dispatcher-entered.json', 'launcher-entered.json', 'controller-entered.json', 'dispatch-approved.json', 'controller-approved.json']:
        assert not (JOB / name).exists(), name
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            if process.stat().st_uid != 1517:
                continue
            args = process.joinpath('cmdline').read_bytes().decode().strip(chr(0)).split(chr(0))
            if len(args) > 2 and args[1] == '-B':
                assert not any('/.runtime/diagnostics/' in value for value in args), (process.name, args)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    save(JOB / 'dispatcher-entered.json', {'at_utc': timestamp(), 'pid': os.getpid(), 'start_ticks': Path('/proc/self/stat').read_text().split(') ', 1)[1].split()[19], 'helper_sha256': sha(BASE / 'dispatch_native6_disciplined_policy_v1.py'), 'no_retry': True})
    argv = [str(ROOT / '.venv-eval/bin/python'), '-B', str(BASE / 'launch_native6_disciplined_policy_once_v1.py')]
    before = time.monotonic()
    with (JOB / 'launcher.log').open('xb') as log:
        child = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=os.environ | {'PYTHONDONTWRITEBYTECODE': '1'})
    entered = await_record(JOB / 'launcher-entered.json')
    identity = checked_identity(child.pid, argv, entered['start_ticks'])
    assert identity == {k: entered[k] for k in identity}
    record = {'at_utc': timestamp(), 'launcher_identity': identity, 'dispatcher_pid': os.getpid(), 'experiment_run_sha256': sha(JOB / 'experiment-run.json'), 'actual_full_launcher_argv_verified_before_controller_or_model_calls': True, 'new_model_server_started': False}
    save(JOB / 'dispatch.json', record)
    save(JOB / 'dispatch-approved.json', record)
    print(record, flush=True)
    try:
        code = child.wait(timeout=item['dispatcher_wait_seconds'])
    except subprocess.TimeoutExpired:
        save(JOB / 'outer-wait-incomplete.json', {'at_utc': timestamp(), 'launcher_identity': identity, 'actual_exit_code': None, 'timed_out': True, 'never_restart': True})
        raise
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        absent = True
    else:
        absent = False
    save(JOB / 'outer-exit.json', {'at_utc': timestamp(), 'launcher_identity': identity, 'returncode': code, 'actual_subprocess_wait_result': True, 'owned_launcher_group_absent': absent, 'wall_s': time.monotonic()-before, 'dispatcher_pid': os.getpid()})
    assert code == 0 and absent


if __name__ == '__main__':
    main()
