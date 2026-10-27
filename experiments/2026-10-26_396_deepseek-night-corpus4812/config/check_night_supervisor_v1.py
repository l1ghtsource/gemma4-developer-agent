import importlib.util
import json
import os
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

B = Path('/data/projects/ryzhichkin/gemma4-developer-agent/.runtime/diagnostics/task-curation/20261026/corpus-v1')
O = B / 'night-campaign-supervisor-proof-v1'
assert not O.exists()
O.mkdir()
(O / 'entered.json').write_text(json.dumps({'pid': os.getpid(), 'at_utc': datetime.now(UTC).isoformat()}))
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''

def deny(*args, **kwargs):
    raise RuntimeError('Network denied in synthetic supervisor proof')

socket.socket.connect = deny
spec = importlib.util.spec_from_file_location('night_owner', B / 'own_night_corpus4812_v1.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
try:
    root = O / 'exit-cases'
    root.mkdir()
    commands = [[sys.executable, '-B', '-c', f'import time,sys; time.sleep(.2); sys.exit({code})'] for code in [0, 7, 0]]
    result = m.supervise(root, commands, os.environ.copy(), O, 2, None)
    assert result['launched_shards'] == 3 and result['unstarted_shards'] == 0
    assert sorted(row['returncode'] for row in result['exits']) == [0, 0, 7]
    starts = [json.loads((root / f'{i:03d}/controller-started.json').read_text()) for i in range(3)]
    assert all(not Path('/proc', str(row['pid'])).exists() for row in starts)
    assert len({row['pid'] for row in starts}) == 3
    root2 = O / 'deadline-cases'
    root2.mkdir()
    command = [sys.executable, '-B', '-c', 'import time; time.sleep(60)']
    deadline = m.supervise(root2, [command, command], os.environ.copy(), O, 1, .5)
    assert deadline['wall_limit_reached'] and deadline['launched_shards'] == 1 and deadline['unstarted_shards'] == 1
    assert deadline['exits'][0]['stopped_by_campaign']
    assert not Path('/proc', str(deadline['exits'][0]['pid'])).exists()
    assert not (root2 / '001').exists()
    m.save(B / 'night-campaign-supervisor-proof-v1.json', {'at_utc': m.now(), 'passed': True, 'python': sys.version, 'helper_sha256': m.sha(Path(__file__)), 'owner_sha256': m.sha(B / 'own_night_corpus4812_v1.py'), 'normal_and_failed_exit_case': result, 'deadline_and_unstarted_case': deadline, 'no_retry': True, 'network_denied': True, 'cuda_empty': True, 'actual_model_calls': 0, 'task_execution': False})
    print('supervisor synthetic proof passed', flush=True)
except BaseException as exc:
    m.save(O / 'failure.json', {'type': type(exc).__name__, 'error': str(exc)})
    raise
