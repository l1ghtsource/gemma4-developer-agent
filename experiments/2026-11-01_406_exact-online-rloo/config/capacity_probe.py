import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import torch

from gemma4_agent.training.rl_online import checkpoint_digest
from gemma4_agent.training.rl_trainer import train_exact_batch

ROOT = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
JOB = ROOT / '.runtime/diagnostics/andrey-rl/20261101-context32k-proof-v1'
FULL = ROOT / '.runtime/diagnostics/andrey-rl/20261101-exact-online-v1'
SMOKE = ROOT / '.runtime/diagnostics/andrey-rl/20261101-native-rl-smoke-v4'


def save(name, value):
    with (JOB / name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '7' and os.getuid() == 1517
    assert shutil.disk_usage(ROOT.parent).free > 41 * 2**30
    config = json.loads((FULL / 'runtime-job/config.json').read_text())
    config['optimizer_state'] = None
    policy = checkpoint_digest(Path(config['checkpoint']))
    assert policy == 'b19967088253536a4941b068ae9d5eeec02c9833c0735fa3aced17569e5103fb'
    origin = json.loads((SMOKE / 'batch-2.json').read_text())['rows']
    chosen = sorted(origin, key=lambda r: len(r['input_ids']), reverse=True)[:2]
    rows = []
    for i, source in enumerate(chosen):
        tail = source['input_ids'][source['response_positions'][0]:][:64]
        prefix = source['input_ids'][:source['response_positions'][0]]
        length = 32768 - len(tail)
        prompt = (prefix * (length // len(prefix) + 1))[:length]
        identity = f'synthetic-capacity-{i}'
        rows.append({'id': identity, 'task_id': 'synthetic-capacity', 'attempt_id': identity, 'policy_sha256': policy, 'input_ids': prompt + tail, 'labels': [-100] * length + tail, 'response_positions': list(range(length, 32768)), 'behavior_logprobs': [-100.0] * len(tail), 'temperature': .7, 'advantage': 1.0 if i == 0 else -1.0, 'finish_reason': 'synthetic_capacity_fixture', 'origin_response_id': source['id'], 'synthetic_layout_and_signal': True})
    batch = {'schema': 'exact_rl_batch_v1', 'policy_sha256': policy, 'group_size': 2, 'episode_count': 2, 'active_episode_count': 2, 'evaluated_attempts': [{'task_id': r['task_id'], 'attempt_id': r['attempt_id']} for r in rows], 'rows': rows, 'not_research_data': True, 'purpose': 'Maximum-context memory/numerical fixture only; synthetic prefixes/behavior weights/advantages are not actual rollout or native grades'}
    save('entered.json', {'at_utc': datetime.now(UTC).isoformat(), 'pid': os.getpid(), 'maximum_context': 32768, 'gpu': 7, 'model_api_calls': 0, 'native_task_calls': 0, 'synthetic_capacity_only': True, 'will_not_initialize_research': True, 'minimum_device_headroom_bytes': 4 * 2**30})
    save('fixture.json', batch)
    torch.cuda.reset_peak_memory_stats()
    train_exact_batch(config, batch, JOB / 'update')
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    total = torch.cuda.get_device_properties(0).total_memory
    assert total - peak >= 4 * 2**30, (total, peak)
    save('completed.json', {'at_utc': datetime.now(UTC).isoformat(), 'maximum_context': 32768, 'rows': 2, 'gpu': 7, 'peak_allocated_bytes': peak, 'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'device_total_bytes': total, 'headroom_bytes': total - peak, 'synthetic_capacity_only': True, 'model_api_calls': 0, 'native_task_calls': 0, 'quality_gain_claim': False, 'not_research_initialization': True})


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        save('failure.json', {'at_utc': datetime.now(UTC).isoformat(), 'error': f'{type(error).__name__}: {error}'})
        raise
