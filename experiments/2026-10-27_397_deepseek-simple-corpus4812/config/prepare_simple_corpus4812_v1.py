import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

R = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
B = R / '.runtime/diagnostics/task-curation/20261026/corpus-v1'
S = B / 'source-v17'
J = B / 'simple-corpus4812-v1'
EXP = '2026-10-27_397_deepseek-simple-corpus4812'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


assert not J.exists()
corpus = B / 'corpus-v2/candidates.jsonl'
assert sha(corpus) == '47593554a9777422d9d6259ddc82ba2b8624d077ae8b4ca930eb2c552d880425'
assert sha(B / 'source-v17-manifest.json') == '0ea003a8a668e6418571ee8ef1e6f85dcec51b0d6085343b3cf1c7d344e43005'
with corpus.open() as stream:
    rows = [json.loads(line) for line in stream if line.strip()]
assert len(rows) == len({row['task_id'] for row in rows}) == 4812
assert all(not row.get('exclusion') for row in rows)
pins = {str(S / p): h for p, h in json.loads((B / 'source-v17-manifest.json').read_text()).items()}
for name in ['source-v17-manifest.json', 'config-evidence-thinking-v1.json', 'corpus-v2/candidates.jsonl', 'corpus-v2/input-manifest.json', 'corpus-v2/deduplication.json', 'simple-review-cpu-v2/completed.json', 'live-simple-review-controls-v1/selected-review-v1/report.json', 'prepare_simple_corpus4812_v1.py', 'own_simple_corpus4812_v1.py', 'night-campaign-supervisor-proof-v1.json', 'simple-campaign-human-authorization-v1.json']:
    pins[str(B / name)] = sha(B / name)
for row in rows:
    key = str(Path(row['snapshot']))
    assert key not in pins or pins[key] == row['snapshot_sha256']
    pins[key] = row['snapshot_sha256']
assert all(sha(Path(p)) == h for p, h in pins.items())
J.mkdir()
(J / 'shards').mkdir()
save(J / 'task-ids.json', [row['task_id'] for row in rows])
pins[str(J / 'task-ids.json')] = sha(J / 'task-ids.json')
config = json.loads((B / 'config-evidence-thinking-v1.json').read_text())
config.update(tasks=4812, workers=8)
save(J / 'config.json', config)
pins[str(J / 'config.json')] = sha(J / 'config.json')
names = {'test_review': 'simple_tests.md', 'reference_review': 'simple_reference.md', 'repair': 'simple_repair.md'}
shards = []
for number, offset in enumerate(range(0, len(rows), 50)):
    directory = J / 'shards' / f'{number:03d}'
    directory.mkdir()
    subset = rows[offset:offset+50]
    with (directory / 'candidates.jsonl').open('x') as stream:
        for row in subset:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    shard_pins = {p: h for p, h in pins.items() if p.startswith(str(S) + '/') or p in {str(J / 'config.json')}}
    for row in subset:
        shard_pins[row['snapshot']] = row['snapshot_sha256']
    shard_pins[str(directory / 'candidates.jsonl')] = sha(directory / 'candidates.jsonl')
    reg = {'scope': 'task_issue_test_curation_v1', 'experiment_id': EXP, 'campaign_shard': number, 'corpus_offset': offset, 'registered_at_utc': datetime.now(UTC).isoformat(), 'protocol': 'simple_review_v1', 'candidates': str(directory / 'candidates.jsonl'), 'output': str(directory / 'outputs'), 'config': str(J / 'config.json'), 'task_ids': [row['task_id'] for row in subset], 'workers': 2, 'repair_rounds': 2, 'max_model_requests': 8*len(subset), 'input_hashes': shard_pins, 'full_queue_authorized': True, 'is_pilot': False, 'native_execution': False, 'training': False}
    reg.update({kind + '_policy': str(S / 'src/gemma4_agent/task_curation' / name) for kind, name in names.items()})
    save(directory / 'registration.json', reg)
    shards.append(str(directory / 'registration.json'))
    pins[str(directory / 'registration.json')] = sha(directory / 'registration.json')
    pins[str(directory / 'candidates.jsonl')] = sha(directory / 'candidates.jsonl')
assert len(shards) == 97
reg = {'schema_version': 'night_corpus_campaign_v1', 'experiment_id': EXP, 'registered_at_utc': datetime.now(UTC).isoformat(), 'task_count': 4812, 'task_ids_sha256': sha(J / 'task-ids.json'), 'source': str(S), 'source_manifest_sha256': sha(B / 'source-v17-manifest.json'), 'protocol': 'simple_review_v1', 'full_queue_authorized': True, 'authority': 'Direct human request after simplified pipeline engineering to launch all eligible tasks and inspect the results.', 'status_at_registration': 'planned', 'shard_registrations': shards, 'shards': 97, 'shard_size_max': 50, 'parallel_shards': 4, 'workers_per_shard': 2, 'global_workers_max': 8, 'wall_seconds': None, 'max_model_requests': 4812*8, 'completion_tokens_per_call_requested': 65536, 'context_tokens': 131072, 'minimum_completion_headroom': 16384, 'reserve_tokens': 1024, 'temperature': 0.6, 'thinking': True, 'reasoning_effort': 'low', 'call_timeout_seconds': 3600, 'repair_rounds': 2, 'retries': 0, 'input_hashes': pins, 'risk_acceptance': 'Simple source17 live controls completed eight requests without technical failures. The one-repair acceptance expectation failed because fresh review rejected a weak repair. This full campaign is directly human-authorized; finite controls are not corpus reliability or semantic-quality proof. No model answer salvage or weakened checks.', 'selection': 'All4812 allowed deduplicated original rows in frozen corpus order; no old model answers, verdicts or derived candidates as inference inputs. Previously exposed originals are retained and flagged as development exposure, not heldout.', 'deadline_policy': 'No overall wall-clock limit: process the entire registered queue then exit. Per-call3600second timeout and finite per-task budgets remain. Retain failed and partial journals, never retry/restart. Server remains running.', 'outputs': 'Raw semantic candidates only. Each shard keeps outputs/progress/outcomes/export and original provider journals. Exact closed/partial source accounting and selected semantic review deferred until the human asks for results; no overall quality claim from completion.', 'native_execution': False, 'training': False, 'old390_resumed': False, 'purpose_of_shards': 'Immutable source17 CLI has a50-task invocation bound; these97 partitions jointly form ONE explicitly full-scale authorized campaign, not97 pilots or readiness evidence.'}
save(J / 'registration.json', reg)
print(json.dumps({'experiment_id': EXP, 'registration_sha256': sha(J / 'registration.json'), 'task_ids_sha256': sha(J / 'task-ids.json'), 'pins': len(pins), 'shards': len(shards), 'task_count': len(rows)}))
