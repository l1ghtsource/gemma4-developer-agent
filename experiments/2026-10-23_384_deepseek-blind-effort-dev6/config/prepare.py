import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).parent
REPO = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
PARENT = REPO / 'data/trajectories/glm-w4-causal-reasoning-1000-v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    from gemma4_agent.trajectories.contracts import CollectionConfig
    from gemma4_agent.trajectories.natural import NaturalSettings
    from gemma4_agent.trajectories.pipeline import validate_inputs

    live = json.loads((ROOT / 'live-native-wire-v2/completed.json').read_text())
    health = json.loads((ROOT / 'native-dev6-preflight-v3/result.json').read_text())
    assert live['passed'] and live['unknown_requests'] == 0 and health['all_healthy']
    assert json.loads((ROOT/'official-worker-real-wire-count-v1.json').read_text())['passed']
    server=json.loads((ROOT/'serving-tp4-v2/dispatch.json').read_text())
    process=Path('/proc')/str(server['pid'])
    assert process.stat().st_uid==1517
    assert (process/'stat').read_text().split(') ',1)[1].split()[19]==server['start_ticks']
    assert (process/'cmdline').read_bytes().decode().strip('\0').split('\0')==server['argv']
    job = ROOT / 'blind-effort-quality6-v1'
    assert not job.exists()
    public = list(map(json.loads, (PARENT / 'tasks.jsonl').read_text().splitlines()))[:6]
    ids = [t['instance_id'] for t in public]
    assert set(ids) == {r['instance_id'] for r in health['outcomes']}
    assert all(r['health_passed'] and r['gold_repeats_passed'] for r in health['outcomes'])
    for task in public:
        assert not set(task) & {'patch', 'test_patch', 'gold_patch', 'reference_solution'}
    source = json.loads((ROOT / 'source-local-v2-manifest.json').read_text())
    pins = {str(ROOT / 'source-local-v2' / name): sha for name, sha in source.items()}
    for name in ['manifest.json', 'tasks.jsonl', 'evaluator/tasks.jsonl']:
        pins[str(PARENT / name)] = digest(PARENT / name)
    for name in ['source-local-v2-manifest.json', 'live-native-wire-v2/completed.json',
                 'local-encoding-cpu-v2/completed.json', 'official-worker-real-wire-count-v1.json', 'native-dev6-preflight-v3/registration.json',
                 'native-dev6-preflight-v3/result.json', 'serving-tp4-v2/registration.json',
                 'serving-tp4-v2/dispatch.json', 'prepare_blind_effort_quality6_v1.py',
                 'run_blind_effort_quality6_v1.py', 'launch_blind_effort_quality6_once_v1.py',
                 'blind-effort-dev6-plan-v1.json', 'andrey-pipeline-inspection-v1.json']:
        pins[str(ROOT / name)] = digest(ROOT / name)
    original = json.loads((PARENT / 'manifest.json').read_text())
    bindings = {iid: original['bindings'][iid] for iid in ids}
    for b in bindings.values():
        pins[b['snapshot']] = b['snapshot_sha256']
        for name in ['config.json', 'verification.json', 'candidate.json', 'image-archive.json']:
            path = Path(b['evidence']) / name
            pins[str(path)] = digest(path)
    for path, sha in pins.items():
        assert digest(Path(path)) == sha, path
    job.mkdir()
    cohort = job / 'cohort'
    cohort.mkdir()
    config = CollectionConfig(
        version='teacher_factory_v7', mode='blind', rationale_mode='causal_reasoning',
        seed='deepseek-blind-effort-dev6-v1', tasks=6, workers=1, teacher_attempts=1,
        teacher_seconds=1800, teacher_turns=60, teacher_tool_calls=60,
        teacher_command_seconds=60, teacher_compaction=False,
        teacher_student_budget_guidance=True, guarded_file_tools=True,
        guarded_source_edits=True, structured_output='json_schema',
        model='deepseek-v4.1-flash-local', teacher_protocol='deepseek_vllm',
        endpoint='http://127.0.0.1:9591/v1', teacher_api_key_env=None,
        teacher_tokenizer=str(REPO / '.runtime/models/deepseek-v41-flash-314113f8'),
        teacher_encoding_path='/data/projects/a_akifev/gemma4-agent/serve/.venv/lib/python3.12/site-packages/vllm/tokenizers/deepseek_v41_encoding.py',
        teacher_encoding_sha256='477f22ac250b43c12bd19bb3c93f934d6637b06410b8cb7ccba0862d1049dee8',
        teacher_context_tokens=131072, planner_output_tokens=32768,
        planner_reasoning_effort='low',
        docker_host='unix://' + str(REPO / '.runtime/docker-deepseek-v1/docker-v4.sock'),
        gemma_tokenizer=str(REPO / 'models/gemma-4-31b-it-qat-w4a16-ct'),
        student={'tool_calls': 60})
    save(cohort / 'config.json', config.model_dump())
    (cohort / 'tasks.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in public))
    evaluator = {t['instance_id']: t for t in map(json.loads, (PARENT / 'evaluator/tasks.jsonl').read_text().splitlines())}
    (cohort / 'evaluator').mkdir(mode=0o700)
    (cohort / 'evaluator/tasks.jsonl').write_text(''.join(json.dumps(evaluator[iid], ensure_ascii=False) + '\n' for iid in ids))
    manifest = {'schema_version': 'deepseek_blind_effort_cohort_v1',
        'parent_manifest_sha256': digest(PARENT / 'manifest.json'),
        'config_sha256': digest(cohort / 'config.json'), 'tasks_sha256': digest(cohort / 'tasks.jsonl'),
        'evaluator_tasks_sha256': digest(cohort / 'evaluator/tasks.jsonl'),
        'bindings': bindings, 'ids': ids, 'scope': 'Fixed first6 development-exposed tasks; private evaluator-only labels; no training qualification'}
    save(cohort / 'manifest.json', manifest)
    validate_inputs(cohort)
    for name in ['config.json', 'tasks.jsonl', 'evaluator/tasks.jsonl', 'manifest.json']:
        pins[str(cohort / name)] = digest(cohort / name)
    for effort in ['low', 'high']:
        settings = NaturalSettings(public_attempts=1, attempt_seconds=1800, response_tokens=4096,
            reasoning_effort=effort, teaching_mode='unassisted', minimum_trajectory_reasoning_tokens=64)
        save(job / effort / 'registration.json', {'scope': 'quarantined_blind_native_teacher_pilot_v1',
            'source_method': 'blind_native_v1', 'source_completion_limit': 8192,
            'training_export_authorized': False, 'no_later_promotion': True,
            'source_hashes': pins, 'parent_manifest_sha256': digest(cohort / 'manifest.json'),
            'workers': 1, 'ids': ids, 'generation_settings': settings.model_dump()})
    protocol = {'at_utc': datetime.now(UTC).isoformat(), 'python': platform.python_version(),
        'cohort': str(cohort), 'policies': str(ROOT / 'source-local-v2/src/gemma4_agent/trajectories/prompts'),
        'ids': ids, 'arms': ['low', 'high'], 'outcomes': 12, 'source_attempts_max': 12,
        'source_requests_max': 720, 'global_task_workers': 2,
        'controller_wall_seconds': 21900, 'outer_wall_seconds': 22200,
        'hypothesis': 'Low/high native thinking effort under identical Gemma limits changes the useful verified blind-trajectory yield and cost.',
        'single_change': 'Actor reasoning_effort low versus high; common T0.2,4096 response cap,8192 cumulative source cap. Critics remain common LOW/T0.1/32768.',
        'selection_rule': 'First complete original budget/native path before quality; one source attempt per task-arm. All raw records permanently quarantined.',
        'interpretation': 'Development method comparison, not truth accuracy, qualified collection, student benefit or1000 yield forecast; no paired RNG or equal-compute claim.',
        'input_hashes': pins,
        'arm_registration_hashes': {effort: digest(job / effort / 'registration.json') for effort in ['low', 'high']}}
    save(job / 'registration.json', protocol)
    print(json.dumps({'job': str(job), 'registration_sha256': digest(job / 'registration.json'),
        'dataset_sha256': digest(cohort / 'tasks.jsonl'), 'manifest_sha256': digest(cohort / 'manifest.json'),
        'ids': ids, 'arms': protocol['arm_registration_hashes']}))


if __name__ == '__main__':
    main()
