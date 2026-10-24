import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
BASE = ROOT / '.runtime/diagnostics/teacher-migration/20261022/deepseek-native-v1'
DATA = ROOT / '.runtime/diagnostics/task-admission/20261023/deepseek-v1'
SOURCE = BASE / 'source-local-v7'
JOB = BASE / 'native6-disciplined-policy-comparison-v1'
ARMS = ['compact_control', 'disciplined']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    from gemma4_agent.trajectories.contracts import CollectionConfig
    from gemma4_agent.trajectories.natural import NaturalSettings, public_prefix
    from gemma4_agent.trajectories.pipeline import validate_inputs
    import gemma4_agent.trajectories.natural as source_module
    assert Path(source_module.__file__).resolve().is_relative_to(SOURCE)
    assert not JOB.exists()
    assert sha(BASE / 'source-local-v7-manifest.json') == '9d99da993c2427f9160ffbe0db7a411d0171e5ab1b07bfb015b4dbbd4e56d216'
    assert sha(BASE / 'public-tool-context-route-cpu-v2/completed.json') == '26a5aea75352cd0f4c18eac09ae749269c5e85ea4de61750e02bbbeae3462cbb'
    assert sha(BASE / 'public-tool-context-route-cpu-v2/saved-cost-audit-v1/result.json') == '88acc4cad2a8352ce02879295e10e54cf26bdcd33c53bb7d417bc50cf10bc801'
    cpu = json.loads((BASE / 'public-tool-context-route-cpu-v2/completed.json').read_bytes())
    assert cpu['passed'] and not cpu['changed_inputs'] and all(v['returncode'] == 0 and v['owned_group_absent'] for v in cpu['children'])
    assert sha(BASE / 'bounded_actor_policy_draft_v1.md') == '06cb87d7a3ca24ba99f835a6b8a541e3c0d138b940929d5b0266b2b66b4ee9d6'
    assert sha(BASE / 'disciplined_actor_policy_v1.md') == 'e47b12ac38ed00f5e6f7f9f7e494f122214fe9e5e63688eadb8fa652ef33b3fb'
    selection = json.loads((DATA / 'selected-native6-context-selection-v1.json').read_bytes())
    health = json.loads((DATA / 'selected-native6-health-v2/result.json').read_bytes())
    health_exit = json.loads((DATA / 'selected-native6-health-v2/exit.json').read_bytes())
    ids = selection['ids']
    assert len(ids) == len(set(ids)) == 6 and selection['manual_full_selected_context_inspection_completed']
    assert health['all_healthy'] and health['closed'] == 6 and [v['instance_id'] for v in health['outcomes']] == ids
    assert health_exit['returncode'] == 0 and health_exit['owned_group_absent'] and not health_exit['timed_out']
    assert not health_exit['remaining_owned_containers'] and not health_exit['emergency_removed'] and health_exit['pins_unchanged']
    cases = {row['task_id']: row for row in map(json.loads, (DATA / 'native-task-review48-v1/cases.jsonl').read_text().splitlines())}
    assets = json.loads((DATA / 'native-release-retained-v1/native48-asset-bindings.json').read_bytes())
    pins = {str(SOURCE / name): expected for name, expected in json.loads((BASE / 'source-local-v7-manifest.json').read_bytes()).items()}
    fixed = [BASE / name for name in [
        'source-local-v7-manifest.json', 'source-local-v7-engineering.json',
        'public-tool-context-engineering-v1.json', 'public-tool-context-route-cpu-v1/failure.json',
        'public-tool-context-route-cpu-v2/registration.json', 'public-tool-context-route-cpu-v2/completed.json',
        'public-tool-context-route-cpu-v2/official-result.json', 'public-tool-context-route-cpu-v2/serving-result.json',
        'public-tool-context-route-cpu-v2/saved-cost-audit-v1/result.json',
        'public-tool-context-route-cpu-v2/saved-cost-audit-v1/completed.json',
        'budgeted-blind-route-cpu-v1/completed.json', 'actor-controls-cpu-v1/completed.json',
        'serving-tp4-v5/registration.json', 'serving-tp4-v5/started.json',
        'deepseek-migration-state-v14.json', 'prepare_native6_disciplined_policy_v1.py', 'native6-disciplined-preparer-config-failure-v1.json', 'bounded_actor_policy_draft_v1.md', 'disciplined_actor_policy_v1.md',
        'native6_policy_protocol_v1.py', 'run_native6_disciplined_policy_v1.py',
        'launch_native6_disciplined_policy_once_v1.py', 'dispatch_native6_disciplined_policy_v1.py',
    ]]
    fixed += [Path(__file__), *[DATA / name for name in [
        'selected-native6-context-selection-v1.json', 'selected-native6-health-v2/registration.json',
        'selected-native6-health-v2/result.json', 'selected-native6-health-v2/exit.json',
        'native-release-retained-v1/native48-asset-bindings.json', 'native-task-review48-v1/cases.jsonl',
        'native-task-review48-v1/config.json',
    ]]]
    for path in fixed:
        pins[str(path)] = sha(path)
    for iid in ids:
        binding = assets[iid]
        pins[binding['snapshot']] = binding['snapshot_sha256']
        for name, expected in binding['evidence_hashes'].items():
            pins[str(Path(binding['evidence']) / name)] = expected
    assert all(sha(Path(path)) == expected for path, expected in pins.items())
    values = json.loads((DATA / 'native-task-review48-v1/config.json').read_bytes())
    values.update(version='teacher_factory_v7', mode='blind', rationale_mode='causal_reasoning', seed='deepseek-native6-disciplined-policy-v1', tasks=6, workers=1, teacher_attempts=2, teacher_seconds=1800, teacher_turns=60, teacher_tool_calls=60, teacher_command_seconds=60, teacher_compaction=False, teacher_student_budget_guidance=True, guarded_file_tools=True, guarded_source_edits=True, planner_output_tokens=32768, planner_reasoning_effort='low')
    config = CollectionConfig.model_validate(values)
    assert config.teacher_protocol == 'deepseek_vllm' and config.model == 'deepseek-v4.1-flash-local'
    assert config.teacher_context_tokens == 131072 and config.structured_output == 'json_schema'
    assert config.student.context_tokens == config.student.sequence_tokens == 32768
    assert config.student.generated_tokens == 8192 and config.student.tool_calls == config.student.turns == 60
    assert config.student.command_seconds == 60 and config.student.virtual_l4_seconds == 360
    settings = NaturalSettings(public_attempts=2, attempt_seconds=1800, response_tokens=4096, reasoning_effort='low', teaching_mode='unassisted', minimum_trajectory_reasoning_tokens=64, actor_temperature=1.0, actor_top_p=.95, completion_control='budgeted_blind_v1', public_review_context='actor_tools_v1')
    JOB.mkdir()
    cohort = JOB / 'cohort'
    save(cohort / 'config.json', config.model_dump())
    public = [{'instance_id': iid, 'repo': cases[iid]['repo'], 'base_commit': cases[iid]['base_commit'], 'problem_statement': cases[iid]['original_issue']} for iid in ids]
    assert all(set(row) == {'instance_id', 'repo', 'base_commit', 'problem_statement'} for row in public)
    with (cohort / 'tasks.jsonl').open('x') as stream:
        stream.write(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in public))
    evaluator = [{**row, 'patch': cases[row['instance_id']]['production_diff'], 'test_patch': cases[row['instance_id']]['withheld_test_diff']} for row in public]
    (cohort / 'evaluator').mkdir(mode=0o700)
    with (cohort / 'evaluator/tasks.jsonl').open('x') as stream:
        stream.write(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in evaluator))
    save(cohort / 'manifest.json', {'schema_version': 'blind_native6_cohort_v1', 'config_sha256': sha(cohort / 'config.json'), 'tasks_sha256': sha(cohort / 'tasks.jsonl'), 'evaluator_tasks_sha256': sha(cohort / 'evaluator/tasks.jsonl'), 'ids': ids, 'bindings': {iid: assets[iid] for iid in ids}, 'scope': 'Original selected training-development issues and retained exact assets; no old model traces/answers/critic labels as inputs. Original production/test patches private evaluator-only.'})
    validate_inputs(cohort)
    for name in ['config.json', 'tasks.jsonl', 'evaluator/tasks.jsonl', 'manifest.json']:
        pins[str(cohort / name)] = sha(cohort / name)
    policies_by_arm = {}
    for arm, policy_file in zip(ARMS, ['bounded_actor_policy_draft_v1.md', 'disciplined_actor_policy_v1.md'], strict=True):
        policies = JOB / 'policies' / arm
        shutil.copytree(SOURCE / 'src/gemma4_agent/trajectories/prompts', policies)
        (policies / 'natural_rollout.md').write_bytes((BASE / policy_file).read_bytes())
        for path in policies.rglob('*'):
            if path.is_file():
                pins[str(path)] = sha(path)
        policies_by_arm[arm] = str(policies)
        prefix = public_prefix(public[0], (policies / 'natural_rollout.md').read_text())
        assert len(prefix) == 2 and prefix[0]['content'] == (BASE / policy_file).read_text()
        assert prefix[1]['content'].endswith(public[0]['problem_statement'])
    left, right = [Path(policies_by_arm[a]) for a in ARMS]
    assert {p.name for p in left.iterdir()} == {p.name for p in right.iterdir()}
    assert [p.name for p in left.iterdir() if p.read_bytes() != (right / p.name).read_bytes()] == ['natural_rollout.md']
    settings_by_arm = {arm: settings.model_dump() for arm in ARMS}
    for arm in ARMS:
        save(JOB / arm / 'registration.json', {'scope': 'quarantined_budgeted_blind_teacher_pilot_v1', 'source_method': 'budgeted_blind_native_v1', 'source_completion_limit': 8192, 'training_export_authorized': False, 'no_later_promotion': True, 'source_hashes': pins, 'parent_manifest_sha256': sha(cohort / 'manifest.json'), 'native_preparation_profile': 'bounded_native_v2', 'native_extraction_profile': 'preserve_safe_original_symlinks_v1', 'workers': 1, 'ids': ids, 'generation_settings': settings.model_dump()})
    serving_python = json.loads((BASE / 'serving-tp4-v5/started.json').read_bytes())['argv'][0]
    script = 'import importlib.metadata,json,platform;print(json.dumps({"python":platform.python_version(),**{n:importlib.metadata.version(n) for n in ["vllm","transformers","torch"]}}))'
    runtime = json.loads(subprocess.check_output([serving_python, '-B', '-c', script], text=True, timeout=30))
    assert runtime['python'] == '3.12.11'
    save(JOB / 'registration.json', {'at_utc': datetime.now(UTC).isoformat(), 'cohort': str(cohort), 'policy_directories': policies_by_arm, 'ids': ids, 'arms': ARMS, 'generation_settings': settings_by_arm, 'expected_serving_runtime_metadata': runtime, 'native_preparation_profile': 'bounded_native_v2', 'native_extraction_profile': 'preserve_safe_original_symlinks_v1', 'global_task_workers': 2, 'source_attempts_max': 24, 'planned_outcomes': 12, 'source_requests_conservative_upper_bound': 1464, 'total_requests_conservative_upper_bound': 9000, 'request_bound_basis': 'At most24 source attempts times61requests=1464. First complete original-budget/double-native source fixed BEFORE quality. At most12 quality views times(61assistant scopes times7public+factual calls plus4full public calls)=5172. Total finite6636 below9000. No automatic HTTP/controller retry. Second fresh source attempt only after no complete budget/native source; no quality-based resampling.', 'controller_wall_seconds': 33000, 'outer_wall_seconds': 33300, 'dispatcher_wait_seconds': 33900, 'cleanup_allowance_seconds': 600, 'hypothesis': 'An ordered assertion/check/edit/documentation/test/submit policy reduces history guard refusals and repetitive speculation and increases useful complete blind teacher paths under unchanged per-source/student budgets.', 'single_change': 'Actor policy text only: compact_control versus disciplined. Both source7, budgeted_blind_v1, actor_tools_v1 public review context, LOW/T1/top_p0.95/4096, at most2 fresh attempts per task-arm, issue/base/tools/native preparation/critics/student limits. Policy components are bundled; no isolated component effect, paired RNG or equal consumed compute claim.', 'inherited_critic_structured_output': 'json_schema, exact original protocol retained; not a new grammar request mode. Source7 added public context data without changing output schemas.', 'prior_preparer_v1_assumed_json_object_and_failed_before_JOB_creation': True, 'common_protocol_changes_since388': 'Source7 actor-visible tool context in main PUBLIC critics and at most2 attempts in BOTH arms; compare only fresh prospective arms, no historical gain attribution. Factual/schema/critic policies remain unchanged.', 'selection_rule': 'First complete original-budget/double-native source before any quality. All source/views forever false/noSFT/no later promotion. No old traces/answers/judgments or reference/verifier feedback in actor inputs.', 'source_hashes': pins, 'arm_registration_hashes': {arm: sha(JOB / arm / 'registration.json') for arm in ARMS}, 'no_training_or_scale_authority': True})
    print(json.dumps({'job': str(JOB), 'registration_sha256': sha(JOB / 'registration.json'), 'cohort_manifest_sha256': sha(cohort / 'manifest.json'), 'pins': len(pins), 'source_python_imported_executed': True, 'actual_model_native_fixture_calls': 0, 'launch_requires_experiment_and_actual_server_checks': True}))


if __name__ == '__main__':
    main()
