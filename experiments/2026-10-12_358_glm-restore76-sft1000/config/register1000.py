import importlib.metadata
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from prepare1000 import BASE, DIAG, EXP, PARENT, ROOT, save, sha


def main():
    assert not (EXP / 'run.json').exists()
    assert not list(ROOT.glob('artifacts/*/result.json'))
    ready = json.loads((DIAG / 'cohort-ready.json').read_text())
    assert ready['planned'] == 1000
    cfg = EXP / 'config'
    shutil.copy2(DIAG / 'controller1000.py', cfg / 'controller.py')
    for name in ['prepare1000.py', 'finalize1000.py', 'register1000.py']:
        shutil.copy2(DIAG / name, cfg / name)
    shutil.copy2(DIAG / 'verify_restore76.py', EXP / 'artifacts/restore76-audit.py')
    shutil.copy2(DIAG / 'registration.json', EXP / 'artifacts/restore76-audit-registration.json')
    runtime = cfg / 'runtime'
    runtime.mkdir()
    shutil.copy2(BASE / '.runtime/docker-v7/registration.json', runtime / 'native-docker.json')
    command = Path('/proc/650294/cmdline').read_bytes().decode().split(chr(0))
    environment = dict(v.split('=', 1) for v in Path('/proc/650294/environ').read_bytes().decode().split(chr(0)) if '=' in v)
    assert environment['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    save(runtime / 'server.json', {'pid': 650294, 'argv': command, 'model': 'glm-5-3-flash', 'max_model_len': 131072, 'tensor_parallel_size': 4, 'max_num_seqs': 16, 'port': 9590, 'gpus': [4, 5, 6, 7], 'selected_environment': {k: environment[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'] if k in environment}, 'model_revision': 'eb9eb208eb0d988989d07a6a12d0fdeb5f52574a'})
    env = dict(__import__('os').environ) | {'PYTHONDONTWRITEBYTECODE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'PYTHONPATH': ':'.join([str(BASE / '.runtime/teacher-deps'), str(cfg / 'official-sdk'), str(cfg / 'source/src'), str(cfg / 'source')])}
    probe = subprocess.check_output([str(BASE / '.venv-eval/bin/python'), '-c', 'import json,sys,importlib.metadata as m; import gemma4_agent.trajectories.audit as a; import google.adk,litellm; print(json.dumps({"python":sys.version,"audit_module":a.__file__,"google_adk_module":google.adk.__file__,"litellm_module":litellm.__file__,"versions":{n:m.version(n) for n in ["google-adk","litellm","transformers","httpx","pydantic","unidiff"]}}))'], cwd=cfg / 'source', env=env, text=True)
    versions = json.loads(probe)
    assert versions['audit_module'] == str(cfg / 'source/src/gemma4_agent/trajectories/audit.py')
    assert versions['python'].startswith('3.12')
    save(runtime / 'execution-versions.json', versions)
    parent = json.loads((PARENT / 'run.json').read_text())
    collection = json.loads((ROOT / 'config.json').read_text())
    previous = json.loads((PARENT / 'config/collection.json').read_text())
    assert {k:v for k,v in collection.items() if k != 'tasks'} == {k:v for k,v in previous.items() if k != 'tasks'}
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    old_ids = {json.loads(line)['instance_id'] for line in (BASE / 'data/trajectories/glm-w4-automatic-guarded-action-100-v3/tasks.jsonl').read_text().splitlines()}
    ids = json.loads((EXP / 'splits/task_ids.json').read_text())
    save(EXP / 'artifacts/cohort-summary.json', ready | {'overlap_with_prior100': len(old_ids & set(ids)), 'prior_outcomes_reused': False})
    hashes = {str(p.relative_to(EXP)): sha(p) for folder in [cfg, EXP / 'splits', EXP / 'artifacts'] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc' and not p.name.startswith('._')}
    run = {
        'schema_version': 'experiment_v2', 'exp_id': EXP.name, 'parent_exp': PARENT.name,
        'phase': 'C', 'run_type': 'trace_collection', 'split_id': 'training1000_v1', 'eval_protocol': 'external_dev',
        'hypothesis': 'Measure fresh verified action-SFT yield and cost of the user-selected76/100 automatic factory on a larger native-verified development cohort.',
        'single_change': 'Scale100 to1000. Exact353 audit-v4 Python,353 policies, serving, worker count and budgets are preserved. Source release expands; records without available pinned image archives are excluded mechanically before inference, then unchanged seeded family-round-robin selects1000. No teacher result selection.',
        'model': parent['model'], 'model_revision': parent['model_revision'], 'harness': parent['harness'],
        'hardware': parent['hardware'], 'effective_config': collection,
        'cohort_root': str(ROOT), 'dataset_sha256': sha(ROOT / 'tasks.jsonl'),
        'split_manifest_sha256': sha(EXP / 'splits/cohort-manifest.json'),
        'task_ids_sha256': sha(EXP / 'splits/task_ids.json'), 'health_manifest_sha256': sha(ROOT / 'manifest.json'),
        'candidate_sha256': __import__('hashlib').sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        'input_hashes': hashes, 'cohort_input_hashes': {n: sha(ROOT / n) for n in ['manifest.json', 'config.json', 'tasks.jsonl', 'evaluator/tasks.jsonl', 'archive-materialization.json']},
        'seeds': [], 'replicates': [0], 'observation_key': 'task_id_and_teacher_compression_attempt', 'effective_http_seed': None,
        'cohort_selection_seed': collection['seed'], 'git_commit': '71a6cb755a4170ba699cb73280dec4417aeb182e',
        'git_commit_scope': 'Pushed Mac restoration commit; worker uses the exact hashed historical audit-v4 source and official SDK, never the live checkout.',
        'dirty_diff_sha256': None, 'server_pid': 650294,
        'teacher_information_contract': parent['teacher_information_contract'],
        'student_runtime_reserve': parent['student_runtime_reserve'],
        'search_budget': {'planned_tasks': 1000, 'teacher_attempts': 3, 'compression_attempts': 4, 'workers': 8, 'fresh_judging_teacher_compression_for_every_id': True, 'diagnostic_or_parent_outcomes_reused': False},
        'selection_rule': 'Report all1000 terminal outcomes, first/any-attempt yields and complete provider usage with unknown requests retained. Export only real fresh replay passing unchanged automatic semantic reviews, double native verification, audit-v4 lineage/observations/masks and Gemma budgets. No manual record selection, oracle union or blind/Gemma solve-quality claim.',
        'compatibility_gate': {'path': 'artifacts/restore76-gate.json', 'accepted': 76, 'planned': 100, 'export_sha256': 'cb9dd53257081c230a05e73513d56430aa0d69a835060e97eb9118f935d541ef', 'model_calls_added': 0, 'purpose': 'Reproduced exact historical real native/action/provider audit and export with restored implementation before scale collection; no diagnostic outcome reuse'},
        'source_availability': {'raw': ready['raw_source_rows'], 'available': ready['available_source_rows'], 'unavailable': ready['unavailable_environments'], 'family_excluded': ready['family_excluded'], 'selected': 1000, 'families': ready['families'], 'record': 'config/environment-availability.json', 'prior100_overlap': len(old_ids & set(ids)), 'old_labels_used_for_selection': False},
        'runtime_operations': {'owned_docker_host': collection['docker_host'], 'archive_materialization': 'Hard-link exact pre-existing native image bytes into cohort ownership; path-only evidence rewrite before registration, preserving image IDs/SHA256/size', 'completed_image_eviction': 'Controller may unforce-remove only completed cohort task image tags on the owned daemon, never images shared with any pending task or running container; archives remain pinned for identical reloads', 'cpu_thread_limits': {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'RAYON_NUM_THREADS': '8'}, 'execution_python': str(BASE / '.venv-eval/bin/python'), 'teacher_dependencies': str(BASE / '.runtime/teacher-deps')},
        'research_context': [{'path': n, 'sha256': sha(BASE / n), 'purpose': 'Research workflow, isolation and registered execution contract; not student context'} for n in ['skills/gemma4-developer-agent/SKILL.md', 'skills/gemma4-developer-agent/mining.md', 'skills/gemma4-developer-agent/validation.md', 'skills/gemma4-developer-agent/experiments.md', 'about_task/gpt_research/deep-research-report.md', 'src/gemma4_agent/trajectories/README.md']],
        'solver_artifacts': [], 'solver_artifacts_reason': 'Offline teacher action-SFT generation; no Gemma evaluation, training, publishing or submission.',
        'registered_at_utc': datetime.now(UTC).isoformat(),
    }
    save(EXP / 'run.json', run)
    save(EXP / 'registrations/initial.json', {'schema': 'immutable_scale1000_registration_v1', 'run_sha256': sha(EXP / 'run.json'), 'registered_at_utc': run['registered_at_utc'], 'inference_started': False})
    save(EXP / 'metrics.json', {'schema_version': 'experiment_v2', 'exp_id': EXP.name, 'status': 'registered', 'incomplete': True, 'planned': 1000, 'completed': 0, 'accepted': None, 'derived': None, 'decision': 'pending'})
    (EXP / 'per_item.jsonl').write_text('')
    (EXP / 'experiment.md').write_text('''# User-selected76/100 factory on1000 native tasks

Registered phase C trace_collection on training1000_v1/external_dev. The user selected353 with its separately registered audit-observed-guards-v4; later354–357 alternatives are preserved and are not used. This measures scale yield, without a contemporaneous matched control or an isolated quality-gain claim.

The unchanged restored code reproduced76/100 and the exact historical approved export SHA256 before registration. All new1000 judgments, teacher solves, compressions, semantic reviews and fresh-base replays are generated anew. The production reference patch is privileged teacher guidance only; withheld test_patch, native labels and verification outputs remain controller-only. Student targets are actions only and real observations are loss-masked. There is no human per-record selection.

The source publisher release is frozen before selection. Source records without retained pinned image archives are mechanically unavailable before research; counts and identities remain in config/environment-availability.json and technical preparation diagnostics. Seeded owner-family round robin selects1000 from the materializable release after unchanged evaluation-family and public-benchmark-owner exclusions. All chosen snapshots, issue/base identities, licenses, environment archives and verifier evidence are pinned. No teacher/scorer result was used to choose the cohort. The source release is larger than the historical100 pool; yield differences are not causal comparisons.

Exact353 policy and audit-v4 implementation; GLM-5.3-Flash TP4 on GPUs4–7,131072 context,8 workers, teacher3600s/400 tools/300 turns,16384 response,64K compaction with8 retained events and8192 summary output. Up to3 teacher and4 compression attempts. Student32768 context/sequence,8192 generated,60 tools,60 turns,60s command and360 estimated L4 seconds. All provider/nested usage and overshoots are retained; report first and any attempt separately. Unknown costs remain unknown. Two clean native verifications for each original/replay and unchanged two automatic semantic reviews plus independent audit gate export.

Native image archives are hard-linked without changing image IDs/digests or bytes. To bound loaded-image cache on the owned daemon, the infrastructure controller may unforce-remove completed cohort task image tags that no pending task shares; immutable archives remain available. This does not change a task environment. The controller verifies frozen inputs before work and final audit, records all1000 outcomes and automatically writes approved SFT/provenance/cost reports. It stops only its own inference server after successful completion. H200/fitted timing does not certify Gemma/L4 deployment; preserve7200s reserve for the12-hour/120-task objective. No training, publication or submission.

Results pending. Historical76/100 is a reproduction gate, not a forecast for1000 tasks or blind teacher pass@1. Automatic semantic reviewers remain fallible; this run preserves the user-selected policy rather than silently importing later refinements.
''')
    print(json.dumps({'experiment': EXP.name, 'run_sha256': sha(EXP / 'run.json'), 'planned': 1000, 'families': ready['families'], 'source_availability': run['source_availability'], 'registered_not_launched': True}), flush=True)


if __name__ == '__main__':
    main()
