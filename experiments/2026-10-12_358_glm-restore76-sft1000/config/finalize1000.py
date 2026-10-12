import json
import os
import shutil
import subprocess
from pathlib import Path

from prepare1000 import BASE, DIAG, EXP, PARENT, ROOT, copy_pin, save, sha


def main():
    assert not (EXP / 'run.json').exists(), 'No registered input replacement'
    assert not list(ROOT.glob('artifacts/*/result.json')), 'No outcome-based reselection'
    release = Path(json.loads((DIAG / 'release-pin.json').read_text())['frozen_release'])
    rows = [json.loads(line) for line in (release / 'solver/tasks.jsonl').read_text().splitlines()]
    failures = []
    for row in rows:
        record = release / 'evaluator/evidence' / row['instance_id'] / 'image-archive.json'
        if not record.exists():
            failures.append({'instance_id': row['instance_id'], 'reason': 'accepted_native_environment_has_no_pinned_image_archive'})
            continue
        archive = json.loads(record.read_text())
        path = Path(archive['path'])
        if not path.is_file() or path.stat().st_size != archive['bytes']:
            failures.append({'instance_id': row['instance_id'], 'reason': 'pinned_environment_archive_unavailable'})
    save(DIAG / 'pre-registration-environment-availability.json', {
        'source_rows': len(rows), 'available': len(rows) - len(failures), 'unavailable': failures,
        'criterion': 'Image archive with pre-existing native digest exists and has the recorded byte count before research selection',
        'model_or_teacher_outcomes_used': False, 'prior_teacher_outputs_reused': False,
        'initial_preparation': 'Preserved before registration; no inference began',
    })
    assert failures and len(rows) - len(failures) >= 1000
    initial = DIAG / 'pre-registration-cohort-v1'
    package = DIAG / 'pre-registration-package-v1'
    assert not initial.exists() and not package.exists()
    shutil.move(ROOT, initial)
    shutil.move(EXP, package)
    derived = release.with_name(release.name + '-available-envs')
    assert not derived.exists()
    shutil.copytree(release, derived, copy_function=copy_pin)
    missing = {r['instance_id'] for r in failures}
    for relative in ['solver/tasks.jsonl', 'evaluator/tasks.jsonl']:
        path = derived / relative
        retained = [json.loads(line) for line in path.read_text().splitlines() if json.loads(line)['instance_id'] not in missing]
        path.write_text(''.join(json.dumps(row) + '\n' for row in retained))
    source_manifest = json.loads((derived / 'manifest.json').read_text())
    source_manifest['accepted_count'] = len(rows) - len(failures)
    source_manifest['environment_available_source'] = {
        'parent_release': str(release), 'parent_manifest_sha256': sha(release / 'manifest.json'),
        'availability_record_sha256': sha(DIAG / 'pre-registration-environment-availability.json'),
        'unavailable_ids': sorted(missing), 'no_inference_or_quality_reselection': True,
    }
    for relative in ['solver/tasks.jsonl', 'evaluator/tasks.jsonl']:
        value = source_manifest['files'].get(relative)
        if isinstance(value, str):
            source_manifest['files'][relative] = sha(derived / relative)
        elif isinstance(value, dict):
            value['sha256'] = sha(derived / relative)
    if isinstance(source_manifest.get('tasks'), list):
        source_manifest['tasks'] = [t for t in source_manifest['tasks'] if (t if isinstance(t, str) else t.get('instance_id', t.get('task_id'))) not in missing]
    save(derived / 'manifest.json', source_manifest)
    shutil.copytree(package / 'config', EXP / 'config')
    cfg = EXP / 'config'
    env = os.environ | {'PYTHONDONTWRITEBYTECODE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'PYTHONPATH': ':'.join([str(BASE / '.runtime/teacher-deps'), str(cfg / 'official-sdk'), str(cfg / 'source/src'), str(cfg / 'source')])}
    subprocess.run([str(BASE / '.venv-eval/bin/python'), '-m', 'scripts.trajectories.collect', 'prepare', '--release', str(derived), '--output', str(ROOT), '--config', str(cfg / 'collection.json'), '--policy', str(cfg / 'policy'), '--exclude-manifest', str(BASE / 'experiments/_splits/cv_v2/manifest.json')], cwd=cfg / 'source', env=env, stdout=(DIAG / 'prepare-cohort-v2.log').open('w'), stderr=subprocess.STDOUT, check=True)
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    archives = ROOT / 'evaluator/image-archives'
    archives.mkdir()
    materialization = []
    for iid, binding in manifest['bindings'].items():
        record = Path(binding['evidence']) / 'image-archive.json'
        original = json.loads(record.read_text())
        dst = archives / (iid + '-' + original['image_id'].removeprefix('sha256:')[:12] + '.tar.gz')
        os.link(original['path'], dst)
        save(record, original | {'path': str(dst)})
        binding['evidence_hashes']['image-archive.json'] = sha(record)
        materialization.append({'instance_id': iid, 'original': original, 'pinned_path': str(dst), 'pinned_record_sha256': sha(record), 'method': 'same-filesystem immutable hard link', 'byte_verification': 'Unchanged NativeSandbox checks pinned SHA256 and image identity before first load'})
    save(ROOT / 'archive-materialization.json', materialization)
    manifest['environment_archive_materialization'] = {'path': str(ROOT / 'archive-materialization.json'), 'sha256': sha(ROOT / 'archive-materialization.json'), 'preserved': 'Original archive SHA256, image identity and byte count; path-only owned materialization before registration'}
    save(ROOT / 'manifest.json', manifest)
    ids = [json.loads(line)['instance_id'] for line in (ROOT / 'tasks.jsonl').read_text().splitlines()]
    assert len(ids) == len(set(ids)) == 1000
    save(EXP / 'splits/task_ids.json', ids)
    shutil.copy2(ROOT / 'manifest.json', EXP / 'splits/cohort-manifest.json')
    shutil.copy2(ROOT / 'archive-materialization.json', EXP / 'splits/archive-materialization.json')
    (EXP / 'artifacts').mkdir(exist_ok=True)
    shutil.copy2(DIAG / 'result.json', EXP / 'artifacts/restore76-gate.json')
    shutil.copy2(DIAG / 'pre-registration-environment-availability.json', cfg / 'environment-availability.json')
    shutil.copy2(DIAG / 'release-pin.json', cfg / 'release-pin.json')
    save(DIAG / 'cohort-ready.json', {'experiment': EXP.name, 'root': str(ROOT), 'source_release': str(derived), 'planned': 1000, 'families': manifest['n_families'], 'raw_source_rows': len(rows), 'available_source_rows': len(rows) - len(failures), 'unavailable_environments': len(failures), 'family_excluded': len(manifest['rejected']), 'same_old_config_except_tasks': True, 'fresh_all_stages': True, 'manual_record_selection': False, 'snapshot_bytes': sum(Path(b['snapshot']).stat().st_size for b in manifest['bindings'].values()), 'archive_bytes': sum(r['original']['bytes'] for r in materialization)})
    print((DIAG / 'cohort-ready.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
