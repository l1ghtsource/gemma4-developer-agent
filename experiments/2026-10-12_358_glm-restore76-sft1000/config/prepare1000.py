import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

BASE = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
PARENT = BASE / 'experiments/2026-10-11_353_glm-automatic-shell-probe-sft100'
DIAG = BASE / '.runtime/diagnostics/teacher-factory/20261012/restore76'
EXP = BASE / 'experiments/2026-10-12_358_glm-restore76-sft1000'
ROOT = BASE / 'data/trajectories/glm-w4-automatic-guarded-action-1000-v1'


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def copy_pin(source, destination):
    if str(source).endswith('.tgz'):
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def main():
    gate = json.loads((DIAG / 'result.json').read_text())
    assert gate['passed'] and gate['accepted'] == 76
    assert gate['approved_sha256'] == 'cb9dd53257081c230a05e73513d56430aa0d69a835060e97eb9118f935d541ef'
    assert not EXP.exists() and not ROOT.exists(), 'Never overwrite a prepared campaign'
    source = Path('/data/projects/ryzhichkin/gemma4-miner/github-scale-v1/native-dataset-v2').resolve()
    release = BASE / 'data/trajectories/releases' / ('native-v2-' + sha(source / 'manifest.json')[:16])
    assert not release.exists()
    shutil.copytree(source, release, copy_function=copy_pin)
    assert sha(source / 'manifest.json') == sha(release / 'manifest.json')
    save(DIAG / 'release-pin.json', {
        'source_generation': str(source), 'frozen_release': str(release),
        'manifest_sha256': sha(release / 'manifest.json'),
        'snapshot_materialization': 'Immutable source snapshots hard-linked; metadata copied unchanged',
        'source_rows': len((release / 'solver/tasks.jsonl').read_text().splitlines()),
        'created_at_utc': datetime.now(UTC).isoformat(),
    })
    cfg = EXP / 'config'
    cfg.mkdir(parents=True)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '._*')
    shutil.copytree(PARENT / 'registrations/audit-observed-guards-v4/source', cfg / 'source', ignore=ignore)
    shutil.copytree(PARENT / 'config/official-sdk', cfg / 'official-sdk', ignore=ignore)
    shutil.copytree(PARENT / 'config/policy', cfg / 'policy', ignore=ignore)
    collection = json.loads((PARENT / 'config/collection.json').read_text())
    collection['tasks'] = 1000
    save(cfg / 'collection.json', collection)
    env = os.environ | {
        'PYTHONDONTWRITEBYTECODE': '1', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
        'PYTHONPATH': ':'.join([str(BASE / '.runtime/teacher-deps'), str(cfg / 'official-sdk'), str(cfg / 'source/src'), str(cfg / 'source')]),
    }
    subprocess.run([
        str(BASE / '.venv-eval/bin/python'), '-m', 'scripts.trajectories.collect', 'prepare',
        '--release', str(release), '--output', str(ROOT), '--config', str(cfg / 'collection.json'),
        '--policy', str(cfg / 'policy'), '--exclude-manifest', str(BASE / 'experiments/_splits/cv_v2/manifest.json'),
    ], env=env, cwd=cfg / 'source', stdout=(DIAG / 'prepare-cohort.log').open('w'), stderr=subprocess.STDOUT, check=True)
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    archives = ROOT / 'evaluator/image-archives'
    archives.mkdir()
    materialization = []
    for iid, binding in manifest['bindings'].items():
        evidence = Path(binding['evidence'])
        record = evidence / 'image-archive.json'
        original = json.loads(record.read_text())
        src = Path(original['path'])
        assert src.is_file() and src.stat().st_size == original['bytes'], iid
        dst = archives / (iid + '-' + original['image_id'].removeprefix('sha256:')[:12] + '.tar.gz')
        os.link(src, dst)
        updated = original | {'path': str(dst)}
        save(record, updated)
        binding['evidence_hashes']['image-archive.json'] = sha(record)
        materialization.append({
            'instance_id': iid, 'original': original, 'pinned_path': str(dst),
            'pinned_record_sha256': sha(record), 'method': 'same-filesystem immutable hard link',
            'byte_verification': 'Pinned digest and image identity are checked by unchanged NativeSandbox before first image load',
        })
    save(ROOT / 'archive-materialization.json', materialization)
    manifest['environment_archive_materialization'] = {
        'path': str(ROOT / 'archive-materialization.json'),
        'sha256': sha(ROOT / 'archive-materialization.json'),
        'preserved': 'Every original archive SHA256, image identity and byte count; path-only owned materialization before registration',
    }
    save(ROOT / 'manifest.json', manifest)
    ids = [json.loads(line)['instance_id'] for line in (ROOT / 'tasks.jsonl').read_text().splitlines()]
    assert len(ids) == len(set(ids)) == 1000
    save(EXP / 'splits/task_ids.json', ids)
    shutil.copy2(ROOT / 'manifest.json', EXP / 'splits/cohort-manifest.json')
    shutil.copy2(ROOT / 'archive-materialization.json', EXP / 'splits/archive-materialization.json')
    shutil.copy2(DIAG / 'release-pin.json', cfg / 'release-pin.json')
    shutil.copy2(DIAG / 'result.json', EXP / 'artifacts/restore76-gate.json') if (EXP / 'artifacts').exists() else None
    (EXP / 'artifacts').mkdir(exist_ok=True)
    shutil.copy2(DIAG / 'result.json', EXP / 'artifacts/restore76-gate.json')
    save(DIAG / 'cohort-ready.json', {
        'experiment': EXP.name, 'root': str(ROOT), 'source_release': str(release),
        'planned': 1000, 'families': manifest['n_families'],
        'source_rows': len((release / 'solver/tasks.jsonl').read_text().splitlines()),
        'family_excluded': len(manifest['rejected']),
        'same_old_config_except_tasks': True, 'fresh_all_stages': True,
        'manual_record_selection': False, 'snapshot_bytes': sum(Path(b['snapshot']).stat().st_size for b in manifest['bindings'].values()),
        'archive_bytes': sum(r['original']['bytes'] for r in materialization),
        'prepared_at_utc': datetime.now(UTC).isoformat(),
    })
    print((DIAG / 'cohort-ready.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
