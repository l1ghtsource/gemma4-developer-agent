import asyncio
from pathlib import Path

from native6_policy_protocol_v1 import (
    ARMS, BASE, JOB, ROOT, await_record, checked_identity, load, registration, save, sha, timestamp,
)


async def main():
    import os
    argv = [str(ROOT / '.venv-eval/bin/python'), '-B', str(BASE / 'run_native6_disciplined_policy_v1.py')]
    own = checked_identity(os.getpid(), argv)
    save(JOB / 'controller-entered.json', {'at_utc': timestamp(), **own, 'waiting_for_parent_approval_before_model_or_native_calls': True, 'experiment_run_sha256': sha(JOB / 'experiment-run.json')})
    approved = await_record(JOB / 'controller-approved.json')
    assert approved['controller_identity'] == own and approved['experiment_run_sha256'] == sha(JOB / 'experiment-run.json')
    item = registration()
    health = load(JOB / 'actual-server-prelaunch.json')
    assert health['passed'] and health['model'] == 'deepseek-v4.1-flash-local'
    from gemma4_agent.trajectories.blind_teacher_diagnostics import run_blind_teacher_quality
    import gemma4_agent.trajectories.natural as source_module
    assert Path(source_module.__file__).resolve().is_relative_to(BASE / 'source-local-v7')
    save(JOB / 'model-native-entry-approved.json', {'at_utc': timestamp(), 'controller_identity': own, 'controller_parent_verified_before_calls': True, 'prelaunch_sha256': sha(JOB / 'actual-server-prelaunch.json'), 'controller_approval_sha256': sha(JOB / 'controller-approved.json'), 'no_resume': True})
    async with asyncio.timeout(item['controller_wall_seconds']):
        await asyncio.gather(*(run_blind_teacher_quality(Path(item['cohort']), JOB / arm, Path(item['policy_directories'][arm])) for arm in ARMS))
    summaries = {}
    for arm in ARMS:
        outcomes = load(JOB / arm / 'outcomes.json')
        assert len(outcomes) == 6
        summaries[arm] = load(JOB / arm / 'summary.json')
    save(JOB / 'controller-completed.json', {'at_utc': timestamp(), 'all12_complete': True, 'summaries': summaries, 'source7_completed_audit_pending': True, 'whole_native_reasoning_inspection_pending': True, 'training_qualified_records': 0})


if __name__ == '__main__':
    asyncio.run(main())
