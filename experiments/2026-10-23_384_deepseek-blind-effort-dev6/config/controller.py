import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).parent


async def main():
    from gemma4_agent.trajectories.blind_teacher_diagnostics import run_blind_teacher_quality
    job = ROOT / 'blind-effort-quality6-v1'
    with (job / 'controller-entered.json').open('x') as stream:
        json.dump({'at_utc': datetime.now(UTC).isoformat(), 'no_resume': True}, stream)
    registration = json.loads((job / 'registration.json').read_text())
    for path, sha in registration['input_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    async with asyncio.timeout(registration['controller_wall_seconds']):
        await asyncio.gather(*(run_blind_teacher_quality(Path(registration['cohort']), job / effort,
            Path(registration['policies'])) for effort in registration['arms']))
    results = {}
    for effort in registration['arms']:
        rows = json.loads((job / effort / 'outcomes.json').read_text())
        assert len(rows) == 6
        results[effort] = json.loads((job / effort / 'summary.json').read_text())
    with (job / 'controller-completed.json').open('x') as stream:
        json.dump({'at_utc': datetime.now(UTC).isoformat(), 'all12_complete': True,
            'summaries': results, 'training_qualified': False, 'semantic_inspection_pending': True}, stream, indent=2)


if __name__ == '__main__':
    asyncio.run(main())
