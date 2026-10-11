import gzip
import hashlib
import json
from pathlib import Path

D = Path('/data/projects/ryzhichkin/gemma4-developer-agent/.runtime/diagnostics/teacher-factory/20261011/prefix-v5-capability-v2')
R = D / 'collection'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cost(paths):
    rows = []
    unknown = []
    for path in paths:
        with gzip.open(path, 'rt') as f:
            calls = list(map(json.loads, f))
        with gzip.open(path.with_name('requests.jsonl.gz'), 'rt') as f:
            requests = sum(1 for _ in f)
        if requests != len(calls):
            unknown.append(str(path.relative_to(R)))
        for c in calls:
            u = c['response'].get('usage')
            if not isinstance(u, dict):
                unknown.append(str(path.relative_to(R)))
            else:
                rows.append((u, c['wall_s']))
    return {'calls': len(rows), 'prompt_tokens': sum(u['prompt_tokens'] for u, _ in rows),
            'completion_tokens': sum(u['completion_tokens'] for u, _ in rows),
            'reasoning_tokens': sum((u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) for u, _ in rows),
            'summed_call_wall_s': sum(w for _, w in rows), 'unknown_usage': unknown,
            'complete': not unknown}


result = json.loads((D / 'result.json').read_text())
records = []
for r in result['results']:
    p = Path(r['sft']).parent
    if r['instance_id'] == 'beartype__beartype-654':
        findings = [{'kind': 'unexecuted_representation_equality', 'action': 'final_summary',
                     'detail': 'The final says the1-tuple repr matches the plain form. The actual edge command prints only repr(b) and checks type(a) is type(b); it never compares repr(a) and repr(b).'}]
    else:
        findings = [{'kind': 'incorrect_numeric_diagnosis', 'actions': [5, 6, 7, 9, 'final_summary'],
                     'detail': 'The writer repeatedly claims =0.0 fails to match int0 and suggests0.0 should not equal int0 under strict typing. The issue and base check show the float query already matches A,C; the faulty extra match is0.6 truncated by int(), not equality of0.0 and0. Correct source/edit/native behavior does not justify these erroneous explanations.'}]
    records.append({'instance_id': r['instance_id'], 'automatic_and_audit_accepted': True,
                    'manual_decision': 'hold', 'approved_for_training': False,
                    'review_scope': 'Full issue, every intention/action/comment/observation, source reads, omissions, patch, final summary, replay budgets and independent audit; prefix writer delivery bound by registered audit.',
                    'findings': findings,
                    'hashes': {n: sha(p / n) for n in ['sft.json', 'tools.jsonl', 'evidence-plan.json', 'patch.diff']},
                    'retained_strengths': 'Actual public base/fix checks, supporting source, production edits and native-positive real replay; beartype masked Git fatal and actual recovery retained.',
                    'budget': {k: v for k, v in json.loads((p / 'budget.json').read_text()).items() if k != 'per_request'}})
paths = list((R / 'artifacts').rglob('provider.jsonl.gz'))
fresh = [p for p in paths if '/compressed-' in str(p.relative_to(R))]
seeded = [p for p in paths if p not in fresh]
report = {'diagnostic_only': True, 'planned_capability_cases': 2,
          'automatic_accepted': 2, 'independent_audit_accepted': 2,
          'manually_reviewed': 2, 'manually_approved': 0, 'manually_held': 2,
          'registration_sha256': sha(D / 'registration.json'), 'result_sha256': sha(D / 'result.json'),
          'fresh_cost': cost(fresh), 'seeded350_cost_not_spent_again': cost(seeded),
          'records': records, 'full100_or_quality_claim': False, 'training_started': False}
(D / 'manual-review.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))
