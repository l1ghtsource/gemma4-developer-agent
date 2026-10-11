import json
import sys
import subprocess
from pathlib import Path
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.pipeline import run_collection
from gemma4_agent.trajectories.audit import audit_export
from gemma4_agent.trajectories.report import record_experiment

if __name__=='__main__':
    root,exp=map(Path,sys.argv[1:3])
    run=json.loads((exp/'run.json').read_text())
    for name,expected in run['input_hashes'].items():
        assert digest(exp/name)==expected,name
    run_collection(root)
    audit_export(root,require_complete=True)
    report=record_experiment(root,exp,require_complete=True)
    assert report['accepted_by_audit'] is not None
    approval=json.loads((root/'automatic-approval.json').read_text())
    assert approval['complete'] and approval['dataset_sha256']==digest(root/'sft-approved.jsonl')
    summary={k:v for k,v in report.items() if k!='audit'}
    write_json(exp/'artifacts/final-summary.json',summary)
    with (exp/'experiment.md').open('a') as stream:
        stream.write('\n## Actual automatic result\n\n```json\n'+json.dumps(summary,indent=2)+'\n```\n')
    state_path=exp.parents[1]/'.runtime/diagnostics/teacher-factory/20261011/scalable-state.json'
    state=json.loads(state_path.read_text())
    assert state['experiment']==exp.name
    state.update(status='full100_complete',completed=100,accepted=report['accepted_by_audit'],dataset_goal_met=report['accepted_by_audit']>0,dataset=str(root/'sft-approved.jsonl'),dataset_sha256=digest(root/'sft-approved.jsonl'),approval=str(root/'automatic-approval.json'))
    write_json(state_path,state)
    print(json.dumps(summary))

    subprocess.run([sys.executable,str(exp/'config/runtime/cleanup.py'),str(exp)],check=True)
