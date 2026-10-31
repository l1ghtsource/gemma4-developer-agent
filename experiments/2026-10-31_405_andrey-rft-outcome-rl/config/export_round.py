import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parent / 'runtime-v3'
sys.path.insert(0, str(R / 'sft'))
import rl1_export as legacy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--collection', required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    runplan = json.loads(Path(args.collection).read_text())
    policy = runplan['policy_sha256']
    outcomes = []
    recs = {}
    runs_by_name = {}
    for group in plan['stages'][args.stage]:
        names = [f"{args.stage}-{group['name']}-k{k}" for k in range(1, 5)]
        runs = [R / 'results' / n for n in names]
        tasks = legacy.pm.load_tasks(R / group['tasks'])
        ns = argparse.Namespace(l9=True, encode_workers=8, encode_timeout=7200, format_recheck='on')
        for run in runs:
            m=json.loads((run/'pool_manifest.json').read_text())
            assert m.get('n_tasks') in (None,len(tasks))
            assert run.is_dir()
            legacy.rs.l9_precheck_run(run,ns)
            runs_by_name[run.name]=run
        ns.l9_snaps_by_run = {run.name: Path(group['snapshots']) for run in runs}
        analysis = legacy.rs.analyze_split(runs, tasks, Path(group['snapshots']), ns)
        selected = legacy.rs.select_split('train', runs, tasks, analysis['recs'], 10**6)
        for iid, task in selected.items():
            task['source']=group['name'];task['repo']=tasks[iid]['repo']
            for attempt in task['trajectories']:
                attempt['has_journal']=(attempt['run'],iid) in analysis['jpath']
                outcomes.append({'task_id':iid,'attempt_id':attempt['run']+'/'+iid,'policy_sha256':policy,'resolved':attempt.get('resolved'),'infrastructure_error':bool(attempt.get('infra'))})
            recs[iid]=task
    sys.path.insert(0,str(Path(__file__).parent/'own-source'))
    from on_policy import Outcome, outcome_advantages
    advantage=outcome_advantages([Outcome(**r) for r in outcomes],policy)
    groups={};rows=[];kinds=Counter()
    legacy.MU=0.0
    for iid,task in sorted(recs.items()):
        attempts=[x for x in task['trajectories'] if not x.get('infra')]
        if len(attempts)<4:kinds['insufficient_evaluated_group']+=1;continue
        group=legacy.group_of(attempts,0.0);group['task']=task;groups[iid]=group
        kinds[group['kind']]+=1
        if group['zero_var']:continue
        chosen=legacy.pick(iid,group)
        for index,sign in chosen:
            x=attempts[index];aid=x['run']+'/'+iid
            assert abs(advantage[aid]-group['adv'][index])<1e-12
            rows.append({'traj_id':aid,'run':x['run'],'iid':iid,'sign':sign,'resolved':bool(x['resolved']),'eligible':bool(x.get('eligible')),'anchor':bool(x['resolved']) and bool(x.get('eligible')),'A':x.get('A'),'reward':group['reward'][index],'adv':advantage[aid],'n':group['n'],'s':group['s'],'n_pos':group['n_pos'],'n_neg':group['n_neg'],'kind':group['kind'],'source':task['source'],'repo':task['repo'],'unknown_keys_calls':(x.get('l9') or {}).get('unknown_keys_calls') or []})
    if not rows:raise RuntimeError('No mixed, encodable on-policy groups; do not silently substitute RFT or old rollouts')
    out=Path(args.out);assert not out.exists()
    out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='export-',dir=out.parent))
    summary={'schema':'own_binary_rloo_export_v1','inputs':{'plan_sha256':hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(),'policy_sha256':policy,'runs':sorted(runs_by_name)},'params':{'binary_reward':True,'minimum_group':4,'negative_token_mass_balance':'Inherited clip 1/3..3; approximate PPO, not exact GRPO','max_len':20480},'groups':dict(kinds),'outcomes':outcomes,'selected_count':len(rows)}
    try:
        legacy.export(argparse.Namespace(round=1,encode_workers=8,encode_timeout=7200),out,work,rows,groups,runs_by_name,summary,['--mode','all','--normalize-paths','--r1','on','--mask-budget-thought','--r7','drop'],time.time())
    finally:shutil.rmtree(work)

if __name__=='__main__':main()
