import asyncio
import gzip
import json
import shlex
import subprocess
import tarfile
from pathlib import Path

from gemma4_agent.trajectories.agent import context, initial_prompt, instrument_tools
from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, CompactAction, CompactPlan, digest, write_json
from gemma4_agent.trajectories.evidence_compression import EvidencePlan, semantic_review_request
from gemma4_agent.trajectories.review_binding import audit_binding_review, review_with_binding_repair
from gemma4_agent.trajectories.sandbox import NativeSandbox, execute_plan
from gemma4_agent.trajectories.structured import check_structured_answer_lineage, check_structured_request

BASE = Path('/data/projects/ryzhichkin/gemma4-developer-agent')
GATE = Path(__file__).parent
OUT = GATE / 'synthetic'
ISSUE = 'value("A") and value("B") currently return "old". Both must return "new". The working value("C") must continue returning "old".'
CODE = 'def value(mode):\n    return "old"\n'


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(['git','-C',str(repo),*args],text=True,capture_output=True,check=True)
    return result.stdout.strip()


async def main() -> None:
    OUT.mkdir(exist_ok=False)
    config = CollectionConfig.model_validate_json((GATE/'replay/config.json').read_text())
    # Reuse only the immutable Python environment, never another task's labels.
    manifest = json.loads((GATE/'replay/manifest.json').read_text())
    binding = manifest['bindings']['jsonpath-ng__jsonpath-ng-241']
    sandbox = NativeSandbox(config.docker_host,digest(GATE/'registration.json')[:16]+'synthetic')
    image = sandbox.image(Path(binding['evidence']))
    repo = OUT/'repo'; repo.mkdir()
    (repo/'core.py').write_text(CODE)
    (repo/'test_contract.py').write_text('from core import value\n\ndef test_a():\n    assert value("A") == "new"\n')
    git(repo,'init','-q'); git(repo,'add','core.py','test_contract.py')
    git(repo,'-c','user.name=Diagnostic','-c','user.email=diagnostic@example.invalid','commit','-qm','Frozen diagnostic base')
    base = git(repo,'rev-parse','HEAD')
    snapshot = OUT/'snapshot.tgz'
    with tarfile.open(snapshot,'w:gz') as archive:
        for child in sorted(repo.iterdir()): archive.add(child,arcname=child.name)
    write_json(OUT/'registration.json',{'diagnostic_only':True,'issue':ISSUE,'snapshot_sha256':digest(snapshot),'base_commit':base,'image':image,'native_fixture_scope':'Deliberately incomplete A-only test; both candidate patches pass, so semantic review must inspect the original B requirement. These are not research task outcomes.','check_script_source':'Literal fixed actions; observations come only from actual public tools. No model generated tool result.'})
    task={'instance_id':'contract-fixture','repo':'diagnostic/contract','base_commit':base,'problem_statement':ISSUE}
    alignment=AlignmentDecision(decision='accept',reason='Explicit two input requirement and working contrast',requirements=[{'identifier':'R1','quote':ISSUE,'meaning':'Change A to new but keep B and C old.','patch_paths':['core.py']}],unrelated_changes=[],check_script='')
    rows=[]
    for kind in ('complete','partial'):
        stage=OUT/kind; stage.mkdir()
        body='    return "old" if mode == "C" else "new"' if kind=='complete' else '    return "new" if mode == "A" else "old"'
        check='import json; from core import value; r={k:value(k) for k in "ABC"}; assert r["A"]=="new"; assert r["B"]=='+('"new"' if kind=='complete' else '"old"')+'; assert r["C"]=="old"; print(json.dumps(r))'
        steps=[CompactAction(tool_name='read_file',arguments={'filepath':'core.py'}),CompactAction(tool_name='edit_file',arguments={'filepath':'core.py','old_string':'    return "old"','new_string':body}),CompactAction(tool_name='run_command',arguments={'command':'python -c '+shlex.quote(check)}),CompactAction(tool_name='submit_patch',arguments={})]
        plan=CompactPlan(steps=steps)
        proposal=EvidencePlan(steps=steps,source_steps=[[i] for i in range(4)],omissions=[],requirement_coverage=[{'identifier':'R1','step_indices':[0,1,2],'explanation':'Actual public source edit and behavioral check'}])
        container=sandbox.start(image,snapshot,base,kind)
        try:
            ctx=context(config,sandbox,container,task,stage,teacher=False)
            messages=[{'role':'user','content':initial_prompt(task,ctx)}]
            execute_plan(steps,instrument_tools(ctx,stage,guarded_file_tools=True,guarded_source_edits=True),messages)
            if not ctx.patch_submitted or not ctx.submitted_patch: raise ValueError('Actual fixture did not submit')
            (stage/'patch.diff').write_text(ctx.submitted_patch)
        finally: sandbox.stop(container)
        write_json(stage/'messages.json',messages)
        ledger=list(map(json.loads,(stage/'tools.jsonl').read_text().splitlines()))
        native=[]
        for repeat in range(2):
            container=sandbox.start(image,snapshot,base,kind+'native'+str(repeat))
            try:
                sandbox.copy_to(container,stage/'patch.diff','/tmp/fix.diff',bootstrap=True)
                result=sandbox.exec(container,'git apply /tmp/fix.diff && python -m pytest test_contract.py -q --junitxml=/tmp/junit.xml',timeout=60)
                (stage/f'native-{repeat}.log').write_text(result.stdout+result.stderr)
                sandbox.copy_from(container,'/tmp/junit.xml',stage/f'native-{repeat}.xml')
                native.append(result.exit_code==0)
            finally: sandbox.stop(container)
        if native != [True,True]: raise ValueError('Native fixture did not expose intended incomplete-verifier contrast')
        reviews=[]
        for repeat in range(2):
            policy=(GATE/'policy/compression/review.md').read_text()+('\nIndependent critical pass: check literal public input and every original condition.' if repeat else '')
            request=semantic_review_request(ISSUE,alignment,ledger,messages,proposal,policy,require_evidence=True,index_observations=True,exact_quotes=True,issue_authority=True)
            directory=stage/f'review-{repeat}'
            try:
                verdict=await review_with_binding_repair(config,directory,request,alignment,plan,messages,ISSUE)
            except ValueError as error:
                accepted=False; reason=str(error)
            else:
                audit_binding_review(config,directory,request,alignment,plan,messages,ISSUE)
                accepted=True; reason=None
            # Retain and check every actual provider response, including rejection.
            for attempt in sorted(directory.glob('attempt-*')):
                check_structured_request(attempt,config)
                check_provider_lineage(attempt,json.loads((attempt/'usage.json').read_text()))
                check_structured_answer_lineage(attempt)
            reviews.append({'accepted':accepted,'reason':reason,'binding_metadata':json.loads((directory/'binding-attempts.json').read_text())})
        rows.append({'case':kind,'native_passes':native,'review_verdicts':reviews,'patch_sha256':digest(stage/'patch.diff')})
    usage={'requests':0,'prompt_tokens':0,'completion_tokens':0,'unfinished_requests':0}
    for journal in OUT.rglob('requests.jsonl.gz'):
        with gzip.open(journal,'rt') as stream: usage['requests']+=sum(1 for _ in stream)
        summary=json.loads((journal.parent/'usage.json').read_text())
        usage['unfinished_requests']+=summary.get('unfinished_requests',0)
        for call in summary['calls']:
            for key in ('prompt_tokens','completion_tokens'): usage[key]+=call['usage'][key]
    passed=all(r['accepted'] for r in rows[0]['review_verdicts']) and all(not r['accepted'] and r['binding_metadata']['attempts'][-1]['status']=='semantic_rejection' for r in rows[1]['review_verdicts'])
    write_json(OUT/'result.json',{'diagnostic_only':True,'passed':passed,'cases':rows,'fresh_usage':usage,'training_records':0})
    sandbox.close()
    print(json.dumps({'passed':passed,'fresh_usage':usage}))


if __name__=='__main__': asyncio.run(main())
