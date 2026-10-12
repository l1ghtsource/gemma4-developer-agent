import json,os,subprocess,time
from pathlib import Path
from copy import deepcopy

from gemma4_agent.trajectories.agent import context,instrument_tools
from gemma4_agent.trajectories.audit import audit_export,check_replay_lineage
from gemma4_agent.trajectories.budgets import gemma_messages
from gemma4_agent.trajectories.contracts import CollectionConfig,CompactPlan,digest,write_json
from gemma4_agent.trajectories.sandbox import NativeSandbox,execute_plan

base=Path('/data/projects/ryzhichkin/gemma4-developer-agent')
exp=base/'experiments/2026-10-11_353_glm-automatic-shell-probe-sft100'
registration=exp/'registrations/audit-observed-guards-v3'
reg=json.loads((registration/'registration.json').read_text())
for name,sha in reg['input_hashes'].items():assert digest(Path(name))==sha,name
root=base/'data/trajectories/glm-w4-automatic-guarded-action-100-v3'
old=digest(root/'sft-approved.jsonl')
assert old==reg['parent_approved_sha256']
daemon=json.loads((base/'.runtime/docker-v7/registration.json').read_text())
main=['docker','--host','unix:///var/run/docker.sock']
actual=json.loads(subprocess.check_output(main+['inspect',daemon['container_id']],text=True))[0]
assert actual['Id']==daemon['container_id'] and actual['Config']['Labels']['gemma4.teacher.daemon.owner']=='scalable-v6'
if not actual['State']['Running']:subprocess.run(main+['start',daemon['container_id']],check=True,stdout=subprocess.DEVNULL)
socket=base/'.runtime/docker-v7/docker.sock'
for attempt in range(60):
 if socket.exists():
  subprocess.run(main+['exec',daemon['container_id'],'chown',f"{daemon['socket_owner_uid']}:{daemon['socket_owner_gid']}",str(socket)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  ready=subprocess.run(['docker','--host',daemon['docker_host'],'info'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  if ready.returncode==0:break
 time.sleep(1)
else:raise RuntimeError('Owned native Docker daemon did not become ready within 60 seconds')
config=CollectionConfig.model_validate_json((root/'config.json').read_text())
task=next(r for r in map(json.loads,(root/'tasks.jsonl').read_text().splitlines()) if r['instance_id']=='NVIDIA__SkillEvaluator-99')
binding=json.loads((root/'manifest.json').read_text())['bindings'][task['instance_id']]
sandbox=NativeSandbox(config.docker_host,'audit-observed-guards-v3-capability')
container=sandbox.start(sandbox.image(Path(binding['evidence'])),Path(binding['snapshot']),task['base_commit'],'actual-audit-guard-fixture')
try:
 output=registration/'capability';output.mkdir()
 ctx=context(config,sandbox,container,task,output,teacher=False)
 functions=instrument_tools(ctx,output,guarded_file_tools=True,guarded_source_edits=True)
 path='src/skillevaluator/validators/frontmatter_parser.py'
 # Controller-only fixture anchor; the denied edit must not see it as an observation.
 anchor=sandbox.exec(container,'head -n1 '+path).stdout.rstrip('\n')
 before=sandbox.exec(container,'sha256sum '+path).stdout
 plan=CompactPlan.model_validate({'steps':[
 {'tool_name':'write_file','arguments':{'filepath':'tests/test_audit_guard.py','content':'assert False'}},
 {'tool_name':'edit_file','arguments':{'filepath':path,'old_string':anchor,'new_string':'# actual audit guard capability\n'+anchor}},
 {'tool_name':'read_file','arguments':{'filepath':path,'start_line':1,'end_line':8}},
 {'tool_name':'edit_file','arguments':{'filepath':path,'old_string':anchor,'new_string':'# actual audit guard capability\n'+anchor}},
 {'tool_name':'submit_patch','arguments':{}}],'final':''})
 messages=[{'role':'system','content':'Actual capability policy'}, {'role':'user','content':task['problem_statement']}]
 observations,_=execute_plan(plan.steps,functions,messages,expected_errors={0:'FileWriteProtected',1:'SourceNotObserved'})
 ledger=list(map(json.loads,(output/'tools.jsonl').read_text().splitlines()))
 # Public denials are present in the real ledger; this frozen tool wrapper did not
 # increment the SDK's separate internal counter for those two denied calls.
 assert ctx.tool_calls_used==3 and len(ledger)==5
 tools=json.loads((root/'artifacts/NVIDIA__SkillEvaluator-99/teacher-0/solve.json').read_text())['tools']
 record={**task,'messages':gemma_messages(messages),'tools':tools}
 args={'record':record,'task':task,'policy':'Actual capability policy','tools':tools,'plan':plan,'ledger':ledger,'observations':observations,'guarded_file_tools':True,'guarded_source_edits':True}
 check_replay_lineage(**args)
 for index in [0,1]:
  fake=deepcopy(args);fake['ledger'][index]['origin']='invented_guard'
  rejected=False
  try:check_replay_lineage(**fake)
  except ValueError:rejected=True
  assert rejected
 undeclared=deepcopy(args);undeclared['guarded_file_tools']=undeclared['guarded_source_edits']=False
 rejected=False
 try:check_replay_lineage(**undeclared)
 except ValueError:rejected=True
 assert rejected
 assert observations[0]['result']['error_type']=='FileWriteProtected' and observations[1]['result']['error_type']=='SourceNotObserved'
 assert ctx.patch_submitted and before!=sandbox.exec(container,'sha256sum '+path).stdout
 ctx.stop_agent_session()
 write_json(output/'result.json',{'passed':True,'actual_sdk':True,'actual_guard_denials_and_read_edit_recovery':True,'five_ledger_actions_three_sdk_counted_actions':True,'forged_and_undeclared_origins_rejected':True,'fixture_not_training_data':True,'model_calls':0})
finally:sandbox.close()
# Do not rewrite the completed controller's dataset or audit result.
result=audit_export(root,require_complete=True,destination=registration/'output')
assert digest(root/'sft-approved.jsonl')==old
assert result['completed']==100 and result['accepted']>=63
prior={r['instance_id'] for r in map(json.loads,(root/'sft-approved.jsonl').read_text().splitlines())}
current={r['instance_id'] for r in map(json.loads,(registration/'output/sft-approved.jsonl').read_text().splitlines())}
assert prior<=current
write_json(registration/'result.json',{'completed':100,'accepted':len(current),'previous_accepted':len(prior),'gains':sorted(current-prior),'losses':sorted(prior-current),'parent_dataset_preserved':True,'approved_dataset':str(registration/'output/sft-approved.jsonl'),'approved_sha256':digest(registration/'output/sft-approved.jsonl'),'automatic_selection':True,'model_calls_added':0,'additional_rejections':result['additional_audit_rejections'],'complete_factory_cost':result['provider_cost']['complete_cost']})
print((registration/'result.json').read_text())
