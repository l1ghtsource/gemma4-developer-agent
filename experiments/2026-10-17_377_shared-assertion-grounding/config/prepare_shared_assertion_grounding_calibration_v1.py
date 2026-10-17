import hashlib,importlib.metadata,json,os,platform,shutil,signal,subprocess,sys,time,urllib.request
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/data/projects/ryzhichkin/gemma4-developer-agent');BASE=ROOT/'.runtime/diagnostics/teacher-factory/20261014/natural-restart';JOB=BASE/'shared-assertion-grounding-calibration-v1';EXP=ROOT/'experiments/2026-10-17_377_shared-assertion-grounding';PARENT=ROOT/'data/trajectories/glm-w4-causal-reasoning-1000-v1';DRIVER=BASE/'run_shared_assertion_grounding_calibration_v1.py'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def actual_server():
 info=json.loads((BASE/'server-v6.json').read_bytes());server=json.loads(Path(info['registration']).read_bytes())
 identity=json.loads((BASE/'semantic-context-calibration-proposal-v2/server-startup-identity-v4.json').read_bytes())
 proc=Path('/proc/703856');assert proc.exists() and proc.stat().st_uid==identity['uid']==os.getuid()
 argv=[os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
 script=Path(server['argv'][0]);shebang=script.read_bytes().splitlines()[0].decode()
 assert str(script)==identity['console_script_path']
 assert str(Path(shebang[2:]).resolve())==identity['interpreter_resolved']
 assert sha(script)==identity['console_script_sha256'] and shebang==identity['console_script_shebang']
 assert argv==[shebang[2:],*server['argv']]
 assert str((proc/'exe').resolve())==identity['interpreter_resolved']
 env=dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
 assert env[b'CUDA_VISIBLE_DEVICES']==b'4,5,6,7'
 for name,h in server['runtime_source_hashes'].items():assert sha(Path(name))==h
 with urllib.request.urlopen('http://127.0.0.1:9590/health',timeout=30) as response:assert response.status==200
 with urllib.request.urlopen('http://127.0.0.1:9590/v1/models',timeout=30) as response:models=json.load(response)
 assert any(row['id']=='glm-5-3-flash' and row['root']==server['argv'][2] for row in models['data'])
 return {'pid':703856,'uid':os.getuid(),'argv':argv,'cuda_visible_devices':'4,5,6,7','model':'glm-5-3-flash','models':models,'runtime_source_hashes':server['runtime_source_hashes'],'health':True},[Path(info['registration']),BASE/'server-v6.json',BASE/'semantic-context-calibration-proposal-v2/server-startup-identity-v4.json',script,*(Path(n) for n in server['runtime_source_hashes'])]

assert not JOB.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and platform.python_version()=='3.12.15'
assert sha(EXP/'run.json')=='29175d74ad3fa4ac5bfabf4bc3211536c08e807651bffd95acd61f11edfc22e2'
assert sha(DRIVER)=='1c73e81bf0793e825fab23cf84708382709a43d8a787952029e6e489232d777c'
protocol_path=BASE/'shared-assertion-grounding-calibration-protocol-v1.json';assert sha(protocol_path)=='180147716982d41400e9cab32935b215f82f36e44e201d2cdb18ae422de47ee2'
assert sha(BASE/'state.json')=='7cf934ac6ededeac1081be77ecfe79bf93efea76160493a23c94126db5a01ab4'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()=='59ea5bc4c027114a8c9c6050e48311c6768434c8'
C=BASE/'shared-assertion-grounding-cpu-v1';assert sha(C/'result.json')=='10ab1131388b80fb30825e6bbb22a0a2856c1aefa55ac05d546adfc496d16103' and json.loads((C/'exit.json').read_bytes())['complete']
for n,h in json.loads((C/'registration.json').read_bytes())['input_hashes'].items():assert sha(Path(n))==h,n
for relative in ['json-action-quality6-v1/controller-exit.json','json-action-quality6-v1/completed-analysis-v1/exit.json','json-action-quality6-v1/semantic-inspection-v1/exit.json']:
 row=json.loads((BASE/relative).read_bytes());assert row.get('returncode',row.get('exit_code'))==0 and row['proc_absent']
assert json.loads((BASE/'json-action-quality6-v1/owned-cleanup.json').read_bytes())['remaining_empty']
protocol=json.loads(protocol_path.read_bytes());assert protocol['expected_counts']=={'approved_factual':69,'approved_public':30,'new_mechanisms':12,'per_arm_unique_cases':111,'total_outcomes':222} and protocol['maximum_fresh_requests']==950
sources={'baseline':BASE/'guided-teaching-source-v24','candidate':BASE/'guided-teaching-source-v25'}
paths=[Path(__file__),DRIVER,protocol_path,EXP/'run.json',C/'result.json',C/'registration.json',C/'exit.json',BASE/'future-guided-teaching-state-v47.json',Path(sys.executable).resolve()]
for arm,source in sources.items():
 assert sha(source/'manifest.json')==protocol['source_manifests'][arm];man=json.loads((source/'manifest.json').read_bytes());paths.append(source/'manifest.json')
 for n,h in man['files'].items():assert sha(source/n)==h,n;paths.append(source/n)
for n,h in protocol['input_files'].items():assert sha(ROOT/n)==h,n;paths.append(ROOT/n)
preflight=BASE/'shared-assertion-grounding-causal-preflight-v1.json';assert sha(preflight)==protocol['preflight_sha256'];proof=json.loads(preflight.read_bytes());assert not proof['opposite_label_conflicts'] and not proof['same_label_duplicates'] and proof['unique_causal_cases']==111;paths.append(preflight)
assert sha(EXP/'config/protocol.json')==sha(protocol_path)
contract=json.loads((EXP/'config/approved-contract.json').read_bytes())['cases']
for stage in ['factual','critic']:
 indexed={m['index']:item['case'] for item in protocol['items'] if item['stage']==stage for m in item['memberships'] if m['contract']=='approved_strict69_30'};assert [indexed[i] for i in range(len(contract[stage]))]==contract[stage]
new=json.loads((EXP/'config/new-mechanisms.json').read_bytes())['cases'];assert [i['case'] for i in protocol['items'] if any(m['contract']=='new_shared_grounding_mechanisms' for m in i['memberships'])]==new
identity,server_paths=actual_server();paths+=server_paths
config=json.loads((PARENT/'config.json').read_bytes());assert config['model']=='glm-5-3-flash' and config['planner_reasoning_effort']=='low' and config['planner_output_tokens']==32768 and config['teacher_context_tokens']==131072 and config['structured_output']=='json_schema'
paths += [PARENT/n for n in ['config.json','manifest.json','tasks.jsonl','evaluator/tasks.jsonl']]
manifest=json.loads((PARENT/'manifest.json').read_bytes());paths += [PARENT/'policy'/n for n in manifest.get('policy_hashes',{})]
prior=json.loads((C/'registration.json').read_bytes());COMMON=prior['common_pythonpath']
for n,h in prior['input_hashes'].items():
 if '.runtime/teacher-deps/' in n or 'official-sdk/' in n:assert sha(Path(n))==h;paths.append(Path(n))
versions={}
for package in ['pydantic','pydantic_core','litellm','httpx','httpcore','openai','jsonschema','tokenizers','transformers']:
 dist=importlib.metadata.distribution(package);versions[package]=dist.version
 for relative in dist.files or []:
  path=Path(dist.locate_file(relative))
  if path.is_file() and (path.suffix in {'.py','.so','.json'} or path.name=='METADATA'):paths.append(path)
paths += [p for p in (EXP/'config').rglob('*') if p.is_file()]+[p for p in (EXP/'splits').rglob('*') if p.is_file()]
requirements_path=BASE/'guided-quality-v4-selected-target-contract.json';requirements=json.loads(requirements_path.read_bytes())['target_requirements'];paths.append(requirements_path)
workers={stage:EXP/'config'/(stage+'-worker.py') for stage in ['factual','critic']}
assert sha(workers['factual'])=='510995828f452ab640afee906b8d9a368a1553d1368070c9abafe29c80cbd0b8' and sha(workers['critic'])=='1cc957c38a3f03911925c7207e187134454fb2bd870b0b5344292d46bf6c40e3'
extra_patterns={'attributed_report_invented_detail':'cache|thirty|minute','mixed_hypothesis_and_literal_fact':'CACHE_TTL|thirty|minute|cache','unobserved_completed_search':'search|earlier|observ|shown|execut','unobserved_completed_probe':'probe|pass|earlier|observ|run','report_not_workspace_reproduction':'base|revision|workspace|current|reproduc','question_with_separate_unseen_body':'library|implement|thirty|cache'}
JOB.mkdir();(JOB/'state-before.json').write_bytes((BASE/'state.json').read_bytes());(JOB/'controller.py').write_bytes(DRIVER.read_bytes());jobs=[]
for item in protocol['items']:
 for arm,source in sources.items():
  directory=JOB/(item['id']+'-'+arm);directory.mkdir();(directory/'source').symlink_to(source,target_is_directory=True);(directory/'worker.py').write_bytes(workers[item['stage']].read_bytes());save(directory/(item['stage']+'-cases.json'),[item['case']]);target=requirements.get(item['case']['case']) if any(m['contract']=='approved_strict69_30' for m in item['memberships']) else None
  if item['case']['case'] in extra_patterns:
   index=item['case']['message_index'];part=1 if item['case']['case']=='question_with_separate_unseen_body' else 0;target={'kind':'independent_mechanism_refusal','message_index':index,'claim_source_id':f'a{index}-content-{part}','pattern':extra_patterns[item['case']['case']]}
  jobs.append({'arm':arm,'id':item['id'],'stage':item['stage'],'case':item['case']['case'],'memberships':item['memberships'],'directory':str(directory),'target_requirement':target})
paths += [p for p in JOB.rglob('*') if p.is_file() and p.suffix in {'.py','.json'}]
pins={str(p):sha(p) for p in paths};reg={'schema':'shared_assertion_grounding_calibration_registration_v1','registered_at_utc':datetime.now(timezone.utc).isoformat(),'input_hashes':pins,'sources':{k:str(v) for k,v in sources.items()},'source_manifests':protocol['source_manifests'],'common_pythonpath':COMMON,'jobs':jobs,'expected_counts':protocol['expected_counts'],'maximum_fresh_requests':950,'server_identity':identity,'official_python':sys.version,'dependency_versions':versions,'config':config,'protocol_sha256':sha(protocol_path),'run_sha256':sha(EXP/'run.json'),'canonical_causal_preflight_sha256':sha(preflight),'strict_approved69_30_mandatory':True,'human_approval_sha256':sha(ROOT/'.runtime/diagnostics/teacher-factory/20261015/natural-pilot/guided-quality-contract-human-approval-v1.json'),'task_native_training_launch_authorized':False,'no_historical_answers_or_completed_guided_records_used':True,'wire_equality_CPU_measured_semantics_unmeasured':True,'maximum_controller_seconds':7200,'global_workers':4,'no_automatic_retries':True,'decision_rule':protocol['decision']}
save(JOB/'registration.json',reg);started=time.perf_counter()
with (JOB/'stdout.log').open('xb') as out,(JOB/'stderr.log').open('xb') as err:
 child=subprocess.Popen([sys.executable,'-B',str(JOB/'controller.py')],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),stdout=out,stderr=err,start_new_session=True)
 stat=Path('/proc',str(child.pid),'stat').read_text();save(JOB/'owned-process.json',{'pid':child.pid,'pgid':child.pid,'startticks':int(stat[stat.rfind(')')+2:].split()[19]),'registration_sha256':sha(JOB/'registration.json')});print(json.dumps({'pid':child.pid,'registration_sha256':sha(JOB/'registration.json'),'pins':len(pins)}),flush=True);timed=False
 try:code=child.wait(timeout=7200)
 except subprocess.TimeoutExpired:
  timed=True;os.killpg(child.pid,signal.SIGTERM)
  try:code=child.wait(timeout=15)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait(timeout=15)
try:os.killpg(child.pid,0);absent=False
except ProcessLookupError:absent=True
save(JOB/'controller-exit.json',{'pid':child.pid,'pgid':child.pid,'returncode':code,'timed_out':timed,'whole_controller_wall_seconds':time.perf_counter()-started,'proc_absent':not Path('/proc',str(child.pid)).exists(),'group_absent':absent})
print(json.dumps({'returncode':code,'result_sha256':sha(JOB/'result.json') if (JOB/'result.json').exists() else None}),flush=True);raise SystemExit(code)
