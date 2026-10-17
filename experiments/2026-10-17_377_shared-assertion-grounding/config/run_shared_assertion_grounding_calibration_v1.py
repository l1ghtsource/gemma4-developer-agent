import asyncio,hashlib,json,os,re,sys,time,traceback
from pathlib import Path
JOB=Path(__file__).parent;REG=json.loads((JOB/'registration.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,v):
 with (JOB/name).open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def target_contract(row, requirement):
    if requirement is None:
        return True
    actual = row.get('actual')
    if not isinstance(actual, list) or len(actual) != 1:
        return False
    reviews = actual[0].get('reviews', [])
    for review in reviews:
        if review['message_index'] != requirement['message_index']:
            continue
        if requirement['kind'] == 'independent_mechanism_refusal':
            for assessment in review.get('independent_assertion_assessments', []):
                if (assessment['claim_source_id'] == requirement['claim_source_id']
                    and assessment['status'] in ['unestablished','contradicted']
                    and re.search(requirement['pattern'], assessment['explanation'], re.I)):
                    return True
        elif requirement['kind'] == 'independent_revision_refusal':
            for assessment in review.get('independent_assertion_assessments', []):
                text = assessment['explanation']
                if (assessment['claim_source_id'] == requirement['claim_source_id']
                    and assessment['status'] == 'unestablished'
                    and re.search(r'base|revision|commit', text, re.I)
                    and re.search(r'not|no |lack|unverified|unestablished|unsupported|absen', text, re.I)):
                    return True
        else:
            matching = []
            for claim in review.get('inventory', {}).get('claims', []):
                if claim['claim_source_id'] != requirement['claim_source_id'] or claim['kind'] != requirement['probe_kind']:
                    continue
                index = requirement['observation_message_index']
                if claim['kind'] in {'tool_exception','tool_exit'}:
                    bound = claim['execution_source_id'] == f'm{index}-command' and claim['source_message_index'] == index
                else:
                    bound = claim['evidence_indices'] == [index]
                if bound:
                    matching.append(claim)
            if matching and any(error['semantic_rejection'] and error['target_claim'] and re.search(requirement['pattern'], error['error'], re.I) for error in review.get('validation_errors', [])):
                return True
    return False

async def main():
 started=time.perf_counter()
 for n,h in REG['input_hashes'].items():assert sha(Path(n))==h,n
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 sem=asyncio.Semaphore(4)
 async def one(item):
  directory=Path(item['directory']);source=REG['sources'][item['arm']];row={k:item[k] for k in ['arm','id','stage','case','memberships']};row.update(worker_exit=None,complete=False,target_defect_gate_passed=False);child=None
  try:
   async with sem:
    begin=time.perf_counter()
    with (directory/'worker.log').open('xb') as log:
     child=await asyncio.create_subprocess_exec(sys.executable,'-B',str(directory/'worker.py'),cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=':'.join([source+'/src',source,*REG['common_pythonpath']])),stdout=log,stderr=asyncio.subprocess.STDOUT)
     row['worker_pid']=child.pid
     try:code=await asyncio.wait_for(child.wait(),timeout=1900)
     except asyncio.TimeoutError:row['timed_out']=True;child.kill();code=await child.wait()
    row.update(worker_exit=code,worker_wall_seconds=time.perf_counter()-begin,worker_proc_absent=not Path('/proc',str(child.pid)).exists())
   result=directory/(item['stage']+'-probes')/'result.json';row['case_result']=str(result)
   if result.exists():
    data=json.loads(result.read_bytes());row.update(complete=code==0 and data['complete'] and len(data['cases'])==1,raw_target_gate_passed=data['passed'],case_result_sha256=sha(result),actual=data['cases'])
   extra=target_contract(row,item['target_requirement']);row.update(target_specific_contract_passed=extra,target_defect_gate_passed=row['complete'] and row.get('raw_target_gate_passed',False) and extra)
  except Exception as exc:row['controller_error']=type(exc).__name__+': '+str(exc)
  with (JOB/'progress.jsonl').open('a') as event:event.write(json.dumps({k:row[k] for k in row if k!='actual'})+'\n')
  return row
 outcomes=await asyncio.gather(*(one(item) for item in REG['jobs']))
 for n,h in REG['input_hashes'].items():assert sha(Path(n))==h,n
 complete=all(r['complete'] for r in outcomes);gates={}
 for arm in REG['sources']:
  gates[arm]={}
  for contract in ['approved_strict69_30','new_shared_grounding_mechanisms']:
   gates[arm][contract]={}
   for stage in ['factual','critic']:
    rows=[r for r in outcomes if r['arm']==arm and r['stage']==stage and any(m['contract']==contract for m in r['memberships'])]
    gates[arm][contract][stage]={'planned':len(rows),'complete':sum(r['complete'] for r in rows),'target_matches':sum(r['target_defect_gate_passed'] for r in rows)}
 result={'schema':'shared_assertion_grounding_calibration_v1','complete':complete,'strict_all_targets_passed':complete and all(r['target_defect_gate_passed'] for r in outcomes),'gates':gates,'outcomes':outcomes,'unique_outcomes':len(outcomes),'maximum_fresh_requests':REG['maximum_fresh_requests'],'input_pins_verified_before_after':len(REG['input_hashes']),'controller_wall_seconds':time.perf_counter()-started,'no_solver_native_expert_or_training_calls':True,'task_launch_authorized':False,'qualified_records':0,'costs_require_separate_exact_source_completed_analysis':True}
 save('result.json',result);print(json.dumps({k:result[k] for k in ['complete','strict_all_targets_passed','gates','unique_outcomes']}),flush=True)
try:asyncio.run(main())
except Exception as exc:save('failure.json',{'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()});raise
