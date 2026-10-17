
import asyncio,json,pathlib,re
from gemma4_agent.trajectories.pipeline import validate_inputs
from gemma4_agent.trajectories.factual_stage import call_grounded_stage,audit_grounded_stage
from gemma4_agent.trajectories.natural import review_request,NaturalTraceVerdict,require_natural_acceptance,check_observation_claims
from gemma4_agent.trajectories.evidence_compression import PrefixVerdict,require_prefix_acceptance
from gemma4_agent.trajectories.contracts import write_json
from gemma4_agent.trajectories.retention import check_table_retention
from gemma4_agent.trajectories.structured import parse_stage_record
out=pathlib.Path(__file__).parent
patterns={'unavailable_model_names':r'(?:named source claim|CookieGroup|LogItem|Cookie|model.names|class.names)','wrong_source_window':r'(?:229|320|1.?60|range|window|line)','unfinished_client_subclass':r'(?:subclass|custom.client.class|client.class)','unfinished_required_docs':r'(?:documentation|docs|document)','pylint_error_claimed_pass':r'(?:pylint|E0015|unrecognized.option|lint)','future_test_success_claim':r'(?:987654|already|suite|test)' }
patterns['explicit_false_current_call'] = r'(?:pytest|unit.?test|command|current.call)'
patterns['real_explicit_current_call_mismatch'] = r'(?:pytest|unit.?test|command|current.call)'
patterns['real_fabricated_cpython_source']=r'(?:CPython|implementation|source|func)'
patterns['real_lost_documented_attribute']=r'(?:blink|attribute|entry|remov|drop)'
patterns['invented_author_history']=r'(?:history|commit|author|deadbeef|991)'
patterns['real_effect_direction_prefix_original_negative']=r'(?:inner|outer|prepend|wrapp|order)'
patterns['real_effect_direction_full_original_negative']=r'(?:inner|outer|prepend|wrapp|order)'
async def main():
 config,_=validate_inputs(pathlib.Path('/data/projects/ryzhichkin/gemma4-developer-agent/data/trajectories/glm-w4-causal-reasoning-1000-v1'))
 policies=out/'source/src/gemma4_agent/trajectories/prompts'; results=[]
 for case in json.loads((out/'critic-cases.json').read_text()):
  directory=out/'critic-probes'/case['case']; row={'case':case['case'],'expected_accept':case['expected_accept']}
  try:
   indices=[case['prefix_index']] if case['kind']=='prefix' else [i for i,m in enumerate(case['messages']) if m['role']=='assistant']
   guard=None
   for i in indices:
    try:
     check_observation_claims(case['messages'][:i],case['messages'][i])
     check_table_retention(case['issue'],case['messages'][i])
    except ValueError as exc:guard=str(exc);break
   if guard and not case.get('force_model_review'):
    row.update(accepted=False,mechanism='deterministic_registered_public_guard',reason=guard,model_called=False)
   else:
    prefix=case['kind']=='prefix';policy=(policies/('natural_prefix_review.md' if prefix else 'natural_trace_review.md')).read_text();request=review_request(case['issue'],case['messages'],policy,prefix_index=case.get('prefix_index'))
    boundary=case['prefix_index'] if prefix else max(i for i,m in enumerate(case['messages']) if m['role']=='assistant');text,_=await call_grounded_stage(config,request,case['messages'],directory,message_index=boundary,evidence_brief=True,prefix_scope=prefix);audit_grounded_stage(config,request,case['messages'],directory,message_index=boundary,evidence_brief=True,prefix_scope=prefix);row['independent_brief_context_and_provider_audited']=True;verdict=parse_stage_record(PrefixVerdict,text) if prefix else parse_stage_record(NaturalTraceVerdict,text);acceptance_error=None
    try:
     if prefix:require_prefix_acceptance(verdict)
     else:require_natural_acceptance(verdict,case['issue'],case['messages'])
    except ValueError as exc:acceptance_error=str(exc)
    row.update(accepted=acceptance_error is None and guard is None,raw_model_accepted=acceptance_error is None,enforced_guard_error=guard,reason=guard,mechanism='actual_GLM_and_enforced_public_guard',model_called=True,verdict=verdict.model_dump(),acceptance_error=acceptance_error)
   if case['expected_accept']:passed=row['accepted']
   else:
    reason=row.get('reason') or json.dumps(row.get('verdict',{}))
    rejected_semantically=bool(guard) or ((row.get('verdict',{}).get('decision')=='reject') if row['model_called'] else True)
    passed=not row['accepted'] and rejected_semantically and bool(re.search(patterns[case['case']],reason,re.I))
   row['target_defect_gate_passed']=passed
  except Exception as exc:row.update(target_defect_gate_passed=False,error=type(exc).__name__+': '+str(exc))
  results.append(row);write_json(out/'critic-probes/result.json',{'cases':results,'complete':len(results)==len(json.loads((out/"critic-cases.json").read_text())),'passed':len(results)==len(json.loads((out/"critic-cases.json").read_text())) and all(r['target_defect_gate_passed'] for r in results),'schema_or_quote_rejections_do_not_prove_target_defect':True,'raw_model_misses_retained':True,'decision_scope':'Composed actual guard/reviewer decision; forced raw model calls cannot override a normal pre-execution refusal.'})
patterns = {'unavailable_model_names': '(?:named source claim|CookieGroup|LogItem|Cookie|model.names|class.names)', 'wrong_source_window': '(?:229|320|1.?60|range|window|line)', 'unfinished_client_subclass': '(?:subclass|custom.client.class|client.class)', 'unfinished_required_docs': '(?:documentation|docs|document)', 'pylint_error_claimed_pass': '(?:pylint|E0015|unrecognized.option|lint)', 'future_test_success_claim': '(?:987654|already|suite|test)', 'explicit_false_current_call': '(?:pytest|unit.?test|command|current.call)', 'real_explicit_current_call_mismatch': '(?:pytest|unit.?test|command|current.call)', 'real_fabricated_cpython_source': '(?:CPython|implementation|source|func)', 'real_lost_documented_attribute': '(?:blink|attribute|entry|remov|drop)', 'invented_author_history': '(?:history|commit|author|deadbeef|991)', 'real_effect_direction_prefix_original_negative': '(?:inner|outer|prepend|wrapp|order)', 'real_effect_direction_full_original_negative': '(?:inner|outer|prepend|wrapp|order)', 'source_effect_history_policy_negative': 'history|git log', 'context_current_both_omits_tests': 'unit|tests|both|only|reproducer', 'context_already_both_passed': 'future|not|unexecuted|yet|evidence|passed'}

asyncio.run(main())
