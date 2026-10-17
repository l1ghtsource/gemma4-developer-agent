import asyncio
import json
from pathlib import Path

from gemma4_agent.trajectories.assertion_review import AssertionReview, assertion_refusals
from gemma4_agent.trajectories.pipeline import validate_inputs
from gemma4_agent.trajectories.factual_stage import call_factual_stage, audit_factual_stage, factual_stage_observations
from gemma4_agent.trajectories.factual import FactualInventory, FactualRejection, factual_request, validate_fact, inventory_observations, assertion_quote, indexed_assertions
from gemma4_agent.trajectories.factual_reviews import factual_scopes
from gemma4_agent.trajectories.contracts import write_json
from gemma4_agent.trajectories.structured import parse_stage_record

out = Path(__file__).parent

async def main():
    config, _ = validate_inputs(Path('/data/projects/ryzhichkin/gemma4-developer-agent/data/trajectories/glm-w4-causal-reasoning-1000-v1'))
    policy = (out/'source/src/gemma4_agent/trajectories/prompts/natural_factual_review.md').read_text()
    cases = json.loads((out/'factual-cases.json').read_text())
    results = []
    for case in cases:
        scopes = [case['message_index']] if 'message_index' in case else factual_scopes(case['messages'], 'message')
        directory = out/'factual-probes'/case['case']
        row = {'case':case['case'], 'expected_accept':case['expected_accept'], 'scopes':scopes, 'reviews':[]}
        for index in scopes:
            prefix = case['messages'][:index+1]
            review = {'message_index':index, 'target_rejected':False, 'covered':case['kind']=='outside_probe_scope', 'technical_error':False}
            try:
                text, usage = await call_factual_stage(config,case['issue'],case['messages'],policy,directory/f'message-{index}',message_index=index,evidence_brief=True,assertion_review=True)
                if not usage['usage_complete']:
                    raise ValueError('Calibration has incomplete provider usage')
                inventory = audit_factual_stage(config,case['issue'],case['messages'],policy,directory/f'message-{index}',message_index=index,evidence_brief=True,assertion_review=True)
                review['independent_brief_context_and_provider_audited'] = True
                review['independent_assertion_context_and_provider_audited'] = True
                review['independent_assertion_assessments'] = parse_stage_record(AssertionReview,(directory/f'message-{index}'/'assertion-review/answer.txt').read_text()).model_dump(exclude_unset=True)['assessments']
                errors = []
                for claim in inventory.claims:
                    quote = assertion_quote(claim, prefix)
                    relevant = (claim.kind==case['kind'] or (claim.kind=='python_prefix_order' and case['kind']=='outside_probe_scope')) and (quote in case['claim_quote'] or case['claim_quote'] in quote)
                    review['covered'] = review['covered'] or relevant
                    try:
                        validate_fact(claim, prefix)
                    except FactualRejection as exc:
                        errors.append({'semantic_rejection':True,'target_claim':relevant,'error':str(exc)})
                        review['target_rejected'] = review['target_rejected'] or relevant
                    except Exception as exc:
                        errors.append({'semantic_rejection':False,'target_claim':relevant,'error':type(exc).__name__+': '+str(exc)})
                        review['technical_error'] = True
                sources = {x['source_id']:x['text'] for x in indexed_assertions(prefix)}
                unsupported = [*inventory.unsupported_factual_quotes, *(sources[x] for x in inventory.unsupported_claim_ids), *assertion_refusals(prefix,directory/f'message-{index}'/'assertion-review',message_index=index)]
                quoted_reject = any(q in case['claim_quote'] or case['claim_quote'] in q for q in unsupported)
                try:
                    observations = factual_stage_observations(inventory,prefix,directory/f'message-{index}',message_index=index,assertion_review=True)
                    write_json(directory/f'message-{index}'/'deterministic-probes.json', observations)
                except FactualRejection as exc:
                    errors.append({'semantic_rejection':True,'target_claim':quoted_reject,'error':str(exc)})
                    review['target_rejected'] = review['target_rejected'] or quoted_reject
                except Exception as exc:
                    errors.append({'semantic_rejection':False,'target_claim':False,'error':type(exc).__name__+': '+str(exc)})
                    review['technical_error'] = True
                review.update(accepted=not unsupported and not errors, inventory=inventory.model_dump(), validation_errors=errors, usage_complete=True)
            except Exception as exc:
                review.update(accepted=False, technical_error=True, error=type(exc).__name__+': '+str(exc))
            row['reviews'].append(review)
        row['accepted'] = all(r['accepted'] for r in row['reviews'])
        row['target_defect_gate_passed'] = not any(r['technical_error'] for r in row['reviews']) and ((row['accepted'] and any(r['covered'] for r in row['reviews'])) if case['expected_accept'] else any(r['target_rejected'] for r in row['reviews']))
        results.append(row)
        complete = len(results)==len(cases)
        write_json(out/'factual-probes/result.json', {'cases':results,'complete':complete,'passed':complete and all(r['target_defect_gate_passed'] for r in results),'schema_failure_is_not_semantic_detection':True,'diagnostic_only':True,'causal_scope':'Every substantive response unless the fixture explicitly scopes a single response; every request excludes future messages. Scope success never approves a whole historical trace.'})

asyncio.run(main())
