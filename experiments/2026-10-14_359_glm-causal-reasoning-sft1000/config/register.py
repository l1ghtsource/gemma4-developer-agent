import hashlib,json,os,shutil,subprocess
from datetime import UTC,datetime
from pathlib import Path

BASE=Path('/data/projects/ryzhichkin/gemma4-developer-agent')
DIAG=BASE/'.runtime/diagnostics/teacher-factory/20261013/reasoning-restart'
GATE=DIAG/'capability-v14'
PACKAGE=DIAG/'full1000-package-v1'
ROOT=BASE/'data/trajectories/glm-w4-causal-reasoning-1000-v1'
PARENT=BASE/'experiments/2026-10-12_358_glm-restore76-sft1000'


def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')

def main():
 gate=json.loads((GATE/'gate-result.json').read_text())
 assert gate['passed'] and gate['status']=='complete' and gate['accepted']>=2
 assert not Path(f"/proc/{gate['pid']}/cmdline").exists(),'Prior controller must finish first'
 audit=json.loads((GATE/'collection/sft-audit.json').read_text())
 assert audit['complete'] and audit['accepted']==gate['accepted']
 assert json.loads((GATE/'critic-probes/result.json').read_text())['passed']
 ids=json.loads((PACKAGE/'splits/task_ids.json').read_text())
 assert ids==json.loads((PARENT/'splits/task_ids.json').read_text()) and len(ids)==1000
 assert not list(ROOT.glob('artifacts/*/result.json'))
 # Candidate worker bytes and policies must match actual technical capability.
 for folder in ['source','official-sdk','policy']:
  for file in (GATE/folder).rglob('*'):
   if file.is_file() and file.suffix!='.pyc' and '__pycache__' not in file.parts:
    assert sha(file)==sha(PACKAGE/'config'/folder/file.relative_to(GATE/folder)),str(file)
 number=max(int(path.name.split('_')[1]) for path in (BASE/'experiments').glob('20*_*') if path.is_dir() and path.name.split('_')[1].isdigit())+1
 exp=BASE/'experiments'/f"{datetime.now(UTC):%Y-%m-%d}_{number:03d}_glm-causal-reasoning-sft1000"
 assert number>=359
 assert not exp.exists()
 shutil.move(PACKAGE,exp)
 (exp/'artifacts').mkdir()
 cfg=exp/'config';source=cfg/'source'
 shutil.copy2(Path(__file__),cfg/'register.py')
 shutil.copy2(DIAG/'prepare-full1000-v14.py',cfg/'prepare.py')
 shutil.copy2(PARENT/'config/environment-availability.json',cfg/'environment-availability.json')
 shutil.copy2(GATE/'gate-result.json',exp/'artifacts/reasoning-capability.json')
 shutil.copy2(GATE/'registration.json',exp/'artifacts/reasoning-capability-registration.json')
 shutil.copy2(GATE/'controller-registration.json',exp/'artifacts/reasoning-capability-controller-registration.json')
 shutil.copy2(GATE/'copied-inputs.json',exp/'artifacts/reasoning-capability-copied-inputs.json')
 shutil.copy2(GATE/'critic-probes/result.json',exp/'artifacts/reasoning-critic-probes.json')
 shutil.copy2(GATE/'critic-probes/registration.json',exp/'artifacts/reasoning-critic-registration.json')

 runtime=cfg/'runtime';runtime.mkdir()
 shutil.copy2(BASE/'.runtime/docker-v7/registration.json',runtime/'native-docker.json')
 command=Path('/proc/650294/cmdline').read_bytes().decode().split(chr(0))
 environment=dict(line.split('=',1) for line in Path('/proc/650294/environ').read_bytes().decode().split(chr(0)) if '=' in line)
 assert environment['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
 save(runtime/'server.json',{'pid':650294,'argv':command,'gpus':[4,5,6,7],'max_model_len':131072,'tp':4,'port':9590,'selected_environment':{key:environment[key] for key in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'] if key in environment}})
 env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1','LITELLM_LOCAL_MODEL_COST_MAP':'True','PYTHONPATH':':'.join([str(BASE/'.runtime/teacher-deps'),str(cfg/'official-sdk'),str(source/'src'),str(source)])}
 version_text=subprocess.check_output([str(BASE/'.venv-eval/bin/python'),'-c','import json,sys,importlib.metadata as m;import gemma4_agent.trajectories.causal_reasoning as r;import google.adk,litellm;print(json.dumps({"python":sys.version,"reasoning_module":r.__file__,"google_adk_module":google.adk.__file__,"litellm_module":litellm.__file__,"versions":{n:m.version(n) for n in ["google-adk","litellm","transformers","httpx","pydantic","unidiff"]}}))'],cwd=source,env=env,text=True)
 versions=json.loads(version_text);assert versions['python'].startswith('3.12')
 assert versions['reasoning_module']==str(source/'src/gemma4_agent/trajectories/causal_reasoning.py')
 save(runtime/'execution-versions.json',versions)
 parent=json.loads((PARENT/'run.json').read_text());collection=json.loads((ROOT/'config.json').read_text());manifest=json.loads((ROOT/'manifest.json').read_text())
 save(exp/'artifacts/cohort-summary.json',{'planned':1000,'families':manifest['n_families'],'exact_parent_order_issues_patches_environments':True,'fresh_all_stages':True,'parent_or_fixture_outcomes_reused':False,'reasoning_targets':True,'annotation_scope':'Causal public-prefix reconstruction, not verbatim private teacher thoughts','automatic_record_selection':True})
 hashes={str(file.relative_to(exp)):sha(file) for folder in [cfg,exp/'splits',exp/'artifacts'] for file in folder.rglob('*') if file.is_file() and '__pycache__' not in file.parts and file.suffix!='.pyc' and not file.name.startswith('._')}
 commit=DIAG/'code-commit-v14.txt';assert commit.exists()
 run=parent|{
  'exp_id':exp.name,'parent_exp':PARENT.name,'hypothesis':'Generate automatically verified SWE reasoning-and-action SFT at scale, retaining useful causal reasoning without privileged/future factual targets.',
  'single_change':'Bundledv7 system revision: retain original broad eligibility/reference-aware real teacher; select and freshly replay dependency-closed actions; write substantive prefix-only reasoning with deterministic public-fragment IDs, exhaustive sentence-level claim derivations and bounded local criticism/repair; require actual Gemma reasoning loss plus two semantic/native audits. All1000 IDs/order and native environment identities remain unchanged. Shared storage/controller are infrastructure substitutions, not solver mechanisms.',
  'effective_config':collection,'cohort_root':str(ROOT),'dataset_sha256':sha(ROOT/'tasks.jsonl'),'split_manifest_sha256':sha(ROOT/'manifest.json'),'health_manifest_sha256':sha(ROOT/'manifest.json'),
  'task_ids_sha256':sha(exp/'splits/task_ids.json'),'candidate_sha256':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),'input_hashes':hashes,
  'cohort_input_hashes':{name:sha(ROOT/name) for name in ['manifest.json','config.json','tasks.jsonl','evaluator/tasks.jsonl']},
  'git_commit':commit.read_text().strip(),'git_commit_scope':'Pushed maintained implementation; actual worker executes this pinned capability-tested source. Documentation-only later edits may differ.',
  'dirty_diff_sha256':None,'teacher_information_contract':parent['teacher_information_contract']|{'reasoning_targets':True,'student_reasoning_source':'Original issue and preceding fresh results/arguments only; teacher/private CoT stays outside student context'},
  'search_budget':parent['search_budget']|{'reasoning_attempts_per_note':3,'reasoning_response_tokens':collection['reasoning_output_tokens'],'reasoning_characters_per_action':collection['reasoning_step_characters'],'reasoning_review_tokens':collection['reasoning_review_tokens'],'reasoning_reviewer_effort':collection['reasoning_reviewer_effort'],'reasoning_critic_format_attempts':collection['reasoning_review_format_attempts'],'reasoning_critic_format_tokens':collection['reasoning_review_format_tokens']},
  'selection_rule':'Report all1000 terminal outcomes, first/any yields and every provider cost including unknown requests. Automatically approve only real fresh replay with useful prefix-grounded reasoning, exact action/observation lineage, double independent original/replay native verification, two whole-trace semantic passes, local prefix criticism and actual Gemma limits/target masks. No manual selection, no fixture outcome reuse, no blind teacher/Gemma quality claim.',
  'compatibility_gate':{'path':'artifacts/reasoning-capability.json','planned':3,'accepted':gate['accepted'],'passed':True,'actual_critic_probes':10,'scope_negative_rejected_before_compression':True,'fixture_teacher_attempts':1,'research_teacher_attempts':3,'teacher_and_judgments':'Two within-scope positives and one forbidden-original negative; fresh judging for all three, pinnedv4 originals for ssort/Django and a pinnedv11 termcolor original; fresh original/replay native verification, compression, reasoning and independent audit on positives; negative rejects before compression; ten actual positive/negative prefix probes include AST-index and API-dependency counterexamples. No outcomes reused in research.','purpose':'Actual mechanism compatibility, not research yield'},
  'runtime_operations':parent['runtime_operations']|{'archive_materialization':'Pin shared archive references; restore exact original bytes during use and verify original SHA256/native image identity. No eager full1000 archive restoration.','controller':'src/gemma4_agent/trajectories/campaign.py owns one frozen eight-worker pool, repeated final audit/report and owned server shutdown'},
  'research_context':[{'path':name,'sha256':sha(source/name),'purpose':'Actually consulted workflow/lineage contract; not solver context'} for name in ['skills/gemma4-developer-agent/SKILL.md','skills/gemma4-developer-agent/mining.md','skills/gemma4-developer-agent/experiments.md','skills/gemma4-developer-agent/validation.md','about_task/gpt_research/deep-research-report.md','src/gemma4_agent/trajectories/README.md']],
  'solver_artifacts_reason':'Offline reasoning-and-action SFT generation; no Gemma evaluation/training, publication or submission.',
  'registered_at_utc':datetime.now(UTC).isoformat(),
 }
 # Parent historical availability points to the immutable original source release.
 run['source_availability']=parent['source_availability']|{'record':'config/environment-availability.json','parent_exp':PARENT.name,'selection_repeated':False}
 save(exp/'run.json',run)
 save(exp/'registrations/initial.json',{'schema':'immutable_reasoning_sft1000_registration_v1','run_sha256':sha(exp/'run.json'),'registered_at_utc':run['registered_at_utc'],'inference_started':False})
 save(exp/'metrics.json',{'schema_version':'experiment_v2','exp_id':exp.name,'status':'planned','incomplete':True,'planned':1000,'completed':0,'accepted':None,'decision':'pending','derived':None,'reasoning_targets':True})
 (exp/'per_item.jsonl').write_text('')
 (exp/'experiment.md').write_text('''# Automatic causal reasoning and action SFT on1000 native tasks

Version7 restores substantive reasoning before every action and a factual final answer. This is a bundled factory revision, not an isolated causal quality comparison. The prior358 action-only run stopped at977/1000 with643 producer acceptances and no final independent audit; all historical evidence remains unchanged.

Exactly the same1000 task IDs/source order,591 owner families, issues, production patches, snapshots and native environment identities are retained. Every research judgment, reference-aware teacher solve, compression, fresh replay and model review is new. Capability diagnostics declared two within-scope positives and one outside-scope original negative. Ssort/Django reused pinnedv4 originals/judgments; termcolor used a fresh teacher with a pinned parent eligibility judgment. Positive compression, reasoning, replay and native verification are freshly executed; the invalid original is rejected before compression; copied provider calls are counted separately from fresh diagnostic cost; ten critic probes include actual good prefixes and planted future/value/API errors. No diagnostic outcome enters this research collection.

The teacher retains its complete private reasoning, real observations, patch and provider cost. The compressor selects exact original action indices with causal dependencies and obtains observations by clean-base execution. A separate GLM writer receives only the original issue, preceding actual results/arguments and the pending action. It writes concise evidence/hypothesis-to-decision reasoning and selects public fragment IDs; the executor copies exact evidence bytes. Its words are causal public-prefix reconstruction, not verbatim privileged teacher CoT. Every note has bounded automatic prefix criticism/local repair; two complete semantic views and two independent native verifications of both original/replay still gate acceptance. There is no manual record selection.

GLM-5.3-Flash TP4 uses only GPUs4–7,131072 context and8 workers. Teacher budgets remain3600s/400 tools/300 turns with16384 response tokens and actual64K compaction retaining8 events/8192 summary cap. Up to3 teachers and4 compression attempts are retained, plus3 local note revisions with2048 writer response allocation,700 characters per action and8192/high reasoning-prefix criticism. Teacher guidance requires public observation of exact intermediate values/API dependencies before factual assertions. Gemma32768 context/sequence and8192 generated tokens include reasoning, tool arguments and final text;60 tools,60 turns,60s command and360 fittedL4 seconds remain separate checks. Actual serialized reasoning receives loss; all real observations are masked. Preserve7200s reserve for12h/120tasks. H200/replay timing does not certify L4 deployment.

The pinned shared-storage adapter preserves native image bytes/identity. One immutable controller owns workers, retains interruptions/unknown cost, evicts only completed owned-daemon aliases not shared with pending tasks, repeats the final independent audit/report, then stops only its inference server. Report all1000 outcomes, first/any attempt yields and complete/unknown costs. Automatic reviewers remain fallible; this measures factory yield and provenance, not trained Gemma solve quality. No training, publication or submission. Results pending.
''')
 index=BASE/'experiments/README.md'
 with index.open('a') as stream:stream.write(f"| [{exp.name}]({exp.name}/experiment.md) | Exact358 fixed1000 IDs,591 families; fresh all stages | — | Prefix-grounded reasoning with executable evidence anchors; actual target masks and automatic native/semantic audits | planned1000; reasoning targets restored |\n")
 save(DIAG/'registered-full1000.json',{'experiment':str(exp),'root':str(ROOT),'run_sha256':sha(exp/'run.json'),'registered_at_utc':run['registered_at_utc'],'planned':1000,'inference_started':False})
 print((DIAG/'registered-full1000.json').read_text())


if __name__=='__main__':main()
