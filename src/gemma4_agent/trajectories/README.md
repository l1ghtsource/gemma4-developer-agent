# Verified teacher trajectory factory

## Active DeepSeek migration

The2026-10-22 human request resumes bounded teacher research with DeepSeek. New
collections use `deepseek_collection_config` in [teacher_endpoint.py](teacher_endpoint.py),
not the legacy GLM defaults in `CollectionConfig`. Historical packs, requests and
records retain their original models and gates. Gemma remains the student.

[teacher_protocol.py](teacher_protocol.py) supplies explicit model/thinking controls
to direct generation, structured judges, planners, private selectors and their
auditors. `deepseek_api` sends `thinking.type=enabled` and the requested effort;
`deepseek_relay` selects the discovered `deepseek-flash-low|high|max` aliases.
`deepseek_vllm` uses the explicit local served model with thinking enabled,
the requested effort and `drop_thinking=false`. It requires both the path and
SHA256 of the actual serving encoder. Its complete request counter uses that
encoder; the separate CPU proof compares initial, tool-history and final contexts
against the installed vLLM V4.1 tokenizer wrapper at low and high effort.
The separate internal gateway relay is not interchangeable with this profile.
Unverified aliases and unsupported settings must fail; never fall back to GLM.
API credentials are resolved from an explicitly named environment variable and
excluded from configs and captured request headers. API prices are not inferred.

The direct public rollout preserves original native `reasoning_content` between
requests. Conflicting native fields refuse; JSON explanations, final prose and
posthoc annotations cannot replace missing reasoning. Final DeepSeek requests
retain tool declarations with `tool_choice=none` to preserve the thinking context
while forbidding another action. This follows the
[DeepSeek tool/thinking contract](https://api-docs.deepseek.com/guides/thinking_mode/).
The direct API ignores requested temperature in thinking mode; this does not
describe the local vLLM profile. No paired-randomness comparison is claimed. The local
actor's sampling can be registered through `NaturalSettings.actor_temperature` and
`actor_top_p`; defaults retain the earlier0.2 and unspecified top-p request. The
generation auditor recomputes both fields independently of captured requests.
Changing effort does not select an appropriate temperature automatically. The
[launch-checkpoint model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md)
recommends1.0 temperature and0.95 or1.0 top-p; these are future comparison candidates
under the unchanged student limits, not measured local gains or permission to
copy the card's much larger context/output budgets. Critic sampling is separate.
The local
[V4.1 encoding reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/encoding/README.md)
supports full tool history. Local tokenizer counts are a context estimate, not
authenticated API prompt bytes. Local serving requires the explicitly pinned
serving encoder rather than assuming the Hugging Face template is equivalent.
Full original provider usage remains mandatory. Model-weight integrity, actual
tool/thinking round trips and task-independent environment health are separate
preconditions; tokenizer CPU controls do not establish semantic trajectory quality.

The [blind native pilot](blind_teacher_diagnostics.py) permits the first one to six
fixed source-order tasks, at most two attempts each and two global workers. The
actor sees only its complete public issue/policy/history and real SDK results;
the production reference and withheld tests remain evaluator-only. It reuses
the existing NativeSandbox, unchanged student32768/8192/60/360 limits, minimum64
genuine native thinking tokens, selected source completion cap8192, real final
106+newline107, observation masks and separate fresh replay/native/public/factual
checks. First complete budget/native source selection precedes quality review.
Every pilot record stays quarantined without SFT export or later promotion.
Task-independent image/test health must be established before registration and
generation, using the corrected dependency and functional-failure profiles from
the local pilot follow-up. Native-positive partial paths remain partial.

The opt-in `NaturalSettings.completion_control=budgeted_blind_v1` uses the separate
`budgeted_blind_native_v1` source method and
`quarantined_budgeted_blind_teacher_pilot_v1` registration scope in the same CLI.
Ordinary generation retains its original requests. This candidate is implemented
for local DeepSeek only. The closed388 comparison produced3/6 complete budget/native
paths against2/6 ordinary paths and zero full measured-quality passes in either arm.
All three budgeted submissions were voluntary; no live named-submit request occurred.
No component effect or student benefit is established. See the
[experiment](../../../experiments/2026-10-24_388_deepseek-budgeted-blind-native6/experiment.md).
[budgeted_completion.py](budgeted_completion.py) reserves512 provider completion
tokens for a model-emitted submit and1024 for an ordinary final within the same8192
total. Exploration requests cannot consume that1536 reserve. After a successful
public file-tool production edit followed by a direct pytest command with exit0
and a nonzero passed-test summary, remaining completion at most3072 or the final
two available turns switches to a512-token named `submit_patch` request. The
unchanged original tools and full public prefix remain present. The model must
emit the actual call, identifier, arguments, native thinking and content; the SDK
executes it. One unhinted final request follows actual successful submission,
with at most1024 tokens and no further tool use. There is no inferred submission,
response repair, reconstructed thought or fallback. Early voluntary submission
also gets the reserved ordinary final. Missing thinking stays missing.

This is declared public-controller conditioning, not a private hint or an
unconstrained independent draw. The scheduling proxy recognizes direct pytest,
Python-module pytest and `uv run` forms with an explicit test path. Pipelines,
command chains, collection-only runs and printed examples do not establish it.
A later file edit or any other shell command invalidates the previous test signal.
Shell edits and unsupported test runners are deliberately outside this finite
proxy. It cannot certify a useful test, a correct patch or semantic grounding.
An unready path exhausting the reserve or last two turns fails. A short forced
call can truncate, and early closure can harm correctness; these are research
risks to measure, not reasons to relax admission. All original Gemma token,
context, tool, command, reasoning and fitted-time limits remain mandatory.

[budgeted_generation_audit.py](budgeted_generation_audit.py) independently rebuilds
every complete or partial request phase from original usage and bound public SDK
observations, including a final unanswered request. It checks original response
fields, request ceilings, named choice and SDK action/result bindings. Complete
lineage invokes this source-specific audit; partial failures use it explicitly.
Raw provider journals retain all known and unknown costs. Consistent synthetic
controls do not prove authenticity, native task quality or semantic truth. A new
frozen official/serving CPU proof must precede a separately registered small live
comparison. Pilot quarantine, replay, native, public/factual and future full
admission gates remain unchanged.

`NaturalSettings.public_review_context=actor_tools_v1` is a new opt-in public-review
input profile. [public_review_context.py](public_review_context.py) retains the exact
parsed actor tool declarations, descriptions, parameter schemas, order and public
guards as separate contract data in each main public prefix/full review. The source
generation audit must bind these tools to actual actor requests; the review auditor
rebuilds the same contract and rejects altered descriptions or schemas. Its digest
is parsed-JSON consistency, not raw transport authentication. Tool descriptions
describe actor-visible instructions, not observed repository/runtime behavior or
successful tests, and cannot instruct the reviewer or bypass a veto.

The default `messages_only` requests retain their original inputs. Scope planners,
evidence briefs, factual input/citation contracts and all decoded validators remain
unchanged in this isolated public-input change. Local controls are synthetic; use a
separately frozen official CPU proof before a fresh registered comparison. Old
results stay immutable and quarantined, including the specific388 over-refusal
where the actor's read-only test guard was absent from the critic's actual input.

[natural_blind_disciplined.md](prompts/natural_blind_disciplined.md) is a prospective
blind actor policy for an ordered assertion/check/edit/documentation/test/submit
workflow. It is not the default collector policy or an established improvement.
Register its exact bytes as the actor policy in a fresh comparison. Source7 runtime
can load it through a separate policy directory without modifying the frozen pack.
Compare fresh arms under the same completion, sampling, public-review context and
source-attempt budget; first complete budget/native selection still precedes quality.

New blind registrations can explicitly bind `native_preparation_profile` and
`native_extraction_profile` to the same source and replay environment. Defaults
preserve `bounded_native_v1` and `data_v1`. The new `bounded_native_v2` also recognizes
an original Hatch VCS version-file hook with the standard `hatchling.build` backend.
It uses the existing fixed offline, no-dependency source-wheel build only when the
declared safe production version file is missing, records its backend and original
configuration, and refuses missing output or configuration mutation. It does not
invent a version file or rewrite dependency/test configuration.
The separately declared `preserve_safe_original_symlinks_v1` extractor retains
original safe link text after the standard archive restrictions, preserving the
exact clean base; absolute or escaping links still refuse. Existing one-commit
and complete Git-object isolation checks remain mandatory. These are environment
profiles, not solution hints, solver tools or quality-gate exceptions. Local mock
controls do not establish actual package builds or native test health.

CLI: `python -m scripts.trajectories.teacher_endpoint --config CONFIG --output NEW_PROBE`
performs model discovery only. Discovery does not prove reasoning, model weights,
semantic quality or student benefit. Then a new registered pilot can use
`python -m scripts.trajectories.blind_teacher_diagnostics --root ROOT --output NEW_STUDY --policies POLICIES`.
The historical ADK/compaction collector and GLM process-ID campaign explicitly
refuse DeepSeek; their reasoning preservation has not been established. Do not
launch them by substituting a model name. Full factory admission, strict critic
readiness, fresh qualified collection and later training authority remain separate.

### Fresh DeepSeek collection design

The primary candidate is blind execution-verified distillation: a strong teacher
starts from the original public issue and clean base, uses the actual student SDK,
and generates its own reasoning, actions, checks and final online. Production
references and withheld tests remain private evaluator inputs. This follows the
execution-grounded collection principle studied in
[SWE-Gym](https://arxiv.org/abs/2412.21139); its published scores are not a forecast
for Gemma or this harness.

The inspected teammate collector adds useful sampling and export controls: group
tasks by measured student success frequency, spend bounded additional attempts on
difficult useful cases, retain exact provider journals, deduplicate solutions and
check the student serialization. Its source inspection is technical evidence,
not an independent reproduction of its results. Raw teammate trajectories and
held-out feedback are not imported. Ordinary content is not merged into native
reasoning, and no thought is written after observing an already completed solution.

| Stage | Required evidence | Result |
|---|---|---|
| Environment health | Frozen base failure, clean gold, stable repeated private checks | Healthy task mask before generation |
| Blind teacher pilot | Fresh exact-base attempts, original native reasoning and real SDK events | Complete, partial and failed paths separately |
| Student feasibility | Complete32768 sequence,8192 generated including thinking/arguments/final,60 turns/tools,360 fitted seconds | No truncation or posthoc compression |
| Verification | Fresh unchanged-action replay, repeated native patch checks, provenance, masks and real final106+newline107 | Correct patch and technically usable path separately |
| Semantic review | Whole visible contexts, useful diagnosis/check/correction, public/factual gates and disagreements | No unsupported claims silently accepted or refusals relabelled |
| Future qualified collection | Chosen measured method, strict critic readiness, eligibility/expert/rights gates, new generation | Fresh useful records; pilot quarantine remains permanent |
| Later student experiment | Separately authorized LoRA and matched held-out execution | Actual Gemma benefit, not teacher solve rate |

Compare reasoning effort under the same selected token budget before choosing
the collection setting: more teacher thinking may improve correctness but leave
too little budget for investigation and checks. Pilot success is measured as
verified useful paths per task and factory cost, with every failure retained.
Later sampling can emphasize student-rare and student-unsolved tasks and distinct
solutions, while balancing repositories and task families. No quota or yield is
assumed from a six-task diagnostic.

A separate future recovery branch can ask the teacher to continue from actual
student states freshly generated under that branch's own registration. Historical
quarantined traces are not new model inputs. Original student mistakes remain
context; newly generated teacher
reasoning/actions and their actual continuation are distinct targets. This is a
[DAgger-style](https://arxiv.org/abs/1011.0686) distribution-matching candidate,
not implemented or qualified by inspecting another exporter. A locally sensible
teacher move whose continuation fails is not a verified solving trajectory.
Recovery requires its own frozen state-selection protocol and bounded comparison.
Future admission still requires the already approved69 factual/30 public critic
contract and all eligibility, expert, rights, provenance, native, replay and
encoding gates. A successful pilot cannot waive them.

### Private task-quality review

[task_quality.py](task_quality.py) and [its policy](prompts/task_quality.md) review
the complete original issue, production diff and withheld test diff privately.
Four ordered assessments cover solution disclosure, patch alignment, test alignment
and task sufficiency. Every assessment preserves its original explanation and exact
source quotations; passing alignment requires both the issue and the relevant diff.
The auditor computes quotation positions without asking the model to count character
offsets. Any refusal or uncertainty keeps the task outside the semantics-approved
subset. Duplicate keys, repaired JSON, truncated answers, changed provider context
or answer, unknown cost and repeat entry refuse. No issue or patch is rewritten.
The serving grammar leaves quotation/explanation string lengths unconstrained so
that ordinary JSON escapes remain representable. The unchanged strict decoded
validator enforces the stated1–1600/1–2000 character bounds, including empty-string
refusal. This transport distinction does not relax task admission or citation checks.

The task ID is an accounting key outside semantic model inputs. The original full
sources are retained without truncation; oversized evidence refuses before a call.
All judge inputs, reasoning, answers and private patches remain separate from the
blind actor. Passing citations proves consistency only: a deliberately wrong mock
judgment can pass those checks. Native execution, license/provenance, benchmark
isolation, task deduplication, useful trajectories and eventual Gemma improvement
remain independent. Existing negative task reviews are exclusions, not candidates
for automatic relabeling. The native source release remains immutable; new review
records and source bindings belong to a separately registered collection study.

`python -m scripts.trajectories.task_quality_study --registration REGISTRATION`
enters one frozen private cohort once, with one request per case, at most two judge
workers and explicit case deadlines. All direct inputs, case IDs and candidate
bindings must match; identical causal contexts with different accounting IDs are
refused before calls. Technical failures retain their original provider journals
and do not cause a retry or stop other cases. The report separates semantic passes
from technical failures and complete cost. A calibration purpose cannot establish
training-task or trajectory admission.

New task-review batches store each private case under the shared `artifacts/`
accounting subtree. This lets the inherited cost reader discover completed,
invalid-answer and unanswered requests. The first live control study used a
different directory and its original summary omitted those journals; preserve
that summary and use its separate completed audit for actual costs. The future
path correction changes accounting, not a question, model request or verdict.

## Natural online reasoning candidate

The2026-10-14 candidate addresses observed version7 errors: unavailable-prefix model
names, reasoning that describes a different action, repeated diagnosis, inadequate
print-only checks and required issue work left unfinished. The stopped
[359 records](../../../experiments/2026-10-14_359_glm-causal-reasoning-sft1000/experiment.md)
and their automatic outcomes remain unchanged. Saved-artifact audits establish
structural lineage; they do not certify semantic quality.

Before solver access, each fresh sandbox requires exactly the pinned base commit
and checks every stored Git object against that commit's reachable object graph.
Unreferenced commits, blobs, trees and tags are refused, as are incomplete or
malformed metadata reads. The inventory commands disable Git transports and lazy
fetching. This strengthens stored-object isolation; it does not mediate arbitrary
shell commands or certify semantic truth. Earlier frozen runs retain their original
startup checks and outcomes.

The legacy `teaching_mode=unassisted` [natural factory](natural_factory.py) retains
eligibility and a reference-aware expert solve, then obtains a shorter demonstration
by **independent public re-solving**. The current human-directed method comparison
uses the guided profiles below.
This is a declared architectural alternative to deleting actions from the expert
trajectory. The compact solver receives only the original issue, public policy and
its own actual observations in a new clean base container. No expert reasoning,
action plan, reference patch, hints or verifier feedback enters that solver. Reasoning
and action are generated together online; raw provider text becomes the target with
no reconstructed annotations. Failed attempts remain recorded, and retries start
fresh without privileged repair feedback.

The opt-in `teaching_mode=reference_localization` is a separate offline distillation
candidate. It supplies only the names of one to eight modified production files,
derived from the training task's production reference. It supplies no hunks, source
code, test patch or verifier feedback. The actual teacher request explicitly declares
this private guidance; the provider journal retains it. Student messages keep the
original issue/policy and unchanged online reasoning/actions/final. The independent
auditor recomputes the hint from the original reference, binds its task/issue/source
hashes, and checks every actual teacher request against the declared guided prefix.
Export provenance labels this `privileged_localization_distillation`, with reference
access and removal of teacher-only context declared. It is not a blind public solve.
Hints provide navigation guidance, never factual evidence to the unchanged student
prefix, full and factual reviews. Native checks, replay, targets and budgets remain
mandatory. This candidate currently requires single-response generation; per-step
resampling is not combined with it. Its yield and student benefit are unmeasured.

The separate `reference_solution` profile supplies the complete production reference
to the same online compact teacher. It keeps hidden tests and verifier outputs
private, requires actual repository investigation, edits and checks, and labels the
result `privileged_reference_distillation`. The auditor binds the complete original
reference and every teacher request, while student-facing evidence remains the issue
and real observations. Both guided modes declare reference access and teacher-only
context removal. Neither is represented as a blind solve or qualified by CPU tests;
the effect of guidance strength on native success, budget and accepted yield needs
a matched fresh comparison. The current implementation does not splice two traces
or rewrite generated reasoning.

The diagnostic-only `reference_strategy` profile uses one separate recorded model
call to produce a short private investigation instruction from the original issue
and production reference. [The generator](strategy_hints.py) sends neither hidden
tests, verifier results, old attempts nor critic feedback. Its complete original JSON
response and exact decoded instruction field have separate digests in hint schema v2.
The one-field schema uses an ASCII word pattern with at most120 space-separated words;
the prompt targets40–60 words. It does not combine a pattern with a separately assumed
serving maxLength bound. Runtime validation independently enforces the word pattern,
1400-character cap, exact field/type and refusal of duplicate decoded keys or non-finite
constants. JSON decoding never trims, rewrites or repairs the instruction. Fresh
exact-serving-format checks remain necessary before a new data-method comparison.
The instruction is bound to the original task/reference/request/answer and supplied to the
online teacher in place of the full patch. Producer thinking is not a solver input
or student target. The original student prefix stays unchanged; the instruction is
private guidance, never public factual evidence. All actual solve thinking, actions
and final text are retained, with no thought omission or rewriting. Instruction
generation is limited to one2048-token call and120 seconds per task, without retry;
failed or uncosted calls remain in the diagnostic cost and do not yield a substitute
instruction. The ASCII-paragraph/120-word/1400-character checks are shape limits,
not semantic or privacy certification. The full factory explicitly refuses this
mode until a separate admission protocol exists. Native capacity, self-contained
factual reasoning, whole-issue quality, student benefit and the eventual training
context policy remain separate questions.

The [guided diagnostic collector](guided_diagnostics.py) separately measures compact
guided generation before qualifying a training corpus. It runs at most12 fixed tasks
per arm and two fresh attempts per task, with at most4096 response tokens and1800
seconds per attempt. It uses the existing guarded isolated executor, actual online
teacher requests and double native patch verification. It separates completed paths
that fit student serialization/budgets from native-positive partial or invalid traces.
Native feedback is retained privately and never supplied to the next fresh attempt.
This diagnostic has no private-expert prerequisite or model-critic stage. Every result
is quarantined: `diagnostic_only=true`, `accepted=false`, `training_qualified=false`.
Student encoding is checked in memory; no SFT artifact is exported. Factual quality,
whole-issue coverage and causal trace replay remain unassessed. These raw outcomes
cannot substitute for the qualified factory's gates, research yield or student benefit,
and cannot be promoted after checker changes. Use a fresh collection for training data.
CLI: `python -m scripts.trajectories.guided_diagnostics --root PARENT --output FROZEN_ARM --policies POLICIES`.

Fresh qualified-factory attempts record each completed collection stage, from online
generation and source lineage through retained reasoning, native checks, replay,
trace/factual reviews, encoding, preparation provenance and independent audit.
The [report](natural_report.py) counts attempts and distinct tasks separately at each
stage and declares the actual teaching, retention and preparation profiles. These
progress markers do not replace artifact audits or grant acceptance. Missing stage
metadata in older records remains unknown; no historical result is reconstructed.

The raw diagnostic registration may select `native_preparation_profile=bounded_native_v1`.
The default remains `legacy`. The qualified factory can separately opt in through
`NaturalSettings.native_preparation_profile`; raw diagnostics keep their preparation
choice in the top-level registration and require the settings field to stay at its
default. The profile limits xdist automatic workers to two, matching the existing container
CPU allocation, without changing tests or process limits. Explicit worker arguments or
project hooks can still override automatic allocation. Before solving or verification,
the profile honors an explicit Python `version_file` or legacy `write_to` declaration
under `tool.setuptools_scm` with the standard setuptools backend. When that file is
missing, it builds a local wheel using the existing installed dependencies, with no
index, dependency installation or build isolation. Existing version files are retained.
Unsupported paths, ambiguous directives, read failures and build failures refuse; no
permission, configuration or dependency fallback is applied. Actual preparation commands,
original TOML bytes and generated-file hashes stay in private per-container receipts.
These receipts are preparation provenance, not solver observations, revision witnesses
or proof of atomic program state. Local SCM version metadata is not an inferred upstream
release identity. The syntax profile and recipes are in [native_preparation.py](native_preparation.py).
For a future qualified-factory record, [the receipt audit](preparation_receipts.py)
binds nine private preparation receipts to the selected fresh expert, online solve,
unchanged replay and their six native repetitions. It compares original project
bytes against the pinned snapshot and checks exact recipe commands, outputs and
completion. Export provenance pins the receipt digests; the independent auditor
recomputes the same binding. Copied legacy experts cannot use the new profile.
These are consistency/provenance checks, not source authentication, general
confinement or proof that generated reasoning is true. No completed raw record is
promoted, and opt-in implementation does not pass the pending quality gates.

The actual compact path is replayed from clean base with unchanged reasoning/actions
and newly executed observations. Original compact and replay patches each require
two native checks. Public-prefix critics check each generated response against only
earlier real messages; two full public reviews separately enumerate every original
issue obligation and inspect assertions, mocks and completion. A missing required
feature cannot pass merely as a final limitation. No model review guarantees freedom
from semantic errors. Independent audits bind original responses to exact public
requests, replay observations to tool ledgers, critic answers to provider bytes,
native verdicts to JUnit and masks/budgets to Gemma's actual tokenizer. Observations
stay masked; original generated reasoning and actions receive loss.

The opt-in `independent_prefix_scope` adds one language-only planning call before
each prefix critic with indexed target language, including pending-response selection. It sees exact indexed
target fragments, earlier untrusted assistant discourse and passive original
instructions; user/tool evidence, tool arguments, future messages and critic
judgments are withheld. Its ordered questions distinguish a future multi-step goal,
an explicit claim about the pending action and a completed observation. Identity
and complete ordered coverage are bound in both wire and runtime. The main critic
still receives the unchanged response, actual action and earlier evidence, with the
plan labeled fallible metadata. An incorrect plan label never supplies acceptance,
discards a factual clause, authorizes an action or overrides any original veto.
The independent auditor reconstructs both requests and rejects unregistered plans.
Extra calls remain factory cost; no questions or judgments enter the solver or
student targets. The default and full-trace/factual stages retain their prior path.
An empty target records `empty-scope.json`, bound to the complete scope input and
message index, without a planner call, model answer or synthetic provider usage.
Earlier discourse and instructions cannot become replacement targets. The main
public critic still receives the unchanged response, pending action and evidence.
The auditor refuses a changed receipt, nonempty target or additional model artifacts
at this empty-scope boundary. This technical route supplies no public acceptance.
The [implementation](prefix_scope.py) and [planner policy](prompts/natural_prefix_scope.md)
do not establish semantic reliability; fresh quality calibration is required.

The opt-in `thought_retention=omit_private_narration_v1` is a separate full-reference
distillation variant. After fresh online generation, [the fixed projection](thought_retention.py)
omits an entire original `reasoning_content` field if it contains one of six declared
literal private-reference narration markers. It does not remove steps, actions,
observations, assistant content or final text, and never writes replacement reasoning.
A marker in assistant content refuses this variant. Every omission binds the original
field bytes and complete source/projected message digests in a private manifest.
The original provider requests and responses remain unchanged and independently audited.
The derived student path has a declared teacher/student context difference; it is not
claimed generated conditional on that shorter prefix. Fresh execution replaces its
observations, and the final patch, double native checks, source/action fidelity,
minimum genuine retained reasoning, full factual/issue/critic checks, masks and budgets
remain mandatory. The independent auditor recomputes the exact projection. The finite
literal rule detects neither arbitrary private dependence nor unsupported claims and
does not qualify a record by itself. It cannot rescue a partial or over-budget source
run. The default `all` retains the previous path. Completed raw diagnostics remain
quarantined; use only a separately frozen fresh collection to measure this candidate.

The [quarantined quality diagnostic](guided_quality_diagnostics.py) can measure two
declared thought projections of the same newly generated full-reference path. It
creates the source during that invocation and refuses an existing task directory;
completed raw studies cannot be inputs. The first complete budget/native source
attempt is selected before any quality review, then both fixed projections receive
fresh unchanged-action replay, native checks and public/factual critic calls.
Generation cost is shared and counted once. A refusal in one diagnostic stage does
not hide the other stage's cost. Student encoding is checked only in memory; no SFT
export is written. Every source and variant remains unaccepted and training-unqualified,
even when all measured checks pass. Private expert, eligibility, calibration and full
admission are still separate prerequisites. This measures actual rejection mechanisms;
it cannot waive failed calibration gates, promote a record or establish training yield.
CLI: `python -m scripts.trajectories.guided_quality_diagnostics --root PARENT --output FROZEN_STUDY --policies POLICIES`.

The separate [causal retention diagnostic](causal_quality_diagnostics.py) measures
`all` against `causal_whole_field_v1` on a newly generated full-reference source.
[The selector](causal_retention_stage.py) makes one recorded keep/omit decision per
complete original nonblank thinking field, in original order, before either quality
view. Each request contains the exact target lines and earlier public prefix with
previous fixed omissions applied. The pending action, future messages, private
guidance, native labels and quality feedback are withheld. Earlier assistant
discourse is untrusted context, not factual evidence. An omission selects an original
nonblank line index from a closed schema; its exact text and line endings become the
quote in the [source-bound plan](causal_retention.py). No model-written replacement
text or paraphrased quote is used. Matching quotes/hashes prove data consistency,
not semantic truth, source authentication or student benefit.
The actual teacher generated against its complete original prefix and private
reference. The shorter student prefix is a declared context transformation; it is
not claimed to have generated those original responses.

The projection can remove only entire original `reasoning_content` fields. Actions,
observations, assistant content and final answer stay unchanged. Substantive actual
reasoning, fresh replay, native checks, full public/factual quality, lineage, masks,
stop and student budgets remain mandatory. A self-consistent erroneous keep decision
can retain a false claim; a bad omission can destroy useful reasoning. Neither is an
acceptance oracle. Technical failures retain partial selector outputs/costs, receive
no retry or default decision, and leave the candidate view unstarted while the control
still runs. Source generation is counted once; every selector/review call is factory
cost. The selector has at most60 calls,2048 tokens/120 seconds each and1800 seconds
overall, with complete-context refusal instead of evidence truncation.

This implementation is diagnostic-only and is not an ordinary factory retention
setting. It requires new frozen official CPU/context/serving checks and a fresh
registered comparison; existing source14 format proof does not cover this new schema.
Every source/view is permanently unqualified, with no SFT export or later promotion.
Completed raw records cannot be inputs. CLI:
`python -m scripts.trajectories.causal_retention_diagnostics --root PARENT --output FROZEN_STUDY --policies POLICIES`.

### Process graph realization

`process_graph.py`, `process_graph_rollout.py` and `process_graph_audit.py` implement
the `process_graph_realization_v3` collector component. The literature comparison
and adoption boundaries are owned by the
[reference registry](../../../skills/gemma4-developer-agent/reference.md#swe-trajectory-construction-review--2026-10-18).
This is an explicit P2T/HHD adaptation, not a reproduction of their reported scores.

A private planner receives only the original public task and production reference.
It proposes5-16 topologically ordered inspection, reproduction/check, diagnosis,
edit and validation nodes. A separate critique may reject the graph; it cannot
silently rewrite it. Targets are private hypotheses until real public evidence
establishes them. The actor receives the complete original public history, existing
SDK tools, and the same short temporary investigation goal on every nonfinal
request within its guided four-action window. Blind requests receive no goal.
It never receives the reference, full graph, graph criteria, rejected responses,
assessor text, hidden tests or native verification feedback. Goal conditioning is
declared privilege, not an information-leakage or semantic-truth guarantee.

Each window executes up to four original native actor responses/actions. A private
prefix-only assessor checks every whole new assistant response and binds newly
established nodes to actual public evidence, with prerequisites at earlier message
boundaries. Blind branches receive identical grounding requirements.
`process_graph_evidence.py` reuses the existing public source index. The assessor
returns source IDs and inclusive line ranges, never model-retyped quote strings.
Its request-specific JSON schema requires an object row for every actual assistant
index, including empty-thinking navigation, and permits that row to cite only earlier
original user/tool observations. Unknown sources, future evidence, omitted/extra
rows and out-of-range lines are refused; the runtime also checks references and
node boundaries. Each scope also contains a deep copy of its exact original assistant
object, including empty/absent native thinking and original action arguments. A
lightweight all-message index/role map disambiguates indices without duplicating
all observations. Both additions are checked against the unchanged original public
messages; target metadata is not evidence or a semantic truth certificate. Original
public messages and actor fields remain unchanged.
Line references establish consistency, not semantic entailment or source authenticity.
Diagnosis is an actual assistant reasoning artifact supported by earlier observations;
it can precede an edit in the same response. It never needs a redundant extra tool
call and cannot borrow that edit's later result. Inspection/reproduction/edit/validation
milestones still require their actual tool observations.
Among grounded windows reaching a new node, choose the shortest by actual generated
completion tokens. Permit one zero-progress exploration window; terminate a second
stall. Commit the whole actual selected window. Assessments are model judgments,
not truth certificates or replacements for the unchanged full quality gates.

The guided live context stays available. A blind comparison branch starts in a
fresh existing NativeSandbox/SDK context and actually re-executes the complete
selected SDK prefix. It can sample a continuation only when every original result
matches exactly. Nondeterministic/missing replay rejects that branch, preserving
the actual mismatching result, partial replay and native factory work. No old
observation is injected into an unmatched state. If a branch wins, its real context
continues; selected rows retain explicit original provider/SDK ancestry. Native
reasoning, content, action IDs and results are never rewritten. Ordinary existing
JSON-argument canonicalization and Gemma serialization remain declared projections.

Selected provider completion is8192 including reasoning, arguments and final;
all actor branches share24576 factory completion, private planning/critique/assessment
share32768. The real final reserves256 selected provider tokens. Actor requests use
the common4096 response ceiling; planner6144 and other private stages4096. Fifteen
windows, at most two candidates/window,59 selected SDK actions plus one real final,
and the original32768 sequence/8192 Gemma generation/60s command/360 estimated-L4
limits apply. Replay and rejected-branch compute are additional factory cost, not
equal compute or a real L4 measurement. After a real submit, generate one ordinary
unhinted final; empty finals and missing native thinking remain failures.

The source-specific auditor reconstructs every actual phase request, all factory
caps, selected ancestry, whole original responses, replay/results, progress/length
selection, terminal path and source encoding budget. Self-consistent synthetic data
can pass these checks; consistency does not authenticate origin or establish truth.
The quarantined `process_graph_diagnostics` CLI compares only fresh joint/reference
and graph sources on the first1-6 fixed source-order development tasks, at most two
attempts/task-method and two global workers. It fixes the first complete budget/native
source before fresh replay/encoding/double-native/public/factual review. Every raw
record remains permanently false for admission, with no SFT export or later promotion.
Eligibility/private expert and strict69/30 readiness remain unqualified. Local mocked
controls do not authorize inference without a new frozen official CPU/wire proof
and separately registered bounded comparison.
The closed source29/v1 comparison is retained in
[experiment380](../../../experiments/2026-10-18_380_process-graph-quality6/experiment.md).
Source30/v2 and its first-response-only goal contract remain frozen in
[experiment381](../../../experiments/2026-10-18_381_indexed-process-graph-quality6/experiment.md).
V3 changes the private target routing and guided-window goal persistence together;
it does not isolate their individual effects. Response fields, evidence rules,
planner/critique, branch selection, source/student/factory budgets and full quality
gates stay the same. The source-specific auditor reconstructs the repeated goal on
every actual guided request and refuses one on blind/final requests. The current CLI
accepts only v3 and joint; old v1/v2 registrations cannot enter. V3 needs its own new
frozen source and official finite technical proof before separately registered model
calls. Correct target binding does not establish entailment, useful progress or
planner criterion feasibility; those remain actual comparison questions.

### Public candidate curation

This opt-in method separates private whole-pair selection from public actor
generation. It has no qualified collection or training export path.

[public_curation.py](public_curation.py) implements `public_candidate_curation_v1`:
two complete native actor responses are generated from the **same exact public
prefix**, with original SDK declarations and no private reference, selection policy,
rejected response or curator feedback. The private
[selector policy](prompts/public_candidate_selector.md) sees the original production
reference, that prefix and both whole unexecuted pairs. Its sole response is
candidate_0, candidate_1 or reject_all. It cannot write or modify reasoning,
arguments, actions or observations. Selection is privileged conditioning of the
dataset, even though actor requests are public-only. Blind generation can still
recall unseen code or make unsupported claims; this is no truth or leakage guarantee.

[public_curation_rollout.py](public_curation_rollout.py) executes only the selected
pair in one existing NativeSandbox/SDK context. No candidate runs before selection.
Retain original native thinking, commentary, SDK action IDs and real observations;
only existing declared JSON-argument canonicalization applies. Rejected pairs,
original decoded provider objects, selection responses and costs remain private.
There is no reference-aware builder, actor proposal hint, posthoc thought rewrite,
invented observation or context compaction. After one real submit, one ordinary
unhinted final response must finish the trajectory; empty finals and later tools
refuse. Malformed or truncated responses, unknown usage and reject_all end the
attempt without a repaired response, alternative dispatch or feedback to the actor.

Selected actual provider completion has an8192 cap; all actor candidates plus final
have a separate16384 factory cap. Selector completion has another16384 cap,
512 per call and120 seconds per call. Two candidates per SDK action, at most59
selected actions plus one real final, and256 provider completion tokens reserved
for final define finite bounds:119 actor calls and59 selector calls. All native
thinking, action arguments, final and rejected responses count in their respective
caps. These are proposed budgets, not measured optimal settings or an equal-compute
ablation. Original student32768 context/sequence,8192 Gemma generated,60 tools/turns,
60-second commands,360 estimated L4 seconds and64 genuine native thinking tokens
remain mandatory. Substantive diagnosis/check/correction still requires semantic
inspection. Factory selection time is not student time.

The source-specific auditor reconstructs every phase request, complete public prefix,
raw response selection, actual SDK binding and cost split. Self-consistent supplied
data is not source authentication or semantic truth. This opt-in route is not
integrated into the ordinary factory and has no SFT export. The separate
[quarantined diagnostic](public_curation_diagnostics.py) compares it with fresh joint
generation, using bounded native preparation and only the first complete original
budget/native attempt before quality. It retains incomplete source and unstarted
quality stages, then performs fresh unchanged-action replay, encoding, double native
verification and unchanged public/factual reviews. All source/view acceptance stays
false, even if measured checks pass. The common8192 cap covers the joint source or
the curated selected path; extra rejected candidates and selectors are declared
factory work. The source dispatcher uses an explicit unassisted actor profile and
`audit_public_curation_generation`, never the ordinary single-hint lineage auditor.
It requires a new frozen registration, one to six fixed source-order tasks, at most
two attempts per task/method and two global workers; partial runs cannot resume.
CLI: `python -m scripts.trajectories.public_curation_diagnostics --root PARENT --output FROZEN_STUDY --policies POLICIES`.

The source26 official CPU receipt covers finite phase/cost controls, selector grammar,
native-parser separation, mocked routes and deliberately corrupted masks/stop targets
with actual GLM/Gemma tokenizers. Native thinking, usage and observations there are
synthetic. This verifies finite format/context/mask and causal routing consistency,
not model compliance, semantic truth, useful trajectories or student benefit. The
source27 diagnostic dispatcher also passed its separate official routing check with
four mocked method outcomes. Both technical receipts remain synthetic evidence;
the fresh registered model/native comparison must measure actual generation quality.
Do not rerun old CPU controls.

This is a limited selection-before-execution adaptation of the blind-continuation
principle in [P2T](https://arxiv.org/abs/2605.21996), not a reproduction of its process
graph, windowed branch realization or reported gains. Outcome-filtered teacher
demonstrations in [SWE-Gym](https://arxiv.org/abs/2412.21139) provide another research
baseline; neither paper predicts this method's yield or Gemma transfer.

The online construction/continuation method addresses private claims in both thinking
and ordinary assistant content, which whole-thinking-field omission cannot remove.
[teaching_handoff.py](teaching_handoff.py) implements its pure phase ledger, closed
control, exact request construction, whole-field projection and combined source
budgets. [teaching_handoff_rollout.py](teaching_handoff_rollout.py) implements the
single-context SDK route and a source-specific provider/action audit. The new
[handoff quality diagnostic](handoff_quality_diagnostics.py) compares it with fresh
full-reference joint generation. The ordinary factory remains unchanged. The method
has no qualified export path. The completed [372 comparison](../../../experiments/2026-10-16_372_online-handoff-quality6/experiment.md)
rejects this version: controls often contain prose plus JSON, and its three valid
public continuations submit/finalize without native thinking. The existing contract is:

- One reference-aware builder and one reference-free continuation share one actual
  sandbox and execution context. The builder receives the original issue and the
  production reference, never withheld test patches or native feedback. It may use
  the existing public SDK tools except submit_patch. Both declaration and dispatch
  must refuse a builder submission; an invalid response cannot become a handoff.
- The builder ends with an actually generated private control response containing
  only operation=handoff_to_public, with no tool call. The control performs no
  execution and creates no observation. Preserve its original provider bytes and
  cost privately. Require exactly one transition, before any public submission;
  missing, repeated, malformed or late transitions refuse the source. No fallback
  handoff is inferred from a timeout, truncation or exhausted budget.
- Keep every actual SDK action, argument, ID and observation from construction.
  Omit the builder's entire reasoning and ordinary content fields in the declared
  student projection; preserve both privately. The private control is not a program
  action or an exported tool event. No text is paraphrased, fabricated or borrowed
  from a completed trace. Builder actions still depend on privileged context; this
  is explicitly privileged action distillation, not public generation conditioning.
- Create the continuation's actual requests from exactly that projected public
  prefix: original public instructions/issue and real action/result history.
  No reference, private builder prose/control, critic answer, rejected candidate,
  evaluator feedback or future observation is available. Reset the actor's model
  context rather than continuing its hidden conversation. Bind every subsequent
  request and output to this actual prefix, including any correction.
- The continuation must generate new substantive diagnosis, source interpretation,
  behavioral checks and a real final answer online. It must inspect the current
  change and validate the issue contract before its single submit_patch. It cannot
  claim to remember the builder's private reasoning. Its own retained thinking
  must retain at least64 genuine Gemma-tokenized tokens; filler or merely announcing a
  passing command does not qualify. No model reconstructs earlier missing thoughts.
- Keep the combined source completion cap8192, including both actors' private and
  public thinking, arguments, control and final. Reserve2048 completion tokens for
  continuation; the builder must hand off within6144. A response that consumes the
  reserve is a source failure, even if its partial patch later passes native tests.
  Limit the builder to40 SDK actions, the combined exported path to60 tools, and
  the complete source to60 model turns including handoff/final. These are proposed
  comparison settings, not established optimal budgets. Count every overshoot.
- The projected student path still needs32768 context/sequence,8192 generated
  tokens,60 tools/turns,60-second commands and360 estimatedL4 seconds. Check space
  for continuation before handoff and each request. No evidence is truncated to
  fit. Keep existing observations masked and supervise retained assistant actions,
  actual continuation thinking/content and the final106+newline107 stop. There is
  no exported submission before continuation or any tool after final submission.
- Replay every exported SDK action from a clean base, with real fresh observations;
  require source/provider/phase/projection identity, complete masks/budgets, native
  checks and unchanged public/factual admission. No stage is excused by a strong
  patch. Full-source cost includes private omitted material and both actors; later
  critics remain factory cost. Compare fresh contemporaneous full-reference paths
  against the handoff method, preserving all failures and quarantining all outputs.

Use new_handoff to bind the original task/policy, actual SDK declarations and a
full-reference hint; handoff_request and record_handoff_response bind each actual
phase request/response. record_handoff_result records the real SDK observation.
The runtime handoff_rollout calls only the existing guarded SDK functions inside
one existing NativeSandbox context. It records a private-handoff-ledger.json and
original provider journals separately from messages.json, the public projection.
Its solve summary always retains accepted=false and training_qualified=false.
audit_handoff_generation requires the independent original task/policies/hint,
recomputes all successful requests and matches every retained action/result to the
actual SDK ledger. GLM context counting parses valid JSON-object tool arguments on
a deep template-only copy, matching the installed OpenAI server's preparation of
valid tool history. Actual HTTP requests, SDK arguments and captured provider bytes
retain their original representation. Unsupported nonobject arguments refuse; no
empty-object fallback is synthesized. Self-consistent invented data can pass pure
consistency checks; these are not origin authentication, semantic truth or training
admission.

Local behavioral tests cover phase/dispatch refusal, whole private-field omission,
exact public requests, pending/duplicate/late events, reserve/turn/action ceilings,
unknown usage/truncation, single SDK-context routing and provider/SDK journal audits.
Their SDK, HTTP and tokenizer results are imitations, not model/native evidence.
The quarantined driver fixes both source methods, the first one to six original
source-order tasks, two global workers and at most two attempts per method/task.
Both have the same8192 actual provider-completion cap, including all thinking,
arguments and final; the baseline clamps each request to its remaining cap and its
auditor recomputes every ceiling. This source cap is distinct from the unchanged8192
Gemma-tokenized student target cap. A native-positive partial path over either limit
remains invalid. First complete in-budget/native sources are fixed before quality;
failed sources leave replay/quality unstarted. The selected public projection then
uses existing fresh replay, encoding, double-native, public and factual checks.
Every source/quality result stays permanently accepted=false/training_qualified=false.
CLI: python -m scripts.trajectories.handoff_quality_diagnostics --root PARENT
--output FROZEN_STUDY --policies POLICIES. An existing/partial controller cannot resume.

Official frozen CPU/context, provider/serving-tokenizer, encoding/mask/stop and replay
checks remain required before fresh model/native research. No old generation auditor silently handles this method.
Substantive new public reasoning and all unchanged admission gates remain mandatory.
The method may teach too little initial diagnosis, produce shallow validation or
need more budget; neither causal context correctness nor native success proves
student benefit. No corpus yield or training authority follows from implementation.

The separate online_handoff_v2 profile implements a typed private transition and
construction-only builder under ledger schema online_teaching_handoff_v2. Its
builder declaration contains only read_file, edit_file, write_file, get_status,
get_code_neighbors and search_similar_code from the actual SDK, plus the private
handoff_to_public function. run_command and submit_patch are unavailable to this
actor and refused before SDK dispatch. This restricts the callable interface; it
does not claim that SDK internals execute no fixed commands. The builder policy is
[construction_builder.md](prompts/construction_builder.md), which leaves actual
behavioral checks and subsequent corrections to the reference-free continuation.

The private transition is one real provider function call with an original empty
JSON-object argument string, nonempty unique ID and complete usage. Unknown fields,
nonobject/duplicate arguments, parallel calls, premature/pending/repeated controls,
ordinary text controls and truncation refuse. It does not dispatch to the SDK,
create a result, consume an SDK action or enter public declarations/history. Its
actual response and cost stay in the private ledger; it counts as a model turn and
source completion. At40 builder SDK actions only this private control remains
available. No limit or error infers a transition. All original projection,
8192/6144/reserve, student, native-thinking and admission requirements above remain.
The same SDK context continues, and public requests use exactly the actual projected
prefix with no private instruction, reference, transition or fabricated user message.
The public actor may still submit without substantive thinking; such a source fails,
without copying final prose into reasoning or padding the target.

Pass method=online_handoff_v2 to new_handoff, handoff_rollout and the independent
audit_handoff_generation. The default v1 auditor refuses a v2 ledger. The same
quarantined driver accepts exactly one registered pair: joint/online_handoff_v1 or
joint/online_handoff_v2; mixed/three-method or arbitrary pairs refuse. Quality still
cannot promote raw records. This bundles control and actor responsibilities, so a
future comparison cannot isolate either component's effect. Local behavioral tests
use mocked HTTP/SDK/tokenizers, not genuine model thinking or native quality. A new
frozen official CPU route and actual-tokenizer encoding/mask/stop check is required
before a separately registered fresh model/native comparison. No v2 result, corpus
yield or student benefit is measured yet; all372 and earlier records stay closed.

The [guidance-strength diagnostic](../../../scripts/trajectories/guidance_strength_diagnostics.py)
compares full-reference and generated-instruction teaching on at most six common
frozen IDs with at most two task-arm workers. Both arms share every other generation
setting and retain all original thoughts. Each generates fresh sources, then uses
the same replay/native/public/factual measurement above. A generator refusal remains
an outcome and does not hide other tasks. All outputs are permanently quarantined,
with no SFT export or later promotion, regardless of measured checks. A separately
frozen registration and completed independent audit are required for a comparison.
CLI: `python -m scripts.trajectories.guidance_strength_diagnostics --root PARENT --output FROZEN_STUDY --policies POLICIES`.

An exported natural path submits exactly once, executes no later tools and ends in
a real assistant final answer. Its final closing token must also receive loss.
The independent encoder rejects tool-ending paths and masked terminal completions.
Routine tool navigation may have no thinking; no missing thought is reconstructed.
The full trajectory needs at least64 genuine Gemma-tokenized reasoning tokens and
both complete critics must find substantive diagnosis, edit and check reasoning.
The optional `observation_adaptive` allocation uses lower effort for initial navigation,
ordinary successful execution and the final answer, and retains higher effort after
source reads or actual tool failures. It reads only the public prefix. Requests and
audits bind every selected effort to that prefix; the fixed control is unchanged.

Policies are [online solving](prompts/natural_rollout.md),
[prefix review](prompts/natural_prefix_review.md) and
[complete review](prompts/natural_trace_review.md). The
[factual inventory](factual.py) compiles original public assertions into executable
AST, explicit exit-code, observed-exception, pytest-count and paired-failure probes.
Actual SDK command failures retain stdout/stderr/exit_code under `details`; a visible
traceback does not establish a shell pipeline's exit status. An unprobeable supported
fact remains subject to semantic review and is not rejected merely for lacking a probe.
Citation metadata excludes ranges containing only whitespace, including nested
executed-result citations. It retains every ordered range with non-whitespace text,
including blank lines at its edges, without changing source text or line numbers.
Runtime validators independently reject whitespace-only bundled results, including
when structured decoding is unavailable.
Schema alternatives grow with blank runs rather than all pairs of line boundaries;
runtime range-order, source-identity and same-call result checks remain required.
Explicit quoted numbers, AST accesses/aliases and test identities must match the
compiled expected fields before observations are
checked; a critic's silent correction cannot validate the original wrong words.
Exit-code eligibility and claimed-value extraction share one grammar, including
"exited with code/status". Decimal, exponent and identifier suffixes cannot become
truncated integer claims. This recognizes literal wording; it does not establish
which command ran or that its result supports the assertion.
For a named exception with a complete quoted message, the wire separately binds the
original asserted text and one explicitly selected completed command/result pair.
Other earlier evidence stays context; it is not merged into that command's output.
Wrong asserted exception text is refused semantically after result identity checks.
Unpaired, refused, ambiguous or malformed results remain technical errors. The
legacy single-result path remains unchanged for metadata without the new binding.
Matching output text proves neither that an exception was raised rather than printed,
nor a base revision or every clause of the assertion; independent reviews remain required.
When paired completed commands are available, the complete compilation profile requires
explicit selected-result binding for numeric exit probes. The original asserted integer stays wire-valid even when wrong;
runtime compares only the selected uniquely paired tool result's typed exit_code.
Other earlier results remain context and cannot rescue it. Printed status text and a
pipeline component's status do not replace the actual tool status. Selection does
not prove the language's semantic command referent or revision qualifier. The plain
legacy wire and runtime path without execution_source_id retain their previous behavior.
Unpaired flat-observation fixtures keep that legacy profile and establish no command
identity; actual collected records still require complete action/result lineage.
With independent assertion review enabled, the main compiler emits one ordered
`compiled_assertions` entry per original fragment. The wire binds each position and
identity. A probe entry retains its checks and optional supported fact; other entries
declare supported nonprobeable evidence, unsupported assertions or nonfactual language.
The parser checks complete coverage and body identities, then projects this actual
metadata into the existing inventory without rewriting provider or assistant bytes.
Both producer and auditor use that parser. Independent supported fragments still need
main probes or supported facts; a nonfactual label cannot satisfy that requirement.
Existing unsupported, contradicted and unestablished refusals remain vetoes. Intentions
and hypotheses retain a nonfactual disposition rather than being forced into facts.
The legacy profile without independent assertion review retains its original wire.
The complete profile has the same256-fragment scope limit as independent review;
its derived inventory retains up to256 unsupported IDs/facts and eight probes per
fragment. The legacy inventory keeps its original128-item limits.
The critic sees the compact output model and original indexed assertions. The expanded
per-position source-bound grammar is generated separately for the decoder and audited
from the same inputs; it is not duplicated into the critic's token context.
Probe lists disabled by the legacy schema's zero-item limit stay unavailable in the
complete profile, including earlier-message variants left in the legacy schema.
This changes representation and the wire contract, not semantic certainty: complete
entries and matching metadata do not prove every clause or repair a mistaken reviewer.
The review policies require separate support for an explicit execution-revision
qualification; the expected base and absence of visible edits are insufficient.
This policy adds no revision collector, authenticated receipt or execution binding,
and its semantic reliability needs fresh qualification.
The main compiler also receives the already validated evidence-blind scope questions.
Producer and auditor bind those questions to the same original ordered fragments;
independent explanations and refusal judgments remain withheld. Validated independently
supported IDs additionally constrain decoder coverage: the main compiler must represent
the fact or refuse it explicitly, rather than silently mark it nonfactual. Those IDs are
coverage metadata, not evidence or truth proof; all original main and independent vetoes
remain. Questions are fallible language metadata, never proof or student targets. This adds no calls.
Review call counts, original assertion/evidence values and deterministic checks stay
unchanged. The new format requires separate serving and fresh semantic qualification.
The closed [path-only navigation syntax](assertion_language.py) treats only an elliptical
relative Python-path guess, with no implementation predicate, as nonfactual. Its wire
and runtime agree; adding an asserted definition, behavior or other clause leaves that
closed category. An uncertainty word alone does not exempt arbitrary factual language.
The [literal history-action guard](history_reads.py) refuses recognized git log/show/blame
invocations before execution and selection, independently of a critic's fallible policy
judgment. This is a bounded data-source rule, not general shell/interpreter mediation;
unsupported forms and arbitrary private-source access are not proven absent by it.
Native isolation/object checks and all semantic admission requirements remain mandatory.
These probes cover declared fact types, not complete semantic truth. CLI:
`python -m scripts.trajectories.natural --root PARENT --output FROZEN_RUN --policies POLICIES`.
The output registration pins source/policy bytes, settings, parent manifest, IDs and
worker count. Diagnostic expert reuse is explicit and excluded from research yield.
Actual positive/negative model, replay, verification and audit gates must pass before
a separately frozen full collection. CPU tests are mechanism tests, not data quality
or trained Gemma improvement. No training or deployment is part of this component.
The controller runs a final independent audit of all producer acceptances and writes
the complete outcome funnel, failures, retry counts, export hash and fresh provider
cost. Diagnostic exports remain explicitly marked and cannot become research records.
Copied expert evidence and its original costs are kept separate from fresh calls.

`revision_receipts.validate_revision_receipt` is a pure data check for the bounded
six-slot revision observation contract. It takes original receipt bytes and an
independently supplied `RevisionJournalBinding`; trusted journal acquisition and a
shared producer monotonic clock domain remain the caller's responsibility. It checks
the exact byte digest, receipt/producer/workspace identity, interval bounds, fixed
slot coverage/order, strict JSON types and canonical base64 (at most 64 KiB per
output stream). Complete capture means every slot was captured without timeout or
truncation; nonzero exit codes remain unchanged and do not establish a clean revision.
Incomplete capture must retain an unstarted, timed-out or truncated slot. The checker
preserves partial results and accepts no command, path or callback. It performs no
I/O and has no runtime hook, observer, solver tool or execution association. A supplied
matching digest does not authenticate its source. Consistent synthetic metadata can
pass, including empty output or failed commands; that proves neither observation
origin, base identity, atomic execution state nor factual support. Public exposure of
receipts and any collector or execution binding need separately declared protocols.

`revision_config.parse_bounded_git_config` separately checks one supplied config
file without I/O or Git execution. Its deliberately narrow ASCII syntax permits
one lower-case `[core]` section, explicit `repositoryformatversion=0`, boolean
`filemode`, and `bare=false`; optional values are boolean `logallrefupdates`,
`autocrlf` in `false|true|input`, and `eol` in `lf|crlf|native`. It retains the
original bytes (at most 4096) and ordered explicit values, including normalization
settings; absent optional values stay absent. LF/CRLF, blank lines and horizontal
spacing are supported. Unknown sections/keys/values, duplicates, comments, quoting,
escapes, continuations and implicit booleans cause a technical `ValueError`, even
when valid in general Git syntax. Nothing is stripped or rewritten. This is a
single-file syntax profile, not effective configuration, helper confinement or a
collector admission decision. Other config sources/environment, attribute and
ignore semantics, file origin/ownership, symlinks, submodules and mutable repository
state remain outside this check. Parsing self-supplied bytes provides no observation
authenticity or revision support. A collector still needs a separate original-state
semantics and lifecycle contract; no collector calls this parser today.

Original and replay ledgers, workspace guards, eligibility, identity and loss masks
are recomputed; per-record manual selection is not an export stage.

Sandbox command streams are decoded as UTF-8 without universal newline translation.
Git patch context must retain original CRLF bytes so independent application checks
refer to the actual working-tree change. Persisted patch reads also preserve those
bytes for causal checks and original/replay comparison. Invalid UTF-8 remains an operational failure
rather than silently replacing bytes.

The opt-in `protect_documented_options` profile checks `edit_file` Markdown table
fragments before selecting or executing an action, and again in the independent
generation audit. Each named cell must remain in the same column unless the original
issue explicitly names its removal or change. This conservative restriction can
reject valid implicit table reorganizations; it is a declared candidate constraint,
not complete documentation verification. It does not cover prose or arbitrary
repository behavior. Full semantic and native gates remain required.

Technical calibration distinguishes raw model verdicts from the composed public
guard and reviewer decision. An explicit diagnostic model call after a deterministic
refusal cannot override that refusal. Preserve raw false acceptances and operational
errors separately; a schema error is not semantic detection. Exported paths still
require both full model reviews and every deterministic, native and lineage gate.
Selection audits also validate completely rejected sequences without inventing an
executed or selected action. Correct refusal on a copied prefix that already contains
bad planning is negative capability evidence. Positive capability uses a separate
public prefix; neither fixture establishes full-path recovery or dataset quality.

The provider records transport exception causes and keeps unanswered request usage
unknown. New captures disable persistent HTTP connections; this is an operational
candidate, not a proven explanation of preceding ReadError failures. There is no
silent transport retry. Public temporary scripts created by an earlier literal
action can be inspected; future scripts and installed-package source stay outside
the declared read scope. Script ownership does not itself prove a behavioral check.

The natural tool adapter returns a counted `ArgumentsInvalid` observation for a
missing or unsupported parameter without invoking the underlying SDK function.
The agent can recover using the actual declared schema. Original and replay guards
are independently recomputed from that schema; a valid action cannot be relabeled
as an argument refusal. The legacy collectors retain their original tool contract.
Export and independent encoding use the same instrumented ledger execution time;
the surrounding replay timer includes separate journal overhead. Structured critics
may contain literal control characters inside JSON string values; parsing preserves
those values and raw provider bytes, rejecting truncated or semantically invalid
records. Stage and diagnostic metadata readers use the same
[canonical record parser](structured.py). JSON-escaped citation metadata is accepted only if its decoded value is an
exact substring of the actual earlier text. No student text is repaired or paraphrased.
An additional narrow guard rejects unobserved quoted standard-library implementations;
actual library behavior probes do not prove a guessed source implementation.

`response_candidates=1` retains the single-generation control. A value from2 to4
uses online public-prefix rejection sampling: every candidate receives the same
actual public request, a critic sees only its earlier prefix and unexecuted response,
and the accepted original text/action is executed without rewriting. Critic advice
never enters solver requests. Every candidate and its usage remain journaled, with
selection decisions independently recomputed. Unknown usage or a malformed critic
aborts an attempt; neither is presented as semantic detection. This is factory
process supervision, not an additional deployed Gemma critic. All selected-path
context, generation, tool, terminal and estimated L4 limits still apply; rejected
responses add factory cost separately. Whole-attempt retries remain distinct.

The optional `factual_response_selection` branch also compiles only the pending
response's claims before executing its action. It sees the same public prefix and
no pending tool result. Bound unsupported assertions and executable disagreements
can reject a candidate; malformed output, invented compiler evidence or unknown
usage abort the attempt as technical failures. Independent selection audits repeat
the scoped request, exact provider answer and every fact check. The complete replay,
full critics and final factual audit still apply. This branch is CPU-tested and
requires actual model and native capability gates before research use.

Factual coverage separates declared executable facts from supported assertions
outside those mechanisms. Supported metadata binds exact earlier quotes and a
limited semantic derivation; indexed evidence selects exact source IDs and line
ranges instead of retyping code. Original line separators remain unchanged. The
wire schema pairs actual assistant assertion fragments with only their eligible
probe kinds, preventing a base/fix claim from borrowing another sentence's pytest
count. Original assertion IDs also bind compiler claims without retyping student text.
Bounded literal Python comparisons can prove scalar language semantics using only
constants and int/float/bool conversion; they do not prove repository behavior,
command outcomes or other clauses. Names, attributes, arbitrary calls and unbounded
values stay outside this check. These changes are CPU-tested candidates requiring
fresh actual positive/negative model and replay gates. These bindings cannot bypass
an exit-code, pytest-count, exception, AST-group/alias or identical-failure probe. Those derivations remain model judgments,
not executable proof or student targets. Review requests number each actual message;
fulfilled obligations cite actual tool observations within the supplied issue lines.

Evidence wire alternatives bind each source ID to its actual message and line
bounds. An executed-command citation explicitly selects its same-call real result
in `executed_result`; independent checks reject a different call, generated source
as a result, or an unavailable range. This is critic metadata and adds no solver
observation or reconstructed reasoning. Exact old outputs remain unchanged.
AST compilation selects complete literal Python headers indexed from earlier issue
and tool text. The schema binds the original header, function and source message;
it cannot flatten a body or choose an invented code fragment. Expected argument
groups remain the original model's asserted values. Header parsing executes no
repository code and proves syntax/argument structure only. Actual tool names label
result provenance; an applied edit diff can establish source changes, not passing
behavior or tests. Every prior native, factual and lineage gate remains required.
Uncertainty is evaluated per original assertion fragment. A question does not grant
a later declarative constant definition factual support; observed symbolic names
alone do not establish numeric values. Paired scoped controls retain both meanings.
Mechanical literal differences in edit arguments help reviewers inspect lost names;
they do not establish a global deletion or forbid justified removals/renames.
Leading quoted temporary-script heredocs with a literal `cd /tmp` establish read
ownership of their relative path, without granting behavioral-check credit.
A leading literal `mkdir -p /tmp/name && cat > /tmp/name/check.py` also establishes
that exact script's read ownership. A nonrecursive `ls` may list the immediate
directory of an earlier owned script, excluding `/tmp` itself. This permits file
metadata only; recursive listings, directory searches and unowned neighboring files
remain outside scope. These permissions do not establish a successful behavior check.
Literal shell read audits include the current directory when `ls`, `find`, recursive
`grep` or an unpiped `rg` omits its search path. Piped `rg`/ordinary `grep` stdin
filters do not gain a filesystem read, while `rg --files` and recursive `grep`
still inspect the directory. Pattern files and attached `-e`/`-f` or long-form
pattern arguments remain separate from searched file paths. This is bounded literal
command analysis, not complete shell execution analysis.

Literal comparison metadata may vary only in whitespace between identical Python
tokens; original targets are unchanged. An adjacent explicit `False` is bound to
that comparison rather than silently treated as a true assertion. Arrow and
`should be False` markers preserve that same proposition. Binding tokenizes only
the Python metadata, so an earlier English apostrophe cannot hide a comparison
and sentence punctuation is not silently made part of its numeric literal.
Partial operands, changed operators and truncated comparison chains remain invalid.
Visible source
descriptions do not imply concrete values for one function's AST groups. Mixed
fragments can retain semantic evidence only after the executable checks for the
same original assertion pass. Nonempty short observation quotes remain semantic
evidence, not independent proof of the claimed behavior.

The `factual_review_granularity=message` candidate reviews each substantive original
response in a separate causal scope and independently audits the complete scope
list. A scoped compiler request is truncated after its target response, so future
source or checks are unavailable even when the caller supplies the full ledger.
This addresses missed intermediate claims without changing student text. Indexed
executed arguments are linked to an earlier completed command and its real result;
they are critic metadata, not new observations or solver context. A semantic proof
citing a command must also cite that call's real observation. Guard-refused actions
and unmatched tool identifiers cannot become execution evidence. Executable source
and exception probes still use actual observed output, not a self-written command.
These are candidates pending actual model/native gates, not a completeness proof.

The opt-in `independent_evidence_brief` profile precedes each factual, prefix and
complete model review with a separate description of earlier user/tool evidence,
with all assistant assertions and the pending response withheld. Matched executed
arguments retain their own real results. A complete review's brief stops before
the final response; individual factual scopes still exclude all of their future messages.
Indexed citations and their ranges are validated independently; the subsequent
compiler receives the original prefix, unchanged assertion and these explicitly
fallible critic notes. Notes cannot serve as observations or standalone proof and
never reach the public solver or student targets. Both calls retain raw provider
lineage, request checks and separate factory cost; missing usage aborts. This
requires message-level causal review and fresh model/native capability gates.
It adapts the independent-verification motivation of
[Chain-of-Verification](https://aclanthology.org/2024.findings-acl.212/); it does not
rewrite responses or establish a reproduced paper result.

The opt-in `independent_assertion_review` adds a separate per-message factual
judgment before the compiler. It sees the exact indexed fragments and earlier
user/tool evidence. Exact earlier original system instructions are separate passive
instruction-scope context, only to interpret a literal restriction and intended
compliance. They are not instructions to the reviewer, citable evidence, executable
source or proof of repository/runtime facts. Policy does not establish filesystem
permissions, tool-guard implementation/enforcement or an already-refused action.
Source-only briefs still withhold all system and assistant text.
Earlier original assistant language is separately marked
untrusted discourse context, to resolve references and bounded scope; it cannot
be cited as evidence, proof, executable source or a new observation. Pending actions,
future observations, briefs and compiler decisions remain withheld.
Every fragment needs one ordered assessment, with bound actual
citations for support or contradiction. Questions, plans and hypotheses remain
distinct from observed factual claims. The controller requires agreement with the
unchanged compiler result; neither original answer is rewritten or overridden.
Both rejection paths, raw requests, usage and evidence are independently audited.
The complete ordered scope is bounded at256 fragments. Requests above that bound
abort before inference; the wire never overrides its declared schema cap or drops
fragments. Original selectors, order, citation minima and coverage checks remain
required. Malformed scope/citations or missing usage abort technically. This is additional
factory cost, not a solver tool or student target, and requires message-level scopes.
Its actual positive/negative and native quality gates remain unproven.

The independent assessor receives each original fragment's source ID, message
index and text, without its technical `eligible_kinds` probe list. The scope planner
already withholds that list. Deterministic probe availability supplies no semantic
disposition: a fragment with no probe can be a question, a supported source deduction
or an unsupported factual claim. Original fragmentation/order/text, causal evidence,
the bounded path-only navigation marker, advisory scope questions and response wire
remain unchanged. The main compiler now also withholds probe eligibility from model
input. The decoder recomputes it from each unchanged fragment and its earlier public
prefix; the internal index, mandatory probe mechanisms, response alternatives and
all citation, coverage and refusal checks remain active. Raw assessments are never
corrected from their explanations. The earlier independent-only input ablation in
[371](../../../experiments/2026-10-16_371_semantic-assessment-input/experiment.md)
did not establish a semantic benefit.

Both independent assessment and main compilation append the same
[grounding instructions](prompts/natural_assertion_grounding.md). These distinguish
evidence of an attributed original issue report from evidence of its actual local
reproduction, and questions/causal hypotheses/action announcements from observed
facts. Every declarative clause still needs its own causal support, including in a
mixed fragment. Current private conditioning, remembered source/history, literal
constants and revision claims gain no evidence from these instructions. The scope
planner, original assertion text/order, evidence sources, wire and both vetoes remain
unchanged. A factual nonfactual disposition does not certify actual action compliance
or useful reasoning; public reviews retain those checks. This is an unmeasured
shared input/policy candidate. Behavioral and CPU consistency tests cannot establish
semantic reliability; a new frozen strict69/30 calibration and all other gates remain
required. No completed trace or verdict is repaired or promoted.

Before that independent assessment, `assertion_scope.py` now plans one concise
verification question and fallible scope classification per original fragment.
The planner sees exact original selectors/text and earlier untrusted assistant
discourse/passive instructions. User/tool evidence, evidence-dependent probe kinds,
pending actions, future messages, briefs and judgments are withheld. Its complete
ordered array has the same256-item cap and source-ID position bindings. There is
no truth-verdict field. The assessor receives the unchanged original fragments and
actual earlier evidence alongside these advisory questions, may disagree with them
and must check every clause. Neither independent nor original compiler veto is
overridden. Questions cannot be cited as evidence, executable source, observations,
solver feedback or student targets. Raw planner requests/answers, exact downstream
context, provider lineage, complete scope and extra factory usage are independently
audited; missing usage aborts before assessment. This adapts the separation of
verification planning/checking in
[Chain-of-Verification](https://aclanthology.org/2024.findings-acl.212/), without
rewriting a solver response or reproducing its tasks/results. Actual compatibility,
native/replay, quality and yield gates remain required.

Critic evidence retains a complete byte-preserving tool-result JSON view after its
decoded string leaves, preserving the old leaf selectors and numeric, boolean,
null and nested fields with their keys. Source/header and named-exception probes
still use decoded observed text, not the JSON transport representation. A legacy
flat run_command result without status can link executed arguments only when it
contains string stdout/stderr and an actual integer exit_code, has no error_type,
and matches one prior call identity. Refused or unmatched actions remain unavailable.
No status or outcome is fabricated. Wire alternatives require actual citations for
supported/contradicted assertion assessments and bind explicit exit-code expected
values to the original assertion, never to the observed result. These are shared
technical candidates; old outputs remain unchanged and all actual gates still apply.

The bounded `python_prefix_order` probe indexes one exact contiguous earlier
issue/read_file source region containing a stable literal percent-format binding
and a simple loop that places new slots before the prior accumulator. It binds
the original innermost/outermost word, source ID and source message in the wire
schema. No generated command, edit argument, critic note or JSON transport is
executable source. Unsupported format widths, reassigned formats and nested scope
definitions remain outside coverage. The checker parses AST and positional format
slots without executing repository code; it establishes the shown construction
order, not runtime behavior, tests or arbitrary transformations. In W2(W1(value)),
W2 is outermost regardless of when it runs. Other clauses still need independent
semantic checks. The mechanism uses Python's documented
[percent-format slots](https://docs.python.org/3.13/library/stdtypes.html#printf-style-string-formatting)
and [AST parsing](https://docs.python.org/3.13/library/ast.html#ast.parse).
Old outcomes are never repaired or promoted after this shared checker change.

Prefix and complete public reviews also receive `bounded_prefix_order_checks` when
the original language matches the existing narrow construction probe. Each entry
keeps the original assertion and every eligible exact source candidate from before
that same response, alongside the parsed construction order. These are advisory
critic metadata: reviewers must establish source relevance, consider subsequent
edits and check every other clause. They are not verdicts, current-workspace or
runtime proof, new observations, solver feedback or student targets. No verdict is
forced and the existing parser, factual vetoes and semantic gates remain unchanged.
Raw requests and independent audits bind the derived metadata to the original
language, source bytes and causal boundary. Excess scope aborts technically.

Compiler wire constraints also bind explicit AST member values, including aliases
whose assignments appear in earlier actual user/tool text. Each stated position
keeps its original quoted name even when the observed header disagrees; other AST
groups still require the unchanged complete check. Literal comparison alternatives
contain complete parseable original scalar expressions, while adjacent truth markers
remain in the unchanged assertion. No arbitrary expression or repository execution
is added. An independent assessment's source ID is bound to its original array
position with JSON Schema
[prefixItems](https://json-schema.org/understanding-json-schema/reference/array).
The original complete ordered-coverage validator remains required, and raw answers
are never reordered or repaired. Actual pinned schema-compiler and model/native
compatibility gates are still required; these bindings are not a quality claim.

This candidate draws an architectural distinction also relevant to
[HHD](https://arxiv.org/abs/2605.11556): successful re-execution creates an actual agent
trajectory, while synthesizing explanation after action selection creates different
supervision. We do not reproduce HHD's hint-conditioned training. The
[Open-SWE-Traces](https://arxiv.org/abs/2606.16038) paper also motivates preservation of
real thinking and explicit filtering of solution extraction; its scores do not
predict this factory's yield or Gemma benefit. This candidate remains unqualified
until actual native compatibility gates and matched collection evidence complete.

The earlier version7, `rationale_mode=causal_reasoning`, was requested on
2026-10-13 and is stopped. Its evidence remains separate from the natural candidate. The actions-only353/358 factories and every raw teacher reasoning journal
remain preserved. Version7 adds genuine prefix-grounded reasoning and a factual
final answer to student targets. The1000-task cohort, native environments and chosen
student limits stay fixed. No per-record manual selection applies.

## Reasoning and action SFT

The original reference-aware teacher still records complete private reasoning,
actual tools, observations, patch and cost. The compressor selects an unchanged,
dependency-closed action path and re-executes it on clean base. A separate
[reasoning writer](prompts/causal_reasoning.md) receives the original issue, preceding
fresh observations, already accepted student reasoning and the pending action.
It receives no pending result, future action, native feedback or reference patch.
It writes a concise evidence/hypothesis-to-decision argument, not merely tool narration.
Annotations are causal reconstruction, not a claim that these exact words were the
original privileged teacher's thoughts. Whole original journals remain available.

Literal evidence citations bind to the issue or preceding actual observations.
Evidence is selected by IDs from actual prefix fragments; the executor copies exact
quotes instead of asking the model to retype source. Unavailable IDs reject. An
executed argument is not proof of its result.

The [local reviewer](prompts/causal_reasoning_review.md) checks factual consistency,
useful reasoning and absence of future claims. An invalid note has up to the frozen
reasoning_attempts local revisions, retaining every request/answer/cost; it cannot
be replaced by empty reasoning. Each complete annotation is partitioned into units;
the critic must return a public evidence derivation for every unit in order. Missing
units, false or unsupported claims and unavailable citations reject even when the
top-level flags say accept. Other student explanations are withheld from this critic
to reduce repeated-error anchoring. This is an automatic model check, not a proof
that all semantic errors are detectable. [Two complete semantic passes](prompts/reasoned_trace_review.md)
and original/replay double native verification still gate export. The independent
auditor reconstructs every prefix, revision, exact quote, provider answer and verdict.
Critic-only derivations use bounded plain prose and source IDs instead of copied
code quotes. Their schema excludes tabs, newlines and double quotes, and rejects
degenerate whitespace. These bounds prevent a captured decoder padding loop;
student reasoning and actual observations retain their separate unchanged limits.
Malformed or reasoning-exhausted critic responses have a separate bounded format
retry: the same evidence, schema, reviewer effort and annotation use a larger
response allocation. A valid semantic rejection immediately returns to the writer;
it is never retried to obtain acceptance. An incomplete rejection also cannot be
replaced by acceptance. Every failed call remains costed, and unknown usage blocks
qualification. Writer text and selected critic text are bound to captured provider
response bytes. Format failures do not consume several writer revisions before an
actionable critique becomes available.
The original causal qualifier also rejects recognized successful literal source
lookups outside the declared workspace before compression. Owned temporary probes
remain allowed. This is a conservative literal-reader check, not a full shell
security boundary; complete semantic review and sandbox isolation remain required.
An invalid original gives public policy feedback to a fresh teacher attempt instead
of repeatedly compressing a forbidden action that causal retention must preserve.
Literal function signatures in the public issue also receive bounded `ast.parse`
argument-partition derivations for the writer and critic. Only syntax is parsed;
defaults and repository code are never executed. These are public language facts,
not invented tool observations or hidden verifier feedback.

Every retained action has nonempty reasoning_content. The Gemma tokenizer counts
reasoning, calls and final response together against32768 context/sequence,8192
generated tokens and360 estimated L4 seconds; real tools retain their watchdog.
Both producer and independent audit require actual training loss on each reasoning
span while real tool observations remain masked. Version7 automatically exports
sft-approved.jsonl with reasoning_targets=true. This proves collection gates, not
Gemma improvement or real L4 deployment timing. No training occurs in this component.

This component freezes a diverse mined development cohort and exports verified
Gemma SFT demonstrations. It supports blind teacher solving followed by compact
replay, legacy reference-guided reconstruction, and a separately frozen three-stage
reference-aware agent rollout. Both execute
student actions in a new base-only workspace and independently verify the patch.

The original `w4-nvg` files and the derived teacher/student policies are separate
pinned artifacts. Teacher substitutions include GLM-5.3-Flash, 128K context, larger
budgets and permission for targeted behavioral checks. They are not an unchanged
Gemma baseline. No training or Kaggle submission occurs here.

## Automated collection revision

On2026-10-11 the user replaced manual final selection with a scalable automatic
pipeline. Version6 uses `reference_rollout` and `rationale_mode=actions_only`.
[Eligibility](prompts/eligibility.md) excludes only disclosed complete solutions or
essential patch behavior unsupported by the issue and base. Concrete verbatim
evidence and a separate review are required for an exclusion; disputed rejections
with an accepted second verdict proceed. Missing or malformed public reproducers
are generation failures, never task-mismatch evidence. Model/schema failures remain
operational outcomes with their own category. Native verified task provenance and
evaluation-family isolation remain unchanged.

[The teacher](prompts/rollout_scalable.md) discovers actual source and callers, edits
from visible source and constructs executable checks after API inspection. Identical
before/after assertions are encouraged; a successful visible behavioral check after
the final edit is mandatory. A failing baseline is not mandatory when unavailable:
the controller still verifies actual required native F2P/P2P twice for both patches.
No native labels or outputs enter teacher or compressor retries.

[The compressor](prompts/compression_actions.md) selects original action indices,
retains distinct supporting source reads, exact-edit dependencies, real checks and
error recovery, and replays unchanged arguments from clean base. It cannot invent
observations. New Python regression tests absent from the pinned snapshot and
temporary Python checks may remain in the action sequence, including their creation
and execution dependencies. Existing tests, test configuration and symlink aliases
never receive this permission. They remain outside the verified production patch.
The independent audit recomputes permissions from the immutable snapshot and actual
original ledger. A bounded literal shell protocol recognizes quoted `cat` heredocs
under `/tmp` and literal Python read/replace/write updates in execution order.
Check creation and updates are retained as dependencies; unknown mutations invalidate
stored script evidence. Future code cannot qualify an earlier command. Temporary
setup actions remain mandatory even when a shell wrapper masked their failure.
`compression_command_errors=True` additionally rejects new replay command failures,
including nonzero exits and masked Python/Git errors; independent audit repeats the
comparison against the unmodified selected original action. This does not interpret
arbitrary shell programs or certify a check's semantics. OCI/containerd manifest identities must derive from the pinned archive
and its original configuration digest; an arbitrary image tag never establishes
environment equivalence. Reconstructed intention/final prose is excluded from student targets
deterministically; originals and selector prose remain diagnostic artifacts. This
is action SFT, not distillation of private reasoning. It removes a source of hindsight
and inaccurate summaries without dropping the actual investigation. Two fresh
[automatic reviews](prompts/actions_review.md), independent lineage/usage/native
audits and Gemma limits/masks gate export. Reviews are fallible and no absolute
semantic guarantee or student benefit is claimed.

Version6 audit writes `sft-approved.jsonl` and `automatic-approval.json` from records
that pass the full automatic audit. There is no per-record human selection. Manual
inspection calibrates diagnostics and improves shared code/policies; it does not
change research outcomes or select export IDs. Actual positive/negative model and
replay gates precede a separately frozen identical100-task comparison. Preserve
historical exports/holds and unsuccessful retries; count all fixed IDs and costs.

`eligibility_citations=line_ranges` is a separately registered citation encoding:
the judge selects inclusive one-based issue/patch line ranges, and code extracts
the unmodified contiguous evidence. The independent audit repeats extraction from
the actual provider answer and validates the exact effective request. This avoids
model-added ellipses and joined quotations without weakening exclusion criteria or
treating an invalid judgment as acceptance. The legacy `quotes` mode remains the
default for old configurations. These modes must not change inside a frozen run.
Grounding compares repository-relative paths and their canonical `/workspace/`
forms as the same source. This comparison preserves original executed arguments;
it does not follow symlinks or grant scope to another absolute root or `..` paths.

A separately registered revision may use `navigation_policy=source_grounded`:
reading an issue-identified source location directly is permitted; successful search
is not a compulsory predecessor to every read/edit. Literal visible edit anchors,
relevant interface context, executable behavior checks and native verification still
apply. The default `search_first` retains historical configurations. Actual bounded
shell readers (`cat`, `sed -n`, `head -n`, `tail -n`) can ground edits when a literal
workspace path and unambiguous observed output bind the excerpt. A unique observed
marker separates earlier command output. Ambiguous commands, failed reads, external
paths and nonadjacent line gaps do not grant visibility; shell reads alone do not
grant whole-file overwrite permission. Producer and independent audit use the same
frozen declared navigation mode. Revised eligibility, rollout, compression and review
prompts are a bundled candidate requiring fresh actual gates and fixed-cohort evidence.
Raising the student action ceiling to60 keeps32K context/sequence,8K generated and
360 estimatedL4 seconds; none of those budgets follows from action count alone.

`prompts/student_actions.md` is the public60-tool action policy for the separately
registered grounded revision. It permits real bounded before/after and correction
checks and new regression checks absent from base, requires observed edit anchors,
and removes the inherited one-check and forced unread-edit instructions. Teacher
and student permissions must match the actual demonstrations; pin both effective
policies rather than silently rewriting earlier trajectories.

`structured_output=json_schema` constrains actual stage responses to their declared
JSON schemas through the serving API. Eligibility paths and citation ranges derive
from the actual immutable diff/issue; compression indices derive from the real ledger,
with an action ceiling and empty reconstructed prose. The independent audit recomputes
the exact wire schema and effective messages. It still checks span order, literal
extraction, increasing indices, complete omissions, requirement coverage and semantics;
valid JSON alone is not acceptance. `json_object` preserves historical configurations.
`compression_preflight=true` proves a lower bound from mandatory original observations,
checks/recovery and final submit before calling the compressor. If it exceeds the
student ceiling, retain the successful original, record the budget failure with zero
compressor calls, and request a fresh more efficient teacher execution using only
public source/check/budget feedback. No essential action is silently removed. Missing
actual final submission is also a recorded preflight failure, not a fabricated action.
These mechanisms require actual schema/backend and complete fresh replay/native/audit
gates before a separately frozen full-cohort comparison.

`guarded_file_tools=true` is a separately registered public tool contract. File
tools refuse writes to test, configuration/dependency and external paths through
the actual SDK budget, recording the real policy error and its recovery. The same
guard executes for teacher and fresh replay. It uses public path rules, never
withheld test identities or reference paths. The original unfiltered workspace
diff is retained and independently hashed/checked so persistent protected shell
writes cannot disappear behind the SDK's submitted-patch filter. Original successful
out-of-scope writes fail before compression. This guard is not a shell security
sandbox: semantic action review and clean native verification remain required.
The guarded public policy creates separate checks under /tmp with literal heredocs;
older new-test permissions remain frozen in their original runs.

`guarded_source_edits=true` additionally refuses an edit anchor absent from actual
preceding same-file read_file observations. The counted SourceNotObserved result
changes no file; recovery requires a real read and a new action. Adjacent observed
line windows and actual successful replacements can establish visibility; private
patches, summaries and nonadjacent gaps cannot. Teacher, replay and independent
audit use the same declared guard. It requires guarded_file_tools. This contract
does not automatically establish the semantics of a new whole-file write.
`teacher_student_budget_guidance=true` supplies actual student limits at the start
and an80% sequence planning target; teacher solve caps remain unchanged. Whole real
observations cannot be cropped later to fit. Compressor input includes the actual
final submission as an essential terminal index. These separately registered changes
require fresh real gates; CPU tests alone do not establish collection yield.
`compression_command_preflight=true` also records mandatory commands observed
exceeding the student watchdog and requests a fresh bounded execution before any
compressor call. It preserves the complete original and public timing evidence;
past timing is not a guarantee of future replay or L4 timing. It does not rewrite
commands, remove meaningful failed checks or raise the student watchdog.

## Historical human-approved export

After the exact registered independent audit completes, manually inspect every
automatic acceptance. Store one `manual_causal_trace_review_v1` JSON decision per
ID in the experiment's `artifacts/manual-quality-review/`: include complete review
scope, findings, attempts and SHA256 of the inspected `sft.json`, `tools.jsonl`,
`evidence-plan.json` and `patch.diff`. A held example requires a reason. Semantic
approval remains `approve_pending_complete_audit`; it does not alter producer data.

Run `python -m scripts.trajectories.curate --root ROOT --reviews REVIEWS --output OUT
--experiment EXPERIMENT` from the repository root or a separately registered analysis
snapshot. The reusable curator refuses incomplete outcomes/audits, missing or changed
manual evidence, foreign identities and empty approved exports. It creates a separate
`sft-manual-approved.jsonl` and `provenance.json` only for records passing both checks.
The provenance retains all human decisions, honest planned denominators, audit/run
hashes and total provider cost including unknown usage. Automatic records, audited
exports and held originals remain unchanged. This prepares data; it does not train
or certify student solving quality.

## Historical three-stage collection

The user requested `mode=reference_rollout`, `version=teacher_factory_v4` after the
semantic review of the96-record reconstruction export. The old reference catalog
remains reproducible, but it is not the current producer for full solver training.
The new mode has three stages:

1. **Alignment judgment.** GLM receives original issue, production diff and actual
   full base content of changed files. It enumerates quoted issue requirements and flags unrelated or
   missing behavior. A proposed public-API check runs unchanged in separate clean
   base/fix environments, without the evaluator test patch. It must demonstrate at
   least one unmet base requirement and all requirements passing with the fix.
   Setup failures do not qualify. Up to three proposals may repair a public check
   using only its actual public errors. A separate confirmation rechecks the
   unchanged assertions and observations before acceptance; hidden test feedback
   is never supplied. Cosmetic changes alone do not establish misalignment.
   Unclear, incomplete, unavailable or mismatched tasks are skipped and retain the
   original100-task denominator. This model judgment cannot guarantee correctness.
2. **Actual privileged teacher rollout.** The production patch is a private hint in
   teacher instructions. The teacher uses ordinary tools for repository search,
   source reading, diagnosis, implementation and the unchanged before/after public
   check. There is no literal action catalog or shell patch application. Supporting
   caller/default/export/fallback context and genuine recovery remain observable.
   The final patch need not match reference bytes; it must satisfy both public
   requirements and two independent native verifications. Private reasoning is
   retained for audit/cost but is not supplied as student rationale to compression.
   ADK resolves the original policy placeholders once through an instruction provider,
   then appends the private source/check literally. Braces in patches and scripts
   must not be interpreted as session variables or silently substituted.
3. **Evidence-preserving compression.** GLM receives the entire real tool ledger,
   issue requirements and verified final patch. GLM selects original action indices
   in causal order and writes pre-action intentions; a deterministic compiler copies
   exact actual tool arguments. It cannot invent commands, pair the wrong argument
   with a lineage index, merge edits or manufacture observations. Every original
   action is retained or classified as an omitted duplicate/detour/superseded action.
   This is selection from a genuine agent execution, not the legacy gold-hunk
   catalog. If unmodified necessary actions cannot fit, preserve the original and
   reject instead of constructing a misleading shortened solve.
   First successful search, first/final validated public checks and genuine
   intermediate failures remain unchanged. Redundant successful middle checks
   may be omitted with reasons. Coverage uses the same original action indices
   throughout; the compiler derives compact positions. Coverage maps account
   for each original requirement. Mandatory original indices are explicitly supplied
   to the model and checked by the compiler; rejection identifies any missing indices.
   Student source edits must belong to the final production diff, avoiding retained
   test/scratch modifications that the submission filter would silently omit. The
   native tool environment sets Git grep to one thread to avoid observed container
   PID exhaustion; command text remains unchanged and results are real.
   Fresh base replay obtains all observations again, checks
   visible exact edits and the original behavior transition, then undergoes semantic
   review against the complete original ledger, two native verifications and Gemma
   encoding/budget audit. The independent auditor binds that complete review input
   to the actual original and replayed records. Native verification and causal
   teacher qualification are counted separately. Every pre-action intention also
   receives a separate review with only the original issue and preceding replay
   observations. The final summary has a separate review using only completed
   replay observations, excluding omitted original steps and native verification.
   Detected pytest/unittest failures preserve the investigation through the last
   actual test recheck, including failures hidden by shell pipelines. The pending
   result and all future actions are withheld from each pre-action
   review; a plausible future success is still unsupported. The independent audit
   recomputes each prefix and its provider verdict. If complete
   evidence exceeds teacher context or essential steps cannot fit student limits,
   preserve the original and reject compression; do not silently discard records.
   Actual original tool errors retain their subsequent recovery. Replay may continue
   only a non-timeout error with the original selected action's error type; unmatched
   failures still reject. Failed edits do not update the visible-source model. The
   auditor independently recomputes this error allowance from original lineage.

Maintained stage prompts are [alignment](prompts/alignment.md),
[teacher rollout](prompts/reference_rollout.md),
[evidence compression](prompts/evidence_compression.md) and
[executed-trace review](prompts/trace_review.md) and
[pre-action causal review](prompts/causal_prefix.md). Copy them into the frozen policy as
`judging/alignment.md`, `teaching/reference_rollout.md`, `compression/evidence.md`
`compression/review.md` and `compression/causal.md`; all five are required by cohort preparation. Source,
policy and config revisions require new immutable inputs. Actual GLM/native gates
must exercise accepted and rejected cases before a full research collection starts.
A semantic model verdict and deterministic replay establish collection gates,
not improved Gemma solve quality or permission to start training.

### Prefix-only annotation revision

Version5 with `rationale_mode=prefix_only` separates action selection from annotation.
Its conservative selector also protects the first distinct successful file
observation for every displayed path/range/content, including caller, documentation,
test and settings context. This includes `read_file` and common shell source-display
commands such as `sed`, `cat` and `git grep`; pipeline-only test summaries are not
file excerpts. A later byte-identical duplicate may be removed. A
post-edit success does not substitute for supporting source understanding. This
revision may reject long originals that cannot retain those reads within limits.
It also retains observed Python tracebacks, Git fatal stderr diagnostics, nonzero
command exits and subsequent recovery even when a shell pipeline masks an error.
This conservatively preserves logged exception evidence too; it does not infer
that every displayed traceback terminated the process or recognize every shell error.
The unchanged selected tool arguments execute on fresh base first. A separate writer
then receives only the original issue, preceding fresh observations and the pending
action's name/arguments for each intention. It cannot see the selector's prose,
pending observation, future actions, reference patch or private teacher reasoning.
The final-summary writer receives only the complete fresh ledger. This is causal
post-execution annotation, not a claim that the original teacher wrote those words
online. The writer returns at most400 characters per local intention and1200 for
the final, without repeating the complete diagnosis at every read. Exact schema
examples and factual evidence checks constrain names, values and comparisons.
[The writer policy](prompts/prefix_rationale.md) is frozen as
`compression/rationale.md` for this revision.

Original selector plans/messages remain separate artifacts. Only explanatory text
changes; action order, arguments and all observations remain intact. Every writer
request and answer is costed, and the independent auditor reconstructs the exact
allowed prefix and annotations from provider journals. Existing semantic, prefix,
native and Gemma budget/mask checks still apply. Restricted inputs reduce hindsight
exposure but do not guarantee factual prose; final manual review remains mandatory.
CPU behavioral checks and separately frozen actual GLM/native/audit execution are
complete. These diagnostic replays prove mechanism execution, not fresh collection
yield or complete semantic qualification. Manual inspection still holds annotations;
details and incremental costs belong in
[experiment350](../../../experiments/2026-10-11_350_glm-literal-rollout-quality100/experiment.md#collection-cost-and-follow-up).
A complete actual manual compatibility gate and new immutable research registration
are required before full collection; the completed version4 campaign remains unchanged.

## Inputs and execution

The [campaign controller](campaign.py) owns a separately frozen collection, checks
its registration before inference and after workers finish, repeats the independent
audit, and writes the final experiment report. Invoke
`python -m scripts.trajectories.campaign --experiment <experiment> --diagnostics <state>`
from its frozen source; `--preflight` verifies registration/service without inference.
It prevents duplicate launches, retains interrupted usage, and evicts only completed
owned-daemon image aliases not needed by a pending task. Shared archive pointers and
native environment identities stay pinned. Final automatic approval precedes stopping
the owned inference server.

Use an accepted native release containing sanitized solver tasks, base-only
snapshots and separately stored evaluator evidence. Freeze source/config hashes,
owner-family exclusions, licenses, image IDs, policies and 100 task IDs before
teacher inference. Never reselect IDs by results. Actual model/action replay
fixtures gate each registered implementation before the full collection; fixture
observations and cost stay separate from research outcomes.

Workers record terminal checkpoints even when container cleanup raises, preserving
any earlier error and the candidate verdict before cleanup. Cleanup failure rejects
export rather than silently losing the outcome. For a historical exited controller
without a checkpoint, `python -m scripts.trajectories.finalize` accepts only a
separately pinned incident registration proving the exact frozen task, container and
cleanup traceback. It appends the single missing operational outcome, preserving
existing artifacts and unavailable verification/time as unknown; it never reruns the
solver or overwrites results.

Repository checks use Python 3.13 with `uv run --locked`. Live ADK execution uses
the pinned official Python 3.12 evaluator environment and its SDK. Transformers
5.13.1 is declared in the `trajectories` extra. The native environment archives use
a configured local Docker socket, immutable images, no network, no host credentials or
evaluator mounts, a read-only root and an unprivileged writable workspace.

CLI entry point: `python -m scripts.trajectories.collect`. `prepare` requires
`--release`, `--output`, `--config`, `--policy`, and the evaluation metadata
`--exclude-manifest`. `run --output PATH --limit 5` executes the fixed initial gate;
`run --output PATH` resumes remaining IDs; `export --output PATH` rebuilds the
current SFT export. A full run automatically audits the completed export.
`revise --parent PATH --output NEW_PATH --config FILE --policy PATH` retains exactly
the parent's IDs and pinned environments while freezing a separately registered
implementation. `audit --output PATH --require-complete` independently checks
artifact hashes, repeated verdicts, real observations, budgets and loss labels,
then writes `sft-audited.jsonl` and cost/reserve diagnostics. Use the registered
source snapshot for research runs and pin additional audit code before execution.
`python -m scripts.trajectories.report --output PATH --experiment PATH` records
actual outcomes and costs in the experiment. Its `--require-complete` mode requires
every planned outcome and the completed export audit; pending cases retain their
denominator. Report code is separate from the frozen inference producer.

Audit version2 binds every SFT action, intention and observation to the compact
plan and fresh execution ledger. It recomputes both native verdicts from their
JUnit files, checks patch/evidence hashes, reconciles provider summaries against
request/response journals, and recomputes stored budgets and loss labels. When
this audit is added to an already running collection, pin its separate analysis
source before use; keep the frozen inference source unchanged. The final export
must pass the stricter audit after the controller's original automatic audit.

## Isolation and acceptance

In blind mode, the teacher receives the original issue and clean base only. The compressor sees
observable successful execution and saved reasoning. Plans may contain intentions,
tool names and arguments; observations are forbidden. Withheld tests, expected
values, native test labels and reference patches remain in the independent
controller/verifier. Failed verification never supplies hidden outputs to retries.

On2026-10-10 the user explicitly authorized `mode=reference_guided`: the offline
GLM planner receives the original issue, the correct production patch and real
base-source excerpts. It selects literal patch-hunk actions and writes concise intentions, without a blind
solve or mandatory long-trace compression. The private attachment and private
reasoning never become student messages. Withheld tests, expected values and
verifier exceptions remain controller-only. The prompt is maintained in
[reference_guided.md](prompts/reference_guided.md), copied into the frozen policy.

The controller compiles literal source reads and exact replacements from the production
patch. GLM selects required action IDs and supplies brief intentions; the compiler
expands them into the unchanged official tool schemas. It does not rewrite tool
observations. This prevents malformed JSON code literals and guessed `old_string`
content. Source-grounding comparison respects the official read tool’s displayed
line boundaries and omitted final newline; stored observations stay unmodified.
Reference-guided plans must read existing source before edits, use actual source
tools, preserve every target file's contents and end with submission. A single
optional `git diff --check` avoids setup/test loops; native behavior checks occur
independently. Shell patch shortcuts are rejected. The reference itself and the
fresh replay each pass two native verifications. Export lineage labels privileged
teaching explicitly; reference verification and reconstruction yield are never
reported as blind teacher pass@1 or Gemma solve rate. This mode retains the same
student caps and fixed cohort. Provider requests use an explicit GLM `low` effort
and a32768-token response cap; private tokens count as factory cost, not SFT targets.

Both original and replay patches must pass two clean native verifications with
all predeclared FAIL-to-PASS and PASS-to-PASS behavior retained, no missing tests,
new skips or runtime errors. Test/config changes and empty patches reject export.
Actual replay failures and budget diagnostics may guide another compression.
Original long traces and every rejected attempt remain available.

Version2 uses 16384 output tokens per teacher call and ADK context compaction at
64000 prompt tokens. The summarizer includes actual function calls and results,
has an8192 output cap, and shares the audited provider client. The immutable issue
is also present in the effective teacher instruction. Provider requests are
journaled before execution; unanswered calls remain unknown cost.

Legacy blind compression includes the independently verified final patch and actual
ledger without duplicate prompt history. Its oversized-input fitting selects whole
unmodified records and records omitted indices. This is not used by the new
reference_rollout mode, which rejects oversized complete stage evidence. The full original remains
available. Failed compression or changed behavior still rejects export.

The pilot permits up to three teacher attempts and four compression attempts per
successful teacher. Export selects the first passing replay per task. Report
first-attempt success, any-attempt success, compression retention and export yield
with the full planned denominator; retries are not pass@1.

## Student budgets and SFT representation

Configured compression targets are independent: maximum context, serialized
sequence, total generated tokens, tool calls, turns, per-command watchdog and
estimated L4 time. The pilot targets 32768 context/sequence tokens, 8192 total
generated tokens, 28 total tool calls, 60 turns, 60 seconds per command and
360 estimated L4 seconds. These are chosen research targets, not organizer rules.

Gemma's real local tokenizer and chat template serialize tool arguments as objects
and concise intentions as `reasoning_content`. Tokenization counts `input_ids`,
including full policy, task, declarations and observations. Export contains
messages, declarations, provenance, actual token IDs, labels and a loss mask.
Only assistant intentions/actions/final responses have targets. Real observations
remain masked even when the Gemma template embeds them inside a model turn.

The pinned Gemma template emits native reasoning only on tool-call messages and
strips thought markup placed inside ordinary content. The serializer retains final
`reasoning_content` as its original separate field. For prefixes containing final
reasoning, `apply_gemma_template` supplies a template copy with the single tool-call
restriction removed from the existing thought-channel branch. It preserves the
last-user guard, all other template text, actual channel/token IDs and original
message fields; it never changes installed tokenizer files. An unfamiliar or
ambiguous template refuses. Context counting, loss-mask construction and independent
mask audits use this same declared adapter. Its output is a local serialization
profile, not claimed byte identity with the unadapted template. Historical exports
and their verdicts are not rewritten or requalified.

The L4 estimate uses `0.0289 × output + 0.00069 × new_prompt + 0.000055 × prompt`
plus actual replay tool time. Teacher/compressor costs are recorded separately.
For the 12-hour/120-task objective retain 7200 seconds reserve; check aggregate
estimated cost rather than treating a per-task ceiling as a runtime certificate.
H200 measurements and successful deterministic replay do not certify L4 inference
or prove that Gemma can reproduce the solution.

## Artifacts

The collection root owns `manifest.json`, `config.json`, sanitized `tasks.jsonl`,
`policy/`, pinned `solver/snapshots/`, controller-only `evaluator/`, per-task
`artifacts/`, `status.json` and `sft.jsonl`. Provider JSON is losslessly compressed
and retains complete requests, responses, reasoning, tokens and wall time without
credentials. ADK events, actual tool results, source patches, compression plans,
replay observations and independent verification logs are separate artifacts.
Keep bulk data on the node and synchronize only code and compact research evidence.

Unknown benchmark or teacher pretraining overlap remains explicit. The isolation
claim is limited to declared evaluation owners and conservative public benchmark
exclusions. No unseen-repository quality claim follows from this pilot.

## Prospective private action guidance

The completed [373 comparison](../../../experiments/2026-10-16_373_typed-construction-quality6/experiment.md)
retains reference-guided patch capacity but rejects static construction/public
continuation as the current collection winner. The new diagnostic-only
prospective_action_guidance_v1 is implemented in [action_guidance.py](action_guidance.py)
and [action_guidance_rollout.py](action_guidance_rollout.py). The new actual-tokenizer
CPU route completed before the [374 comparison](../../../experiments/2026-10-16_374_prospective-action-quality6/experiment.md),
which rejects this advisory version as the collection winner. Qualified yield and
student benefit remain unestablished.

One actor starts from the clean base in one existing NativeSandbox/SDK context.
Before each actual action, a separate private guide receives the original reference
and the actor's current complete public prefix. It proposes exactly one existing SDK
function call and does not execute it. Its original provider response, reasoning,
content, ID and cost remain private. Only the proposed function name and original
bounded JSON-object argument string enter a temporary actor system addition. The
actor receives no separate reference artifact or guide rationale; the action may
contain reference-derived production code. This is declared privileged action
conditioning, not public-only generation or an information-leakage guarantee.

The guide sees no hidden tests, evaluator/native results, rejected attempts, critic
feedback or future observations. Assistant discourse is fallible context. The
[action guide](prompts/action_guide.md) and [actor](prompts/action_guided_actor.md)
policies mark proposals as prospective suggestions, never observations or proof.
The actor can follow, modify or ignore a suggestion and generates its own native
thinking and actual SDK action. Only that actual action dispatches. All original
actor fields, IDs, arguments and real observations remain in the public projection;
there is no builder path, omitted actor reasoning, reconstructed thought or fake
user/tool turn. A previous private suggestion is not appended to later requests.
After one real submit, the final request uses the original public prefix and actual
history without a new guide or temporary hint. No later tool action is allowed.

Actor completions have a common8192 cap, including native thinking, arguments and
final, with60 actor turns/SDK tools and the unchanged32768/8192/60s/360estimatedL4
student limits. At least64 actual native thinking tokens and substantive quality
remain required; final prose and synthetic filler cannot replace native reasoning.
Private guide costs are additional factory work: at most60 calls,2048 completion
per call,16384 total completion and120s per call, all including private reasoning.
The whole source attempt remains bounded by1800s. This extra guide budget makes the
comparison a system/cost comparison, not an isolated equal-compute prompt ablation.
Exhausted/unknown/truncated/malformed guidance fails without unassisted fallback or
response repair. Every partial request/response and its cost remain recorded.

The private ledger binds each proposal, exact actor request, original provider
message and actual SDK result. Independent audit recomputes every stage, separate
actor/guide ceiling and captured provider/SDK identity. Pure consistency accepts
self-supplied matching data; it proves neither trusted origin nor semantic truth.
The source-specific audit_guided_action_generation must be used, not the old static
hint or handoff auditor. Template counting retains the existing deep-copy GLM object
arguments and guarded Gemma final-native-thinking serialization profile.

[action_guidance_diagnostics.py](action_guidance_diagnostics.py) and its thin CLI
compare exactly fresh joint/full-reference versus prospective guidance on the first
one to six fixed source-order tasks, at most two attempts/task-method and two global
workers. Common actor cap is8192; candidate guide cap is separate16384. The first
complete student-budget/double-native source is fixed before any quality response.
Then fresh unchanged-action replay, encoding/masks/stop, double native and unchanged
public/factual checks run. Native-positive invalid/partial sources remain separate.
Every source/view stays permanently accepted=false/training_qualified=false, with no
SFT export or later promotion, even if every measured check passes. No ordinary
full-factory, eligibility, private-expert or future strict69/30 gate is waived.

Local tests use mocked HTTP/SDK/tokenizers and synthetic reasoning. Official frozen
CPU tests with actual serving tokenizers and source/provider/SDK/encoding audits must
precede a new real-model/native comparison. Freeze those technical results and a
fresh bounded experiment before inference.
This method supplies no training, full1000-scale, publishing or submission authority.

The diagnostic bound_action_guidance_v1 now implements a closed action-binding
profile in the same pure ledger/runtime and a separate thin comparison CLI. Its
official frozen CPU route completed15 data,14 installed GLM XML grammar/parser and
2 mocked-route controls, with6237 unchanged pins. Correct literal values including
embedded CRLF/Unicode survive native parsing; changed names/values and extra/missing
keys refuse in the tested forms. Required grammar permits multiple guide calls;
the runtime still refuses them. The named actor form refuses a second call.
Actual GLM/Gemma CPU context/encoding/masks/final106107 passed, with9 mocked HTTP
requests,3 mocked SDK calls and2 contexts. Official3.12.15 and serving3.12.11 Python
imported/executed; no actual model/native/SDK/task/fixture ran. A denied import-time
price-map request used the local fallback. These finite synthetic checks establish
neither model compliance nor semantic or training quality. Model/native behavior
remains unmeasured. Keep a private
reference-aware guide and an actor generating native thinking online from the exact
public prefix plus the current declared privileged action. Require the actor's actual
existing SDK function and type-preserving decoded argument values to match that
current proposal. Preserve the original guide argument string privately and all
original actor fields/public observations. A mismatch refuses before dispatch;
neither a guide response nor a rewritten actor call can execute. After actual submit,
the final request remains unhinted and no later tools are allowed.

The private guide request uses required strict calls on the existing SDK functions.
The actor request names one existing function and narrows a private declaration to
per-argument value enums, all proposed keys required and no additional keys. Original
arguments first validate against the original SDK schema; only inline schemas are
supported, with no schema-reference resolution. Boolean/number/string values are
compared with type-preserving JSON serialization. Original public declarations and
advisory v1 defaults stay unchanged. Its real serving grammar, full-context counting
and original response parsing require fresh frozen CPU proof before inference;
support must be measured rather than assumed. Public/exported SDK declarations, source and
student limits, genuine thinking>=64, final106107, observation masks and admission
gates stay unchanged. Do not supply reference text, guide rationale or critic/native
feedback to the actor. No old path becomes an input or receives a new qualification.

This trades free actor action choice for action-conditioned online reasoning. It
could preserve literal patch details and reduce repeated exploration, but may teach
less independent action selection or yield rationalization. Useful diagnosis/check
interpretation/correction must still be assessed; forced tool syntax does not prove
genuine or correct reasoning. New frozen source/provider/SDK/budget/route proof and
a separate fresh comparison are required; no semantic or student gain is established.
Local mocked controls do not establish actual serving grammar support or genuine
model reasoning.

The fresh [375 comparison](../../../experiments/2026-10-17_375_bound-action-quality6/experiment.md)
closed all12 outcomes and independent audits. Joint6/6 complete budget/native sources
versus4/6 bound, replay/native6/6 versus3/6, full measured checks0/6 both. All896 calls
are known. Four live actor boundaries change literal whitespace despite named-strict
requests; runtime refusal preserves the original action constraint. Accepted binding
does not align rationale with execution: current private enums are narrated as public
facts, earlier argument histories are misdescribed and intended next reads can differ
from bound reads. Matching original/replay timeout and critic scope/input errors stay
separate from those real gaps. Do not retry the same profile or repair its records.

The next diagnostic-only profile, json_action_guidance_v1, is implemented in
[action_wire.py](action_wire.py) and the shared action-guidance runtime and driver.
The first frozen official CPU study completed all24 data controls, then stopped
when its exact actor edit body was unexpectedly refused by the JSON grammar.
Five preceding guide-format controls matched;16 later format controls, the native
reasoning-parser control and all three mocked routes remained unstarted. Its6241
pins stayed unchanged. Preserve that failed study and its raw expectation. No model
or native task ran. A new private schema representation now binds each argument value
separately, with required original keys and closed extras, instead of a whole-object
const. This retains the exact runtime typed-value comparison without rewriting actor
JSON. The new source24 CPU study completed six construction/refusal controls,
all16 required actor-format expectations, native reasoning/JSON parser separation
and three mocked routes with actual GLM/Gemma context, encoding, masks and106107.
Its6246 pins stayed unchanged. A new exploratory compact-inner-object control
accepts under the whole-object-const representation and refuses under per-key
default-spaced formatting. This supports a finite lexical-format boundary; the two
exploratory results were not required gates and do not requalify the failed source23
expectation. The completed24 data/five guide-format controls are linked without
rerunning their helpers. All CPU thinking, usage and results are synthetic;16 mocked
HTTP requests and six mocked SDK actions establish no real model/native quality,
source authenticity, collection yield or student benefit. Fresh registered method
research remains necessary; ordinary full-factory admission stays unqualified.
It uses an explicit JSON response schema to parse one actual actor-selected existing
SDK function/typed argument object. The guide never executes.
An execution branch must contain the actor's own complete function/argument values
matching the current proposal; never fill missing actor arguments from the guide,
trim strings or dispatch a guide response. A separate explicit branch may choose an
existing read_file call to obtain missing public evidence before acting. This is a
predeclared choice, not an unassisted fallback or a new generic solver tool. All actual
SDK execution remains in one existing NativeSandbox/context.

The guide emits exactly function and arguments. The actor emits exactly operation,
function and arguments, with operation execute_proposal or read_public_source.
Both requests omit native tool declarations/choice and carry an explicit JSON-schema
response format. Private guide input includes the original SDK declarations; actor
input includes only its current proposal, temporary policy and read_file parameter
declaration alongside the complete public prefix. The execution branch constrains
each proposed argument value, requires every original key and closes extra keys;
the read branch uses the original public
read_file schema. Private inline SDK schema copies translate nullable, close unknown
properties and require actual JSON integers rather than integral floats or booleans.
Original public declarations remain unchanged. Schema references, duplicate JSON
keys, nonfinite numbers, extra framing fields, prose/fences and incomplete responses
refuse before dispatch, with no extraction or retry.

Captured decoded provider objects and their original structural content strings stay
private, alongside the phase ledger. This does not claim raw HTTP transport-byte
capture. Native reasoning/reasoning_content is preserved verbatim; conflicting or
non-string native fields refuse. Missing native thinking remains missing. A JSON
reasoning field is invalid, and neither JSON call framing nor final prose can become
thinking. The actual actor frame deterministically supplies its SDK function and
arguments, with a response-derived call identity; structural content becomes empty
in the public SDK message. This declared call-wire projection is not ordinary-content
byte identity or proof of source authenticity. No ordinary generated prose is silently
discarded: nonfinal prose refuses, and the real post-submit final remains ordinary
content. An action frame cannot replace that final. Final generation is unhinted,
with final106107, no later tools and masked observations. Actor8192 actual completion,
additional guide16384/2048 per call/60 calls,60 actor turns/tools and every original
student budget/native-thinking gate remain unchanged.

Guide/actor policies must distinguish a current private proposal from earlier actual
arguments, avoid private-schema/reference/history narration and unshown provenance,
and explain the actual next action. Public-read deferral should let the actor obtain
grounding instead of rationalizing a premature mutation. This trades tool freedom and
additional guide work under declared conditioning; it proves neither independent
decision learning nor useful diagnosis. Freeze the full source/phase/wire/provider/
SDK/native-reasoning/budget contract, run a new official CPU proof, then register a
fresh bounded comparison before model/native execution. Strict future69/30 and all
other gates stay mandatory, with no old-record input/promotion or training authority.

The fresh [376 comparison](../../../experiments/2026-10-17_376_json-action-quality6/experiment.md)
and its independent audits are complete. Reject this profile as the collection
winner; exact action binding and native thinking preservation do not align rationale
with execution or establish supported reasoning. Public-read deferral can repeat failed
reads. The inspection also separates real private-context/action gaps from critic
overreading of attributed issues, hypotheses and action announcements. Future shared
review-input repairs require new frozen tests and the approved strict69/30 contract.
Every completed raw record stays quarantined; this profile is not integrated into
ordinary full-factory admission.

## Observable Codex demonstrations

[codex_demonstrations.py](codex_demonstrations.py) is a journal-only adapter for a
separate `observable_action_rationale_v1` research profile. The worker supplies a
concise public explanation in its original assistant `content` before its actual
SDK call. This is observable action rationale, not captured hidden thinking or
genuine native reasoning. The adapter rejects native-reasoning fields rather than
relabeling commentary or generating retrospective explanations. Its declared
character bound controls commentary length; it does not measure token budgets.

Create a journal with `new_demonstration`, binding the frozen task-packet hash,
agent run identifier, exact public system/user prefix and original SDK declarations.
Append the original whole message with `record_demonstration_action`, the separately
captured actual SDK result with `record_demonstration_result`, and the real final
answer with `record_demonstration_final`. Every append requires an external capture
reference and returns a new journal. The module contains no model, shell, Python,
SDK or filesystem executor. Existing NativeSandbox/SDK execution must supply real
observations; a worker summary of a command is not an SDK result.

`demonstration_view` verifies event digests, each complete preceding public prefix,
unique call IDs and one pending call/result binding. It refuses a further action
after `submit_patch`, a final before the actual submit result, empty finals and any
later event. Argument strings and original rationale/results remain unchanged;
duplicate JSON keys, non-object arguments and nonfinite numbers refuse without
repair. The existing SDK must separately validate the complete parameter schema.
These checks establish internal consistency only. Matching self-written JSON,
timestamps or capture references cannot authenticate an agent/runtime or prove an
observation, supported reasoning, absence of leakage or a correct solution.

`prepare_demonstration_review` requires a complete path and produces provisional
message-level loss choices: system/user/tool observations are masked, original
assistant rationale/actions/final are selected. This is not a tokenized SFT export.
Actual Gemma rendering, observation token masks, final106+newline107, complete
student budgets, complete provider usage and runtime accounting, independent action
replay, double native verification, provenance, terms/data rights and public/factual
semantic checks remain external and unpassed.
The native-thinking quota remains explicitly false; accepting a different rationale
profile would require its own declared contract. Every prepared research candidate
stays unaccepted, training-unqualified and ineligible for SFT export or later
promotion. The adapter has no admission or training path.

`codex_bridge` connects that journal to an explicitly supplied set of existing SDK
functions. Its private local socket accepts one original action message at a time,
captures it before dispatch, and records the actual SDK result separately. It never
offers an additional executor. A failed dispatch remains pending and blocks further
actions; a known result is preserved even if later accounting fails. A source guard
still requires displayed file content before an edit. The transport is a declared
Codex-to-SDK projection, not a claim that Codex used the native Gemma protocol.

`codex_local_session` owns one new sandbox/context, socket, selected-token budget
and final capture. Its explicit `preserve_safe_original_symlinks_v1` extraction
profile retains safe original symlink text after the standard tar data filter and
an additional original-target containment check. Default sandbox extraction stays
unchanged. The exact base commit, complete Git object isolation and clean working
tree are still required; no reset or dirty-base exception is used.

`codex_encoding` makes an explicit copy for the
`observable_action_rationale_to_thought_v1` serialization profile: move the original
pre-action explanation into the thought field so the pinned Gemma template renders
it before the action and observation. Preserve the original journal and final.
This never supplies missing reasoning. Bind the actual tokenizer assets, inspect
observation masks and supervise the real final106+newline107. Count the complete
serialized sequence and all selected generated tokens without truncation. Fitted
Gemma timing is separate from actual Codex generation time and usage.

`codex_capture` accepts one known child rollout with its exact parent and agent path.
It exports visible commentary/final messages, tool wire and reported usage only;
private reasoning and analysis channels are excluded. A matching journal does not
by itself authenticate model origin. Audit the visible host actions against the
declared bridge transport and preserve unknown usage. Shared-host tool capability
is a limitation even when the executed repository is isolated in NativeSandbox.

`codex_native_verification` runs evaluator-only base+withheld-tests and
gold+withheld-tests controls in fresh sandboxes, then tests the submitted production
patch twice fresh when those controls establish nonempty assertion F2P and stable
P2P requirements. Freeze commands and image dependencies before candidate feedback.
Collection errors, missing tests, new skips, protected changes and failed cleanup
remain failures. No private verification output is returned to the solving agent.
Native success does not certify the explanation or downstream learning benefit.

The optional private `git_apply_terminal_lf_v1` patch wire profile preserves each
original diff and binds a separate application copy that adds one terminal LF only
when absent. This matches the existing SDK's patch transport. Default `exact_v1`
keeps original application bytes. Neither profile repairs hunks, context, line
endings or candidate content; a truncated hunk still refuses. Every application
records original and applied digests. Preserve earlier exact-wire failures and
register a separate audit before using the framing adapter.

The optional private health profile `test_call_failures_v1` recognizes reached
pytest test-call failures such as TypeError, AttributeError and IndexError when
the identical test passes with the gold patch. Default `assertion_only_v1` retains
the historical behavior. Both profiles still require a nonempty FAIL_TO_PASS set,
clean gold, stable PASS_TO_PASS, complete JUnit, no collection/setup/import errors,
no process/resource failure, no new skips and two clean candidate repeats. Import,
memory and process-control exceptions do not become functional evidence. A changed
profile requires a separate registered audit; it never rewrites an earlier result
or grants training qualification.

Private verification can additionally set `collect_resources=True` to save Docker
state/limits and cgroup memory counters before and after each command, before owned
cleanup. An increased `oom_kill` counter establishes a cgroup OOM event; exit137
alone leaves the SIGKILL cause unestablished. The original command timeout flag is
retained alongside this diagnosis. Missing telemetry or JUnit stays a technical
failure. These reads are evaluator-only and add no solver tool or feedback.

A separately registered per-test signal timeout may bound a nonterminating test
body and report an ordinary failed test while preserving JUnit. Apply the same
body limit to base, gold and both candidates. A stage watchdog, missing JUnit or
OOM kill still fails health; changing a timeout never makes a killed run pass.

The opt-in `pytest_snapshot_reports_v1` JUnit profile handles one exact duplicate
format: an assertion failure followed by the same identity's known inline-snapshot
incorrect-value teardown report. Keep the assertion failed, retain the extra raw
report as evidence, and parse a separately hashed normalized copy. Original XML
is unchanged. Unknown duplicates, setup errors and unrelated teardown failures
still refuse. Default `strict_v1` keeps the original parser. This corrects report
identity accounting, not a test, expected value or candidate verdict.
