# Gemma 4 Developer Agent — research plan

Work order: **harness → prompts/skills → executable GitHub tasks → verified teacher
trajectories → Gemma training**. Mining and environment design may support early
validation; explicit user steering determines the current phase and allocation.

This plan owns research priorities and decision gates. Detailed validation is in
[cv_v2](../../skills/gemma4-developer-agent/validation.md), run registration in
[experiment_v2](../../skills/gemma4-developer-agent/experiments.md), and sources in
[the research registry](../../skills/gemma4-developer-agent/reference.md).
Measured run outcomes belong in [experiments](../../experiments/README.md).

## A — Establish and improve the harness

First complete the user-selected [no-LoRA sample baseline](../../experiments/2026-10-06_001_no-lora-sample/experiment.md),
copied from Andrey's `gemma_kaggle` agent. Preserve its prompt, tools, sampling and
evaluation YAML, including its unspecified seed. Record source hashes and local
wrapper/environment differences. The earlier unchanged organizer sample was stopped
by the user and is no longer a prerequisite for harness work.

Then reproduce complete public agents using their original harnesses, tools,
prompts, history and patch-selection recipes. Declare unavoidable substitutions
for Gemma and the local tasks. A prompt fragment or an ADK adapter is a separate
candidate and cannot establish the upstream agent's native result. Port the
validated methods to supported competition ADK after native measurements.
The public corpus is concentrated in a few repositories, so local improvements need
external repository validation. The detailed comparison matrix and retrieval contract
are in [optimization.md](../../skills/gemma4-developer-agent/optimization.md).

| Priority | Comparison | Hypothesis to test |
|---|---|---|
| P0 | Recovery and patch survival | Detecting repeated failures, revising hypotheses and preserving a valid diff recovers otherwise lost solves |
| P1 | mini-SWE thin loop versus Agentless stages | A small action loop or explicit localization/repair stages improve solve/time under common budgets |
| P1 | SWE-agent navigation/edit/error handling | Clear tool contracts and actionable errors reduce wasted actions |
| P1 | Lexical-only versus symbol/graph/test retrieval | Optional structured evidence helps enough tasks to justify its cost; lexical fallback covers asset gaps |
| P1 | Conditional analyzer and sequential review | Extra analysis pays for itself on ambiguous or cross-file tasks |
| P1 | Context and verification policy | Bounded reads, useful summaries and targeted tests improve completion without losing necessary evidence |

OpenHands, Qwen Code, OpenCode and live-SWE are additional native system candidates.
Reproduce first, improve second, then isolate component effects. Recovery is a research
priority whose frequency and solve contribution still require measurement.

## B — Optimize prompts and skills

Hold the harness fixed for initial comparisons: official/public policies, short versus
structured root/analyzer instructions, tool examples, recovery rules and skill
compression. Measure sampling/thinking variants separately. Joint search follows
isolated reproductions and interaction ablations.

Compare GEPA/MIPROv2 iterative search, gskill-style learned skills and CASD-style
static trace reflection when applicable. Match development data and total search,
reflection and rollout cost; log rejected candidates and ancestry. The
[prompt matrix](../../skills/gemma4-developer-agent/optimization.md#promptskill-matrix)
contains the implementation details. Optimize execution solve/time, not judge
impressions or patch similarity.

## C — Executable tasks and teacher trajectories

Build external validation alongside A+B. Freeze repo/fork/related-owner and duplicate
component pools before their tasks enter prompt search, trajectories or training.
Use diverse Python problem families and audit both functional execution and whether
the original issue specifies the behavior tested by the verifier.

Reuse ready collectors/builders and compare them on matched candidates. Scale from
accepted functional-task yield, diversity and build/verification cost. Priorities are
historical issue provenance, clean base, functional FAIL-to-PASS, regression tests,
leakage review and deterministic environments. Source choices are in
[data-tools.md](../../skills/gemma4-developer-agent/data-tools.md); task and trajectory
contracts are in [mining.md](../../skills/gemma4-developer-agent/mining.md).

After A+B freezes, compare exact teacher checkpoints on the same accepted development
tasks. GLM, Qwen and other source-reviewed candidates are in the registry. Choose by
verified success/hour, student-context feasibility and recovery coverage. Adapt the
frozen tools/prompts to teacher templates and record differences. Richer scaffolds
are separate ablations requiring causal action re-execution.

Collect observable actions/results and provenance, including useful prefixes and
verified continuations from student-produced mistake states. Long teacher reasoning
and environment-censored failures need explicit treatment before becoming targets.

## D — Gemma post-training

Pass base-lineage, tokenizer, masking and QAT+LoRA export/serving parity checks first.
Start with verified action/skill/trajectory SFT. Prioritize iterative student rollouts,
recovery distillation and outcome RL; compare preferences and process credit where
the data and resources justify them.

DPO/KTO, GRPO/RLOO/PPO, DAPO/GSPO, PivotOPD, Privileged Self-Practice, SWE-MILE,
expert consolidation, Hindsight Hint Distillation and Socratic-SWE remain controlled
branches. Self-play and surrogate environments need real-task execution controls.
The [training queue](../../skills/gemma4-developer-agent/training.md) defines their
mechanisms and limits. Do not force every method into one sequence.

## Decision gates

| Transition | Required evidence |
|---|---|
| Baseline → harness changes | Complete no-LoRA sample development evaluation with official outcomes and cost |
| A+B → mass teacher rollouts | Paired multi-seed selection solve/time benefit, external repository transfer, valid ADK package and sequential L4 replay with reserve |
| Accepted tasks → training | Frozen data lineage/pools, functional verifiers, leakage review and compatible verified trajectories |
| Training → finalist | Paired downstream execution and external_selection, compatible export and measured runtime |
| Finalist → submission | Configuration freeze, one registered final paired audit, independent external_blind confirmation and packaged replay |

Validation access and uncertainty follow cv_v2; protected historical pools retain cv_v1. Each branch registers a resource/time
budget and stop rule; retain the best validated configuration when a branch misses
its gate. H200 throughput alone does not establish L4 scoring fit. Check current
[official dates and rules](../README.md) before submission.

## Current completion status

Current human instruction,2026-11-04: compare original no-LoRA Gemma with the last
RFT+RL checkpoint in five fresh repeats each on the unchanged Andrey TUNE159.
[Experiment407](../../experiments/2026-11-04_407_base-final-five-repeats/experiment.md)
records the matched native protocol and nested confidence intervals. All repeats
are closed; the interval for final-minus-base includes0, so no advantage is
established. Further competition submissions remain stopped; new training has not
been launched from this result.

Current human instruction,2026-11-04: prepare the last completed RL406 checkpoint
for the human to submit manually on Kaggle. Training and final TUNE159 validation
are closed; the scientific closure audit remains pending. Use the final checkpoint,
not development-best selection. Further assistant competition submissions are stopped.
Package provenance and readiness belong to
[experiment406](../../experiments/2026-11-01_406_exact-online-rloo/experiment.md).

Current human instruction,2026-10-31: stop our task selection and train a new RL
candidate from Andrey's RFT checkpoint on his training tasks, retaining his validation;
then expand to all permitted training tasks excluding validation/protected families.
Selection404 was stopped by SIGTERM once2026-10-31T09:05:10Z:74closed originals,
43accepted,30semantic refusals,1context hold; owner/controller exited and are absent.
Retain interrupted costs and partial outputs. No selection controller is resumed.

Current human instruction,2026-11-01: verify the real native four-rank path, then
launch the corrected RL pipeline. [Experiment406](../../experiments/2026-11-01_406_exact-online-rloo/experiment.md)
registers1752×4 fresh attempts from original pi1,16-task update batches and unchanged
TUNE159. The real native four-rank update/reload and32k capacity gates passed. Full
owner entered once2026-11-01T10:12:59.779787Z; the contemporaneous RFT baseline
precedes automatic fresh online RL. Saved development results and closure status
are recorded in experiment406; do not resume405.

Current correction instruction,2026-11-01: implement the four audited RL405 fixes in
our maintained code. Exact-token capture/encoding, explicit rollout correction,
fixed-normalization RLOO/PPO and fresh small online updates are owned by the
[training component](../../src/gemma4_agent/training/README.md#exact-token-online-rl).
Implementation is complete. Local checks passed3989tests; Linux passed37new tests.
A five-response synthetic GPU control completed two fresh-policy updates, resumed
Adam and reloaded the single LoRA; a separate direct-serving control verified neutral
generation defaults. These are technical proofs, not SWE gains or a full native
multi-rank measurement. Next is a newly registered bounded NativeSandbox research
smoke before expansion. No automatic full retraining follows from engineering work. NativeSandbox, Andrey's validation and protected families remain
unchanged; old sources/observations/checkpoints are preserved.

Experiment405 prepares fresh pi1-initialized native RLOO/PPO: first32 training tasks,
then his1752-task train manifest; unchanged TUNE159 development validation and protected
owner boundaries. The operational source, accessible nv-t07 harness choice, approximate
PPO limitations and decision protocol are in
[training.md](../../skills/gemma4-developer-agent/training.md#rft-initialized-rl--human-instruction2026-10-31).
Owner v3 stopped before updates on native /tmp capacity. The human then explicitly
authorized a data-backed workspace correction and continuation. v4 uses only working
directories under /data/projects/ryzhichkin, checks80GiB initial/40GiB runtime capacity,
and passed official/serving CPU storage and socket proofs plus3961tests/3skips.
It retains17observations (1pass/3fail/13infra), censors3missing attempts and skips the
entered group. The remaining27pilot tasks receive108new attempts; no old owner or
observation is replayed. The same1752train/TUNE159 and rank16 RFT-initialized PPO plan
continue. Owner2525898 entered once10:02:49Z, servers ready10:06:07Z and native pool2536605
entered10:06:12Z. Actual new pi1 responses and data-backed worker environment are
observed. All108fresh pilot attempts closed:44pass/64fail, zero new infrastructure
errors. The encoder exported20trajectories from5mixed eligible tasks as38examples.
Three finite PPO updates completed11:11:17Z; initial/reference log probabilities
were bit-equal, the reference stayed frozen, and the single rank16 export reloaded.
TUNE159 closed58/159 for untouched RFT versus50/159 after the pilot (47both pass,
11baseline-only,3RL-only). This single stochastic development comparison shows no
gain; it is not paired RNG or a new blind test. The authorized1752-task round entered
11:44:42Z using fresh updated-policy attempts. It completed2026-11-01T06:40:37Z:
7008attempts,2799pass/4205fail/4infra;197tasks/720trajectories yielded1377examples
and86PPO updates. Final TUNE159 is52/159 versus58/159 RFT. No gain was demonstrated.
The final checkpoint was submitted to Kaggle once at direct human request
(submission57863744); its result is pending. Main-round independent closure audits
remain outstanding. Closed pilot cost, mask consistency and export audits are linked
in405metrics; interrupted earlier end-to-end cost remains incomplete. The15-minute
heartbeat monitors RL and stays quiet on unchanged healthy state.

The targeted2026 SWE review and earlier hypothetical200-task proposal remain in
[reference.md](../../skills/gemma4-developer-agent/reference.md#executable-swe-training-review--2026-10-31)
and training.md. Paper results do not establish Gemma compatibility or transfer.

Current completed smoke,2026-10-29: [403](../../experiments/2026-10-29_403_deepseek-single-random10/experiment.md)
disabled separate reference review under repository_review_v3 and closed all10 seeded
random originals:5accepted unchanged,2repaired candidates,1context refusal,1semantic
rejection after repair,1repair-not-possible. Zero task technical failures;67unique
costed responses,1228.360seconds. All10 original rows retained. Source21/code187cb598,
full local3932tests/3skips and official/serving proof preceded the single live entry.
Saved-data inspection and selected semantic review are closed. Original retention
recall and reference correctness are unmeasured; this random10 has no positive prelabels.
Keep the user-requested single-review mode. No full queue is authorized by this smoke.
Oversized complete-source input and repair-added hints remain observed limitations.

Current completed comparison,2026-10-29: [402](../../experiments/2026-10-29_402_deepseek-direct-retention8/experiment.md)
retained7/8 fixed exposed originals unchanged versus4/8 in401, with49requests versus121
and zero task technical failures. Zero repairs, no step/controller cap; closed343.287s,
owner/controller groups absent. Exact source audit and selected review are closed.
One PETL compatibility-related loss remains. Pre-commit's accepted reference also
retains nonadjacent same-package duplicates; the model identified this then deferred
to presumed gold correctness. Positive prelabels are fallible, all8 remain the
registered denominator, and7/8 is not a clean-task yield or population recall claim.
Full collection is not cleared. Next bounded improvement should address these two
judgment errors without adding more review stages; no further run is registered.

Current engineering instruction,2026-10-29: simplify review and remove fixed model
turn/tool-call limits. Implement opt-in repository_review_v2: complete core source
up front, two focused original reviews, optional targeted repository lookup without
step caps, and one repair attempt only for concrete findings followed by fresh
reviews. Preserve the original and partial assessments. Physical context/HTTP limits
and source isolation remain. This implements the new instruction; it does not
promote401 or authorize a full queue. Local engineering checks passed3921tests with3skips, including18new direct-review
cases, plus lint/format/types/docs and frozen split checks. Frozen source20 (63d4f9e4;379files) now passed official3.12.15 mocked full routes
and serving3.12.11 installed request/wrapper validation with393unchanged pins.
Original acceptance took2mock calls; repair took5; lookup completed beyond old caps
at34retrieval turns/137tools. All43mock requests and16initial original8 source-only
payloads passed exact wrapper checks; the latter3078–32055input tokens each retain
the full65536completion budget. No model or task execution occurred. Proof receipt
`direct-review-cpu-v1/completed.json` SHA6a37ffd8ca835f51039bb2672b3844ea9a16205daddc34c4e4ede5d2d59e3dd5
is technical evidence, not improved retention or pilot clearance. The subsequent measured
retention comparison402 is closed above; no full queue was launched. Component behavior and registration fields live in the
[curation README](../../src/gemma4_agent/task_curation/README.md).

The human-requested source20 smoke is now closed once in
`live-direct-review-controls-v1`: all three finite expectations passed. Good original
unchanged, vacuous assertion rejected, one-line repair accepted by fresh source reviews.
Controller exit0 in41.57seconds; all owned groups absent.26unique costed responses,
58580prompt/4515completion including2451reasoning; zero unknown, uncosted, non-success
or truncated responses. Selected saved-data review reconciled all26 request/provider/
conversation records with605unchanged pins (report405a7017ca45812d5738a7f34aecb8b02e000739ae9a5d64b429a44a2e4e1784).
Root read all decoded model messages and their short reasoning, complete synthetic
source/fixtures and repair. Lookup resolved premature missing-fixture speculation;
final findings were consistent with the finite cases. Some duplicate findings and
an overstatement of equality as universal type proof remain; not every rationale is
certified. No task execution, full source-observation replay or corpus-retention claim.
Good/negative cases used6calls each, repair14; no artificial turn/tool limits or
controller deadline were added. No old answer was reused or run retried. No inference
is active. Next evidence should be a fresh original-retention diagnostic, not a full
queue. The earlier401 retention result remains unchanged.

Current human priority,2026-10-29: preserve suitable originals; repaired additions are
secondary. Directly authorized [401](../../experiments/2026-10-29_401_deepseek-original-retention8/experiment.md)
measures unchanged source19 on8 prospectively source-reviewed positive controls with
retained native verification. Zero repairs; every nonaccept counts as operational
loss and receives source adjudication. No prior curation verdicts select the controls
or enter new model messages. This diagnostic does not clear full scale;8cases cannot
establish near-perfect corpus retention. Now closed:4/8 accepted_original,4/8
review_budget_exhausted,zero semantic rejects or technical failures. Original records
are preserved, but half the selected controls are absent from the accepted export.
Source replay and selected inspection are closed. Full collection is not cleared.
Next work is simple explicit finalization and source-grounded stopping, followed by
new registered retention evidence; raising the cap alone is unproven. See401 for
sampling limits, costs, reader-v1 failure and corrected replay. No inference is active.

Current gate,2026-10-29: the human-requested test of repository_review_v1 is closed.
Source19 (db9c2106) passed official mocked routing and corrected installed-wrapper
proof; the initial proof-script mutation failure remains. Two live synthetic controls
passed26 costed calls with fixture lookup and a real one-line repair. Original-task
[400](../../experiments/2026-10-28_400_deepseek-repository-pilot2/experiment.md)
closed two development-exposed rows in86seconds: Django accepted_original and Kon
review_budget_exhausted. All29 real calls costed, zero technical failures; exact-source
and native-history audit passed. Selected inspection found the accepted Django issue
still contains the exact solution recipe. Kon spent12 calls reading without a final
decision; the session never refreshes its remaining-call counter or reserves a final
submission. Do not broaden. Keep repository tools and address disclosure separation
and stopping behavior with simple targeted changes. Full queues and399 remain stopped;
no new inference, training, model switch or automation resume is active. Outcome details
and evidence hashes belong to400.

Historical authorization (superseded by the stop),2026-10-27: launch the new simplified pipeline on all4812 eligible tasks. Register [397](../../experiments/2026-10-27_397_deepseek-simple-corpus4812/experiment.md) using unchanged frozen17, eight workers and the previously requested absence of an overall12-hour deadline. This authorizes a NEW full collection, not a restart of390/396, retries, training or altered semantic decisions. Finite checks and their failed one-repair acceptance expectation remain recorded. Keep automation paused after launch verification. Actual397 entry confirmed2026-10-27T08:41:15Z; owner732183/start65991080, controllers732807–732810, source17,14request journals at startup observation. Authoritative state now records the new running campaign; old390/396 remain stopped. No cohort outcomes claimed.

Current human request,2026-10-27: minimize technical failures with a straightforward verification/repair pipeline, without elaborate challenge forms or chasing zero error. Implement `simple_review_v1`: two reviews with plain problem/missing-context lists, existing deterministic repair checks, and fresh rejudge. Preserve all396 partial artifacts and technical failures. This authorizes engineering and bounded verification, not restarting390/396 or another full queue. Keep chat automation paused.

Simplified implementation is committed as `abffb7e2` and frozen in source17 (357files, manifest `0ea003a8a668e6418571ee8ef1e6f85dcec51b0d6085343b3cf1c7d344e43005`). Local checks passed3841tests with3skips, including25new route/boundary tests, plus lint/types/docs/split/precommit. Official3.12.15 full mock routes and serving3.12.11 decoder/context checks passed in `simple-review-cpu-v2`; an outer source-extraction hash typo prevented the earlier v1 registration and is retained separately. Eight fresh synthetic live requests completed with zero technical failures, all costs known (4992prompt,23595completion including22544reasoning). Bad tests and erased requirements were rejected; the practical good suite passed. The one-repair route produced a weak default-version-only test and was correctly rejected by fresh review, so its registered acceptance expectation remains FAILED. No retry or old-answer salvage. Selected saved-data review `118462e510a2b1b95dccf8326b9098494637868b459d35d05c7f4b7d133e0296` records all8decoded answers and the static guarded-constant counterexample; no task execution or corpus-rate estimate. Both live owner/controller groups are absent. Engineering is complete; broader error rate and repair yield remain unmeasured, and no full queue is authorized.

Latest override at2026-10-26T23:14Z: the human stopped396 because of technical errors and requested no further work. All owned campaign/controller processes are absent. Preserve partial artifacts, keep automation paused, and do not resume any queue or engineering without a new direct instruction.

Latest human override,2026-10-26 UTC: after pausing, the human directly requested a new overnight run on all4812 eligible tasks despite imperfect accuracy, then explicitly removed the proposed12-hour wall limit. [396](../../experiments/2026-10-26_396_deepseek-night-corpus4812/experiment.md) uses unchanged frozen16 with all existing per-task vetoes and budgets. Source17 unfinished changes are excluded. This is accepted-risk candidate collection, not clearance from failed controls or a clean-corpus claim. Run390 remains stopped. After launch verification, keep chat automation paused and wait for the human; no further autonomous engineering, training or analysis. The following pilot-readiness decisions remain historical evidence, not a prohibition on this newly authorized collection.

On 2026-10-26 the human replaced the trajectory agenda with a task-corpus project.
Freeze the current mined release and Andrey's permitted training sources (including
SWE-rebench, SWE-smith and external tasks), deduplicate before model calls, then use
DeepSeek to review solution disclosure and issue/test alignment. Keep passing
originals; derive conservative issue/test repairs for semantic failures and rejudge
those versions against the immutable original requirements. Preserve every source,
repair diff, verdict, failure, duplicate alias and provider cost. This explicitly
authorizes full-corpus task curation and derived task repair, superseding the older
small-pilot/no-repair restrictions for this new corpus only. Protected validation
pools remain excluded. Historical studies are unchanged. Trajectory collection and
training are deferred until this data objective is complete. Implementation and
output semantics are owned by the [task curation guide](../../src/gemma4_agent/task_curation/README.md).
The human authorized restarting DeepSeek on node GPUs 4-7 for this pipeline;
foreign GPU processes remain untouched. Earlier trajectory research below is
historical context and does not determine the next active gate.
[390](../../experiments/2026-10-26_390_deepseek-issue-test-curation/experiment.md)
was stopped after the human questioned a premature full queue: 12 closed tasks,
four interrupted and 4,796 unstarted. Inspect saved technical failures, improve the
protocol, then register a new pilot of at most 50 tasks. Do not restart the full
queue or old trajectory comparisons. Full scale awaits an explicit later go-ahead.
Passing exports are semantic candidates, with revised-test execution unverified.
The next bounded [391 pilot](../../experiments/2026-10-26_391_deepseek-evidence-thinking-pilot12/experiment.md)
keeps thinking enabled and increases its answer budget, with exact source coordinates
and complete production-source evidence. Its 12 outcomes and exact-source audit are closed: seven original and two repaired
semantic candidates, two technical failures and one hold. No responses truncated,
but source review found false acceptances; this profile is not ready for scale.
The next bounded protocol extracts original requirements before patch exposure,
uses exact line-range repairs, and separates candidate-only disclosure review from
original/candidate alignment review. Source6 passed CPU controls but its live
repair control exposed original/candidate confusion; the distinct source7 scoped
protocol addresses that input boundary. Preserve failed controls and prior records.
A new small registered pilot and semantic inspection must precede scale.

[392](../../experiments/2026-10-26_392_deepseek-scoped-contract-pilot12/experiment.md)
closed all12 outcomes and its exact-source audit: six semantic candidates, five
context holds and one fully costed65,536-token reasoning truncation. Selected
source/test review found an unsupported snapshot-filename assertion surviving repair
and rejudge, plus specification holds that mix missing background with essential
gaps. Reject this profile for scale. Next improve those causal input/output boundaries
and exact requirement checks, then run a new bounded pilot after technical controls;
no old answer repair or full queue restart.
The new opt-in behavioral contract separates blocking gaps from background notes,
reviews canonical current tests without the gold production patch, and separately
checks reference behavior and requirement preservation. Source-bound requirement
findings retain vetoes for unsupported constraints and alternative correct solutions.
Frozen source8 passed official/serving CPU controls, but fresh live controls failed:
optional context passed and essential missing behavior held; a recipe case still
approved an unnecessary identity restriction and separately produced an invalid
citation. Another test review exhausted65,536 reasoning tokens without an answer.
All12 live responses remain costed and unchanged; no corpus pilot launched.
The next source-bound profile constrains decoding to actual evidence identifiers,
requires a concrete alternative implementation assessment, and declares temperature
0.6 as a repetition-mitigation hypothesis. Local checks and new frozen official/serving controls passed. Fresh finite live
controls passed all four expectations with17costed calls and no technical failures;
the root read all decoded verdicts and the repair. A separate disclosure schema
proof fills a gap in the original combined CPU scope. The new bounded
[393 pilot](../../experiments/2026-10-26_393_deepseek-source-bound-behavioral-pilot12/experiment.md)
closed all12 exposed original tasks and its exact-source audit: three semantic
candidates, three content/context holds and six technical failures; all57responses
are costed. Selected manual review rejects this profile for scale. Explicit logical-line
repairs, source-specific citation ranges/required support, and lossless base-plus-patch
repair context are now implemented in `robust_source_v7`. Frozen source10 passed
new official/serving CPU controls: seven mocked routes, five exact installed context
counts and30 grammar cases; no actual task execution. Four fresh live synthetic
controls completed with all expectations met and17costed responses. All decoded
judgments and the repair were read, with rationale defects explicitly retained;
this is finite evidence, not corpus accuracy. Offline exact-input measurement shows
source10 still cannot fit Zotero repair, although WhichLLM now fits. A separately
registered whitespace-only compact JSON proposal preserves the parsed payload and
fits both (110004/89718 input tokens,20044/40330 output headroom). The explicit
`compact_repair_v8` profile is implemented and frozen as source11; new official and
installed-serving controls passed, linking unchanged grammar proof. The new
[394 pilot](../../experiments/2026-10-26_394_deepseek-compact-repair-pilot12/experiment.md)
closed all12 on the same exposed original tasks: five repaired semantic candidates,
five repair-impossible holds, one issue hold and one test-review context overflow.
All80responses are costed without output truncation; exact-source audit passed.
Selected review rejects scale despite fewer technical failures: a cleaned Virtuoso
issue loses an explicit atomic-replacement constraint, while the preservation judge
checks production behavior instead of retained issue text. AgentOps version testing
can be skipped when its helper returns no version. PyTeal removes the earlier extra
return-type requirement. The new opt-in `preserved_issue_v9` is implemented and
frozen as source12: compact complete-source JSON across stages and a separate
issue-only preservation review with per-requirement coverage and a separate veto.
Official mock controls passed; an installed-grammar fixture-order failure is retained,
and a distinct serving proof passed without changing source12. Zotero test review
now measures110165input/19883output tokens offline. Fresh model controls correctly
reject lost guarantees, conditional assertions and private staging names, and repair
a recipe while retaining its adjacent guarantees. One intended positive fixture
was rightly refused for omitting a string assertion; that suite remains failed.
A separately registered corrected positive fixture passed all five fresh stages.
All decoded control answers and source contexts were reviewed with rationale limits
retained. The [395 pilot](../../experiments/2026-10-26_395_deepseek-preserved-issue-pilot12/experiment.md)
closed all12 original development-exposed tasks with107uniquely costed responses.
Exact-source audit passed; selected review rejects scale and a broader pilot:
two technical failures exceed the registered ceiling, and accepted Virtuoso tests
contain an undefined variable. Its atomicity clause now survives cleaning, but
private mock dependencies and resource thresholds remain semantic risks. Next work
is static derived-test validity and structured-output reliability, with new frozen
proof and controls before another bounded pilot. The opt-in static_repair_v10
profile now checks newly unresolved global references in derived Python test scopes,
retaining pre-edit findings and exact request bytes. Source13 is frozen and new
Linux proof passed under official and serving Python: six static cases, saved
Virtuoso pre/post source detection and all six wire/schema equalities. This ran no
model or task code; fresh model controls remain pending. Saved WhichLLM output places
repeated reason strings inside new_lines, which the schema allows; decoder root cause
remain unresolved. The opt-in bounded_repair_v11 is implemented locally with
rationale-first, source-bound repair schemas and explicit finite edit/line budgets;
all five non-repair wires remain unchanged. Local checks pass3715tests plus three
skips, including runtime refusal and cost retention. This is an output-reliability
hypothesis, not a demonstrated cure: strings can still contain repeated rationale.
Source14 is frozen; official SDK mock calls, runtime bounds and thirteen installed
grammar controls passed. A saved WhichLLM repair wire measures90333input/39715
completion tokens offline. A fresh ten-call synthetic repair control completed
without truncation and produced a valid18-line replacement, but selected review
rejects its semantic acceptance: the tests still allow a list containing the version
instead of the explicitly required string. Adding both missing-version error tests
did not close that gap. Preserve the mechanical pass and semantic failure separately.
Next work must check incorrect implementations that pass the exact current tests,
separately from valid implementations unfairly excluded by tests. No new corpus
pilot or full queue; full scale requires later direct human authority. The new opt-in
required_coverage_v12 is implemented locally: a separate reference-blind review
assesses each issue-only requirement and its observable properties, with concrete
invalid implementations and current-test traces. Passing invalid examples and
uncertainty veto admission independently of existing gates. All six prior request
kinds retain their bytes for identical inputs; repairs additionally receive coverage
findings. Local checks pass3753tests plus three skips, including new route, evidence,
cost and provenance boundaries. This remains model reasoning, not executed mutation
testing or exhaustive coverage. Source15 is frozen. Official Python passed five synthetic SDK calls and seven
coverage/evidence cases, retaining the intentional unknown and truncated negatives.
Installed serving Python passed eight grammar controls and two actual wrapper counts;
six prior request bodies match. The saved Zotero test sources measure107485input
and22563completion offline, not a new model judgment or all-context guarantee.
The finite16-call control suite closed, with all mechanical expectations met, but
selected semantic review rejects a corpus pilot. The repaired27-line test now checks
string type and errors, yet replaces the real base2.0 case with a single mocked9.9.9
case. Error-checking then returning constant client/9.9.9 passes every repaired test
while violating the unchanged real-base requirement. The coverage model tested the
opposite constant client/2.0 and wrongly treated its rejection as sufficient.
The helper also aggregated cost at the wrong directory level and saved zero; its
immutable completion remains defective. A distinct stdlib closed-input reader
verified all16 request/provider/usage/answer records and reconstructed36296prompt,
68332completion including55524reasoning, with no unknown or uncosted responses.
No task program ran. Next work is meaningful constant/stale-output coverage challenges
and real-base scenario retention, plus reusable nested-case cost accounting. Preserve
all failed controls; no new corpus pilot or full-scale clearance.
The next opt-in challenge_coverage_v13 implementation adds distinct source-grounded
constant-from-test, constant-from-base and ignored-dependency/effect challenges,
plus relevant actual-base scenario coverage. Existing coverage vetoes remain and
six noncoverage wires are unchanged for identical inputs. Explicit multi-case
accounting rejects wrong-depth and overlapping roots and requires positive request
bounds. Local checks pass3816tests plus three skips, including403curation tests and63new
cases. Full lint, format, typing, documentation, split and pre-commit checks pass.
Source16 is frozen. The first Linux proof stopped before HTTP and serving because
a synthetic fixture cited absent base_file_0 instead of actual base_production_0;
its failure remains immutable. A distinct corrected proof passed both runtimes,
14runtime cases,17installed grammar controls and six unchanged-wire checks. Explicit
case accounting retained the intentional unknown and costed-truncation negatives.
The saved Zotero source measures109634input and20414completion offline. The fresh control closed after four calls with a technical failure, before the
full repair route and producer multi-case aggregation. The negative single-mock
case was correctly rejected using the reverse constant and actual-base gap. The
intended positive answer marked both error base scenarios not_applicable yet claimed
covered with test citations; runtime rejected that inconsistent disposition. Its
raw semantic judgment also rejected the positive suite using one aggregate string
containing all finite fixture values and left return-annotation preservation
unassessed. The aggregate does pass those exact assertions, but this fixture-tailored
construction exposes an unresolved admissibility boundary, not evidence that all
practical finite suites must be rejected. No task program ran. A distinct stdlib
closed-input review verified all four request/provider/usage/answer records:
11004prompt and43112completion including28767reasoning, no unknown or uncosted calls.
Source16 is not cleared for a pilot. Next work must bind base-scenario dispositions
in the actual schema and define meaningful source-grounded challenge admissibility
without treating arbitrary finite-test memorization as ordinary substitutions or
waiving real passing-invalid examples. Preserve the failed control and all costs;
no repeat, old-answer salvage or full queue.



On2026-10-23 the human expanded the collection objective to the mined native corpus
and permitted teammate training tasks, with DeepSeek task-quality judging and
bounded comparisons of collection methods. Continue until a useful fresh corpus
and measured student improvement are established. First freeze a combined source
catalog, retain existing negative reviews, exclude protected evaluation owners and
components, deduplicate, and reserve evaluation data before teacher generation.
The native publisher currently has a2847-task verified subset; that dated count is
not a semantic approval or a final corpus size. The new private
[task reviewer](../../src/gemma4_agent/trajectories/task_quality.py) separately checks
solution disclosure, issue/patch alignment, issue/test alignment and task sufficiency.
Its quoted evidence and provider record must match original sources. The judge
does not establish native correctness, benchmark isolation or student benefit.
Its engineering controls are distinct from a future actual model comparison.
Experiment384 closed all twelve outcomes under its original frozen registration:
both effort arms produced zero complete original-budget/native paths. The separate
exact-source completed audit passed with all320 responses fully costed and no
structural errors. The separate review read all320 original native response fields,
six complete issues and selected observations; it does not prove every factual clause.
Eleven forbidden base-history commands executed through a redirection-recognition
gap. Future source hardens that gap and exposes actor temperature/top-p explicitly.
The exact DeepSeek launch model card motivates testing1.0 sampling against inherited
0.2 under common unchanged student limits; repetition causation remains unmeasured.
This expanded objective does not alter that pilot or promote old records. New
collections and method comparisons require fresh registrations and actual audits.
Training is a later stage after fresh qualified data and its applicable authority;
the improvement claim requires matched execution evaluation, not training loss.

The frozen mined release contributes1740 candidates after the metadata firewall
and internal deduplication. Permitted teammate ND2 tasks in this snapshot add no
unique candidates. A new closed data-only comparison against1878 unique known
protected contexts found no further exact/near-shingle component exclusions under
its declared finite policy. This is not universal semantic or pretraining isolation.
A fixed48-repository task-review cohort contains32 small and16 medium production
changes, selected by source-only size strata and seeded hash ranking without model
outcomes. Private patch-size conditioning is declared and never sent to a blind actor.
[Task-review controls385](../../experiments/2026-10-23_385_deepseek-task-quality-controls/experiment.md)
completed12/12 target mechanisms and a source/citation/provider audit with all12
responses known. The original batch summary missed costs because it scanned another
directory; preserve it and use the separate audit. Future driver source4 changes
only the accounting path, with known-invalid and unanswered-request coverage.
[Actual task review386](../../experiments/2026-10-23_386_deepseek-native-task-review48/experiment.md)
closed all48 calls with a successful separate source/citation/cost audit:18
provisional four-question passes, eight model semantic refusals and22 technical
output failures. All48 responses are fully costed. Technical failures are not bad
tasks, and the provisional fraction is not trajectory yield or corpus acceptance.
Root read eight complete positive case contexts and all eight refusal issues/reasons;
two positives are held for an unclear indexing/clamping contract and unrequested
private backend/function test requirements. Expected behavior is not automatically
a disclosed implementation, so raw refusals require scope inspection. The selected
four small and two medium tasks passed fresh native health after a separately
preserved failed environment check. Source5 binds the declared Hatch VCS bootstrap
and original safe symlink profile to both generation and replay. The new
[paired blind collection study387](../../experiments/2026-10-24_387_deepseek-blind-compact-native6/experiment.md)
closed all12 outcomes with unchanged student limits. Both inherited and compact
arms produced2/6 complete budget/native paths and reached2/6 fresh replay/encoding/
double-native passes; neither passed all measured quality checks. The completed
source audit accounts for295 costed responses and one unknown critic request,
with no structural errors. The separate registered whole inspection read192 source
fields,12 boundaries,four complete replay contexts and all102 reached judgments.
Reject both frozen profiles for qualified collection. Next address observed source
budget exhaustion before genuine submit/final, command-policy compliance and the
empty-assertion planner technical route in future common code. Keep original total
limits and every public/factual veto; prove the new method before a fresh bounded
comparison. Future common code now handles genuinely empty language targets without
calling the planner while retaining the main public veto. The new opt-in budgeted
blind controller and its complete/partial source auditor are frozen as migration
source6. Local controls and the separate official/installed-serving CPU proof pass:
nine mocked routes, five complete phase context counts, named-tool argument grammar,
native parser separation, actual Gemma masks and final106107. All thoughts, usage and
results in those controls are synthetic. A fresh matched ordinary-versus-budgeted
[comparison388](../../experiments/2026-10-24_388_deepseek-budgeted-blind-native6/experiment.md)
closed all12 outcomes with common policy/sampling and unchanged limits. Ordinary
produced2/6 complete budget/native paths and budgeted3/6; all five replay/encoding/
double-native paths passed, but neither arm passed all measured quality checks.
All three budgeted submissions were voluntary: no live named-submit request or
component effect is established. The separate source audit accounts for all360
costed responses with zero unknowns and no structural errors. Its first reader
failed on universal-newline normalization of a malformed answer; the distinct
second reader preserved literal bytes and the original technical parse failure.
A dispatcher assertion failed after spawning the launcher; the run was not
restarted. Its original dispatch receipt is absent and outer exit code is unknown.

The separate registered semantic decision follows actual whole reading of187
original source fields,12 boundaries,five complete207-message replay contexts
and all173 reached answers. Reject both frozen profiles for qualified collection.
Real source issues include forbidden history requests, repeated upstream speculation,
budget exhaustion, lost test exit codes and a generated-README instruction violation.
Review issues are separate: two malformed JSON briefs, a caller/callback-module
derivation error and a specific over-refusal where the actor-visible read-only
test guard was missing from the critic's actual input. Missing local proof is
not automatically false standard API knowledge or private-solution disclosure.
The explicit opt-in public tool-contract input profile is now implemented and
frozen as source7. Local3413 tests passed with3 skips. A new official/installed-
serving CPU proof covers five synthetic HTTP routes and four complete critic
context counts; no model/native/SDK/fixture calls occur. Its first fixture failed
before HTTP on nullable content and remains preserved. A separate saved-journal
audit corrects the producer's unsupported cost-summary root:8 synthetic requests,
7 responses,one deliberate unknown and one deliberate uncosted negative. These
controls are technical evidence, not semantic readiness or new training data.
The current [389 comparison](../../experiments/2026-10-24_389_deepseek-disciplined-blind-native6/experiment.md)
entered once at15:17Z with compact versus ordered blind actor policies under common source7,
budgeted completion and actor-tool public context. Both arms allow at most two
fresh attempts per task, selecting the first complete budget/native source before
quality. The original json_schema critic protocol is retained; an initial preparer
asserting json_object failed before creating the job and is separately preserved.
Child-owned ready receipts and parent approvals bind actual process identities
before model/native entry; the server check also preceded calls. A finite saved
candidate boundary closed all six tasks without a complete source: eleven raw
history-guard errors and one native-positive partial across twelve attempts.
Its quality views are unstarted, not semantic critic refusals. The control and
complete-cohort audit/whole semantic inspection remain pending. Preserve every
original gate and raw quarantine. No fresh qualified corpus, scale readiness or
Gemma improvement is established.
Technical review failures and unstarted coverage are not semantic refusals. The bundled
instruction/sampling change is not an isolated sampling ablation. Source assets for all48 and original catalog row identity
are retained independently of the rotating publisher. No new teacher path or student
benefit is established by task judging. The graph-serving technical comparison
improves short synthetic decode throughput about4.3 times; long SWE context throughput and Gemma benefit remain
unmeasured. Do not repeat successful CPU controls to fill time.

On2026-10-22 the human resumed bounded teacher research and requested DeepSeek
instead of GLM for all active teacher roles. The current engineering branch is
the [explicit DeepSeek provider and blind native pilot](../../src/gemma4_agent/trajectories/README.md#active-deepseek-migration).
Actual node access is restored. The local V4.1 provider profile preserves native
reasoning and uses the pinned actual serving encoder. The new CPU proof matches
six complete initial/tool-history/final request counts to the installed vLLM
wrapper; it establishes technical serialization only. All restored model shards
now match their original upstream hashes. DeepSeek-V4.1-Flash launch0909 is serving
on GPU4–7 at the node-local9591 endpoint with TP4. The first startup failed on a
missing build-tool PATH and remains preserved; the corrected second startup and
three-request live tool/thinking/final/JSON proof passed. All six task environments
passed base/gold/repeated private health checks before generation.
[Experiment384](../../experiments/2026-10-23_384_deepseek-blind-effort-dev6/experiment.md)
completed one blind native attempt per task at low and high reasoning effort,
with all12 outcomes retained. Context growth, exhausted completion budgets and an
unobserved-source refusal prevented complete paths; later quality stages were
unstarted. New collection design must improve completion and useful bounded
reasoning before scaling. The task-quality wire correction passed a new official
and installed-serving CPU proof with strict decoded validation unchanged; actual
judge semantics and remaining corpus isolation checks are still pending.
Preserve full native reasoning,
actual SDK observations, source budgets, costs, replay, masks/final and all quality
refusals. Do not resume old jobs, promote quarantined records or infer training
readiness from a provider migration. The initial pilot authorization does not itself
authorize SFT, publishing or submission. The local50-task findings below remain
measured evidence; no new DeepSeek quality/yield or Gemma gain is claimed.

On2026-10-18 the user paused the server pipeline, then explicitly authorized a new
local Codex-subagent experiment on50 permitted public development tasks while the
server was unavailable. That local branch is closed. The older pipeline and its
unfinished manual reviews remain paused; the heartbeat is not resumed. Select the
fixed cohort without outcome labels, start fresh isolated solver histories, keep
reference patches and withheld tests evaluator-only, and execute actual tools in
NativeSandbox. Record short observable explanations before actions. These are
explicit demonstrations, not recovered private reasoning. Measure source readiness,
completed paths, Gemma length/masks/final supervision, fresh replay, independent
native verification, visible-context provenance and semantic quality separately.
The50-task trial is now complete; its [results and decision](../../experiments/2026-10-18_383_codex-observable-dev50/experiment.md#results)
own the measured funnel and reviewed examples. It does not establish Gemma
improvement, native-thinking equivalence, training readiness or permission to scale
or train. The next collection design must first establish task-independent image
and evaluation health, complete original issue context, and a separately registered
functional-failure verifier profile. Preserve this raw pilot without promotion or
SFT export; compare any future observable-rationale training through matched actual
execution. Its registration owns all blocked, partial and completed outcomes.

On2026-10-19 the user authorized the local verification corrections and a separate
audit of the affected24 saved patches. The [technical follow-up](../../experiments/2026-10-18_383_codex-observable-dev50/experiment.md#technical-verification-follow-up-on2026-10-19)
owns those results. New collection must explicitly bind the corrected dependency,
health and JUnit profiles and preflight them before generation. Keep the remaining
setup/unclean-gold cases unassessed, original source/environment differences declared,
and all historical raw records without promotion. The server branch remains paused;
no new generation, scaling or training follows from this technical correction.

On2026-10-14 the user rejected the old-action SFT adapter and returned all authorized
GPUs4–7 to reasoning-trajectory development. No further SFT is allowed before a
qualified new dataset exists. [Training360](../../experiments/2026-10-14_360_gemma-action-sft643/experiment.md)
completed one epoch on all643 independently audited old358 records without truncation
or evaluation-owner overlap. Its matched fixed60 comparison completed every outcome:
control361 solved22/60, trained362 solved12/60, with2 gains and12 losses. Both packages,
sampling and budgets were paired. This is development evidence, not a full317 score.
The rejected adapter, source and every error remain preserved. One trained context
error has unknown usage, preventing complete fitted runtime qualification. The
read-only data diagnosis found643/643 examples ended at a masked tool response,
with no final assistant completion; the trained root emitted0 reasoning responses
in3257 calls and frequently continued after submit. These observations do not isolate
the causal contribution of each defect. Never repeat training or the failed prelaunch
benchmark60-v2. Benchmark60-v3 completed and cleaned up its owned processes.

The older server natural reasoning factory remains paused. If the user resumes
that branch, read its actual
`.runtime/diagnostics/teacher-factory/20261014/natural-restart/state.json` before a
launch and follow its immutable registrations. The component workflow and export
contract are owned by [the trajectory guide](../../src/gemma4_agent/trajectories/README.md).
Its GPU authority remains limited to4–7. No training, publishing or submission is
part of the current local research phase.

On2026-10-16 the user redirected the collection method toward guided teachers and
requested a target of500–600 qualified reasoning trajectories from the fixed1000
tasks. This is a research target, not an observed yield or permission to lower
quality requirements. The unassisted compact re-solve is not the selected collection
method: its low native success, budget losses and fallible acceptance are separate
bottlenecks. First compare weaker reference-derived guidance against a supported
guided/retained-trace alternative on a frozen cohort with complete costs. Preserve
actual online reasoning, real observations and final supervision, label privileged
teaching and any teacher/student context difference, and re-execute transformed
actions. Do not splice invented observations or post-hoc explanations into records.
Measure expert success, compact native success, replay retention, qualified yield,
rejection causes, diversity and cost per qualified record separately. Fix technical
and false-positive rejections without accepting genuine unsupported claims. Keep the
Git-observer/filesystem side branch outside this critical path. The direct request
authorizes continued pipeline engineering and bounded registered collection-method
experiments; old runs remain closed, the human-approved strict future69factual/30public prerequisites remain,
and training still needs a qualified new corpus and separate explicit authorization.
Measure raw guided teacher generation in a separately registered diagnostic when
admission repairs would otherwise obscure the generation bottleneck. Quarantine
every raw result and keep its training-qualified count at zero. Report native patch
success, complete student-budget paths and partial/invalid trace successes separately;
do not reinterpret those measurements as passing the full collection gates. The
component contract is in the trajectory guide. Later training collection stays fresh
and requires its actual factual, replay, provenance and complete quality checks.

Measure the remaining admission bottleneck on newly generated quarantined traces:
compare the fixed thought projections with fresh replay, native verification and
public/factual reviews, counting shared source cost once. These diagnostics identify
actual rejection mechanisms while calibration remains fallible. They produce no
training-qualified records, waive no full-admission gate and cannot promote any
completed raw record. A real collection yield still requires a fresh qualified run.

The guided comparisons [365](../../experiments/2026-10-16_365_guided-raw-native12/experiment.md)
and [366](../../experiments/2026-10-16_366_guided-native-preparation2/experiment.md)
retain full reference guidance and bounded native preparation for further research;
their raw records remain quarantined. Self-contained reasoning is a separate current
bottleneck. The completed [367 comparison](../../experiments/2026-10-16_367_guided-retention-quality6/experiment.md)
rejects fixed literal thought omission as a sufficient collection method. The fresh
[368](../../experiments/2026-10-16_368_guidance-strength-quality6/experiment.md) and
[369](../../experiments/2026-10-16_369_bounded-guidance-quality6/experiment.md)
comparisons reject a short private investigation instruction as the selected
collection method under current budgets. Its formatting is now checked; weak source
capacity remains the issue. The completed
[370 comparison](../../experiments/2026-10-16_370_causal-retention-quality6/experiment.md)
retains the reference-aware actor but rejects binary whole-thinking-field selection
as a sufficient collection method. It leaves private/unobserved claims and cannot
repair an unsupported clause in immutable assistant content. False and ambiguous
critic refusals remain separate from those genuine gaps and matching-timeout refusals.
The isolated removal of technical probe eligibility from independent semantic
assessment has passed code and official CPU checks, preserving original assertions,
evidence and the exact response wire. The [371 comparison](../../experiments/2026-10-16_371_semantic-assessment-input/experiment.md)
completed all204 outcomes, owned cleanup and an independent exact-source audit.
Current-contract target matches are61/63 factual and29/30 public for baseline versus
60/63 and28/30 for candidate; both pass the six new mechanisms. All838 calls are
known and costed. No semantic-quality winner is demonstrated. Both raw independent
critics still support wrong-innermost message20 behind a deterministic veto, while
the main compiler also misuses empty executable eligibility on a supported corrected
fragment. Legacy suite-attribution grounding and unrelated negative guards remain
separate admission limits. The three identical-input/opposite-label pairs remain
historically failed. The human approved proposal8b685f30 for the strict future69/30
contract, preserving all original negatives and other quality gates; it does not
relabel371 or silently repair additional fixture limitations. Qualified corpus is0.
The next core method now has phase/request/projection contracts and a single-context
SDK runtime and a quarantined fixed-method comparison driver with behavioral tests.
Freeze official technical route/context/encoding checks before fresh model/native
research, keeping the common8192 actual source cap in addition to student budgets.
It uses an online privileged-construction/public-continuation handoff, with actual
phase-specific model contexts, original actions/results, declared masking and genuine
new diagnosis/check/correction/final reasoning. Do not reconstruct explanations or
splice completed traces. Freeze and test its closed handoff/budget contract before a
new bounded source comparison. Keep student limits and all full-admission gates.
Never promote completed raw records or infer corpus yield/student benefit from native
success. Component usage and remaining limits belong to the trajectory guide.

The official actual-tokenizer checks exposed and preserved a GLM history-counting
failure and a Gemma final-reasoning serialization failure before model execution.
Source19 fixes those representations while keeping original requests, phase data
and installed tokenizer files. New final-reasoning/mask checks passed; earlier failed
technical jobs remain failed. The [372 comparison](../../experiments/2026-10-16_372_online-handoff-quality6/experiment.md)
completed all12 outcomes, owned cleanup, exact-source audit and semantic inspection.
Joint retains5/6 complete budget/native sources; the handoff candidate has0/6, despite
11 native-positive candidate patches. Seven prose-plus-JSON controls fail, two
builders stop at budget/truncation, and three valid public continuations produce
zero actual reasoning. All5 selected joint paths retain fresh replay/native but fail
reached public/factual reviews. Genuine private-reference gaps coexist with concrete
false syntax/count/hypothesis refusals. All638 calls are costed with0 unknowns.
Reject this handoff version; retain teacher patch capacity. The next unmeasured
core profile now implements a typed private transition and construction-only builder,
leaving real validation/correction for the reference-free actor. It retains exact
phase/provider/SDK audits, source and student budgets and permanent quarantine.
Freeze a new official CPU route/actual-tokenizer proof before a separately registered
fresh comparison; no old trace is repaired or promoted. Full future admission still
requires strict69/30 and all other gates. The new [373 comparison](../../experiments/2026-10-16_373_typed-construction-quality6/experiment.md)
completed all12 outcomes, owned cleanup, independent exact-source analysis and
semantic inspection after14 new CPU controls and an actual-tokenizer mocked route.
All8 private transitions work, but complete budget/native sources are5/6 joint versus
4/6 candidate; fresh replay/native5/6 versus3/6 and full measured checks0/6 each.
All727 calls are known. Genuine unsupported reasoning/content remains alongside
scope disagreements and an original matching-timeout boundary. A candidate with10
real public checks still emits zero native thinking, so leaving validation work
alone is insufficient. Reject static construction as the current collection winner.
The next prospective per-action private guidance core, runtime and quarantined driver
are now implemented with behavioral tests: a reference-aware guide
proposes one existing SDK action without executing it, while one actor starts from
clean base and generates genuine reasoning, observations, checks and corrections
online. The actor receives no separate reference artifact or guide rationale; an action may
contain reference-derived production code. Proposals are declared private suggestions,
never observations or proof. Preserve complete actor targets,
source/student limits, all costs and strict future69/30 admission. Freeze/test the
closed route/context/provider/SDK contract before a new bounded comparison. The new
source21 proof completed22 synthetic controls and a7mockHTTP/3mockSDK/1context route
with actual GLM/Gemma CPU encoding/masks/106107 and3319 unchanged pins. Local2731
tests passed with3skips. These technical checks establish no model/native efficacy.
The fresh [374 comparison](../../experiments/2026-10-16_374_prospective-action-quality6/experiment.md)
completed all12 outcomes, owned cleanup, exact-source analysis and semantic inspection.
Complete budget/native sources are5/6 joint versus0/6 candidate; all5 joint replay/native
checks pass but full quality is0/6 each. All940 calls are known. Correct proposed
literal edits can be changed or repeatedly ignored by the actor, while context and
control failures add losses. Reject advisory guidance as the collection winner.
The new closed current-proposal/actual-actor-action binding is now implemented with
33 new behavioral cases; local2764 tests pass with3skips and split checks pass.
It retains native reasoning before real execution, with no guide dispatch, response
rewrite or fallback. This changes action-selection freedom and may teach less
independent diagnosis; preserve substantive reasoning quality and every strict69/30
and other admission requirement. Frozen source22 completed its official CPU route:
15 data,14 installed GLM XML grammar/parser and2 mocked-route controls,6237 unchanged
pins, actual GLM/Gemma context/encoding/masks/final106107. Required grammar can admit
multiple guide calls; runtime refusal remains mandatory. No actual model/native/SDK
or task fixture ran. The fresh [375 comparison](../../experiments/2026-10-17_375_bound-action-quality6/experiment.md)
closed all12 outcomes, owned cleanup, exact-source analysis and separate inspection:
joint6/6 complete budget/native sources versus4/6 bound, replay/native6/6 versus3/6,
full checks0/6 both;896 calls are fully known. Four live literal-whitespace mismatches
refuse before dispatch. Accepted binding still permits rationale/action disagreement,
private-schema narration and wrong earlier-argument histories. Matching original
timeout and fallible critic scope/input readings remain separate. Reject this profile
as the collection winner and retain the strong teacher. The next closed JSON action
wire/public-read-deferral profile is now implemented with behavioral tests. Its
projection and native-reasoning contract are specified in the trajectory guide.
The first official CPU job preserved a failed exact-action formatting expectation;
a new per-key-constant schema passed its finite technical route/tokenizer/mask proof.
The fresh [376 comparison](../../experiments/2026-10-17_376_json-action-quality6/experiment.md)
closed all outcomes, owned cleanup, exact-source audit and whole retained-reasoning
inspection. Reject this JSON profile as the collection winner and retain the strong
teacher. The next priority is shared assertion classification/evidence routing for
issue-attributed reports, marked hypotheses and action discourse, alongside purposeful
reasoning that matches actual actions. Keep real unsupported histories and missing
checks distinct from fallible critic refusals. Any repair needs a new frozen revision,
fresh controls and the approved strict69/30 admission contract; no positive-refusal
exception or old-record repair follows. No completed record is reused or promoted;
qualified corpus remains0 and training remains unauthorized.

The shared assertion-grounding input/policy candidate is now implemented. Both
independent assessment and main compilation receive the same scope instructions;
the main model no longer sees executable probe eligibility, while its decoder
recomputes the unchanged constraints from original language and earlier evidence.
Local checks pass2829 tests with3skips, including20 new behavioral cases. Its new
official Python3.12 proof completed18 synthetic request pairs and3 matching technical
refusals with926 unchanged pins. Seven output-wire comparisons and scope/brief/public
requests are identical; deliberately wrong support can still pass citation consistency.
The [377 calibration](../../experiments/2026-10-17_377_shared-assertion-grounding/experiment.md)
closed all222 outcomes and its exact-source audit: both arms pass68/69 factual,
28/30 public and12/12 new target checks, so strict readiness remains failed. All918
requests are fully costed; equal totals do not establish a semantic winner. A first
data-only context inventory failed on decoding the saved message-list request; its
separately registered v2 succeeded without changing original answers or targets.
Whole-context semantic inspection remains explicitly pending.

The latest direct human instruction stops the existing pipeline and requests a
substantive redesign. Pilot378 is terminated once at its actual boundary:16 closed,
2 interrupted and32 unstarted tasks. The saved-data boundary inventory records11
complete budget/native sources,10 replay/encoding/native paths,1 public pass and0
factual or combined passes among the16 closed outcomes. All854 saved requests have
costed responses; full source/semantic audit is not claimed. Preserve the experiment,
raw partials, two owned-container emergency cleanups and all unstarted tasks. Never
restart378 or enter its old complete-only analysis helper. No scale/training decision
can be derived from this interrupted pilot.

The new core uses public-only actor candidates with private whole-pair selection
before execution. The actor never sees the reference, selector instructions or
rejected responses; the curator may choose a generated reasoning/action pair or
reject both, but cannot rewrite either. See the
[component contract](../../src/gemma4_agent/trajectories/README.md#public-candidate-curation).
The source26 route is frozen and its new official CPU/tokenizer/selector-wire proof
completed once with all declared finite checks and unchanged pins. These are
synthetic consistency checks, not model quality. The new quarantined diagnostic
dispatcher adds common source/native preparation and fresh quality views. Source27
is frozen; local2901passed3skipped and its new official Python routing check passed.
The [379 comparison](../../experiments/2026-10-17_379_public-curation-quality6/experiment.md)
closed all12 outcomes plus exact-source audit and whole complete-path reasoning
inspection. Joint produced5/6 complete budget/native sources in9 attempts; blind
pair curation0/6 in12, using912 source calls versus230. Joint fresh replay/encoding
passed5/6, completed fresh-native3/6; two separate Docker cleanup aborts prevented
complete native receipts. Three reached public/factual reviews failed; no candidate
quality stage started. All1282 requests fully costed;0 qualified records. Reject the
one-step selector as collection method, preserve every failure and all raw quarantine.

The new direct human request is to research established SWE trajectory recipes and
build a substantive collector. The targeted primary-source review and its adoption
boundaries are in the [reference registry](../../skills/gemma4-developer-agent/reference.md#swe-trajectory-construction-review--2026-10-18).
Private prerequisite graphs, real four-action windows, prefix-only node/whole-response
assessment and progress/length selection are now implemented. A live goal-conditioned
actor can be compared with a blind real replay branch. Replay divergence rejects
that branch; it never substitutes old observations. Every alternative is a fresh
native model response; all original thinking/actions/results remain unchanged.
The new source-specific ancestry/provider/SDK auditor and quarantined first1-6
comparison driver are implemented with behavioral controls. This is a declared
P2T/HHD adaptation, with neither stock-paper reproduction nor local model gain yet
established. Exact limits and usage belong to the
[component contract](../../src/gemma4_agent/trajectories/README.md#process-graph-realization).
Source29 is frozen after the diagnosis-artifact correction; local checks pass2992
tests with3skips, including66 new component/routing tests. The official Python3.12
proof passed four new causal controls, three unchanged response-wire fingerprints,
five mocked routes and a new real-tokenizer route where a blind branch wins across
multiple contexts. Actual Gemma masks/final106107 passed. The original source28 CPU
import-guard failures remain frozen; its separately registered serving revision
passed all three new JSON grammars before the source29 delta. All CPU thoughts,
usage and SDK results are synthetic; no actual model/native task ran in these proofs.
The [380 comparison](../../experiments/2026-10-18_380_process-graph-quality6/experiment.md)
closed all12 outcomes, owned cleanup, exact-source audit and saved-data semantic review.
Joint produced5/6 complete budget/native paths in7 attempts and4/6 fresh replay/native;
graph v1 produced0/6 in12 attempts. All460 calls are known and costed; no full or
qualified passes. Its internal wire caused19 citation refusals, one coverage refusal
and one truncated assessment; original actor reasoning also contains genuine gaps.
Do not select that wire as a ready collector or count early refusals as task quality.
Source30 implements indexed original user/tool sources and line ranges, requiring
all actual assistant rows and only their earlier observations in the response schema.
Local3012tests pass. Official data controls and the new grammar/tokenizer/mock route
proof are complete, with two failed test-expectation revisions preserved. All CPU
reasoning/results are synthetic; no semantic quality follows. The fresh
[381 comparison](../../experiments/2026-10-18_381_indexed-process-graph-quality6/experiment.md)
closed its source-specific audit, saved-context inventory and semantic decision.
Joint produced5/6complete budget/native and fresh replay paths; graph v2 produced0/6
in12attempts. All660calls are known, no full or qualified passes. Indexed evidence
repaired the literal wire but private assessments still misroute original reasoning,
overread some hypotheses and inconsistently credit observed milestones. Actual actor
reasoning also contains genuine unsupported claims and goal drift. About74.1%of the
graph completion tokens went to private planning/assessment, with no complete source.
Reject v2 as ready. Next test exact original assistant target objects/index maps and
persistent current goals within guided windows, with blind/final requests unhinted.
This is an engineering hypothesis, not a selected winner; planner criteria and
semantic milestone judgments remain fallible. Old traces/results are immutable
non-inputs and cannot be promoted.
The v3 implementation now supplies those exact target objects/index maps and keeps
the current goal on every nonfinal guided-window request; blind/final remain
unhinted. Local3022tests and full checks passed. Frozen source31 official data and
saved-route technical proof completed, preserving the first report-assembly failure.
All CPU thoughts/results/usage are synthetic and no old mock/matcher was reentered.
The fresh [382 comparison](../../experiments/2026-10-18_382_target-goal-process-graph-quality6/experiment.md)
is running once, same six tasks/12outcomes/global2workers. No model gain is claimed;
finish source-specific completed analysis and whole retained reasoning/reached
judgment inspection before any next method or scale choice.
Do not launch another50 or1000 until an actual fresh comparison supports it.
Strict69/30 and all full-admission requirements remain unwaived. The377 whole-context
semantic decision remains pending; engineering does not claim that audit is done.

The interrupted [378 pilot](../../experiments/2026-10-17_378_current-guided-pipeline50/experiment.md)
owns the fixed cohort, original scale decision rule, actual stop receipts, reached
stage counts, saved request costs and per-item boundaries. Its conditional scale/SFT
follow-up is cancelled by the latest direct stop instruction. New method research
uses fresh generation and a new registration; no completed raw record is an input
or a future qualified record. P2T, SWE-Gym and the other registered primary sources
inform concrete mechanisms, not an assumed SOTA result or population yield.

Technical comparisons v12, v15 and v16 each completed all twelve diagnostic outcomes
with zero qualified records. Native-positive families across retries were3/6 versus2/6,
4/6 versus3/6 and4/6 versus2/6 for fixed/adaptive respectively. These are diagnostic
solvability observations, not qualified data yield or pass@1. Complete analysis,
every rejected attempt and fresh/copied costs remain in their diagnostic roots.
Adaptive effort has no qualified winner and often omits substantive native thinking;
use fixed as the next contemporaneous control. Real source/failure hallucinations,
missing checks, lost neighboring behavior and output overruns remain failures.
Technical refusals also included wrong quote/schema interpretation, unsupported SDK
arguments, inconsistent execution clocks and critic message indices. Fixes cannot
retroactively promote an old path. A native-passing trace fabricated CPython source
and two model reviewers missed it; keep that real negative calibration.

The matched fixed versus public-prefix selection diagnostic has completed with no
qualified winner. Preserve its exact source, rejections, candidate lineage and
independent cost analysis in the current technical state. Indexed assertion and
evidence binding, bounded language semantics and exact count checks have passed
their actual positive and negative model controls. A later model critic falsely
accepted a real documented-option loss. Test the insertion-focused public policy
with a declared conservative table-cell guard and byte-preserving persisted patch
reads before starting another full comparison. Preserve both refusals and false
acceptances; do not rely on the model verdict alone.
Bind both assertions and evidence to original indices,
without retyping student text; prove only explicit literal scalar comparisons, not
repository behavior or test outcomes. Retain genuine AST, incomplete failure-set,
source, documentation and issue-coverage negatives.

The completed diagnostic comparison now has a retained single-generation positive,
but public-prefix selection did not improve qualified yield and cost more calls.
Its complete matched rejections, fresh/copied costs, successful mechanisms and
independent audits are preserved in the current technical state. Keep the fixed
control. The next candidate tests executable factual selection before execution,
with common corrections for explicit false comparisons, source descriptions and
mixed factual clauses; never promote a historical rejected path after a validator
change. Missing post-edit checks, fabricated source and unsupported test reports
remain genuine failures. Documentation-only tasks and native exact-contract
ambiguities need separate diagnosis, not solver feedback from withheld tests.

The corrections are CPU-tested candidates. Require actual positive/negative model
controls, clean replay/native checks, complete independent lineage/mask/cost audit
and inspection of every diagnostic acceptance before a new research pilot. Consider
execution-grounded check summaries and factual selection before action for persistent
late-stage errors; do not choose descendants solely from an interim outcome or relax
negative controls for yield. Fixtures never become training data. Once qualified,
register a fresh source-order pilot from the unchanged1000 cohort with every stage
fresh and automatic selection, then scale from complete yield and cost.

Whole-trajectory factual compilation missed an unsupported intermediate numeric
constant and falsely refused a supported base/fix statement. Test a common causal
review profile covering every substantive response against only its own prefix.
Bind actual completed command arguments to their real results as typed critic
evidence, without treating generated code as observed repository source. Retain
the fixed control and all genuine negatives. Actual causal factual/public controls
and one fresh native/replay positive now pass, but a tiny unstable diagnostic gain
cannot select a method. The [paired source-order24 pilot](../../experiments/2026-10-15_363_natural-causal-selection24/experiment.md)
keeps both unchanged arms and freshly executes every stage; diagnostic outcomes and
experts are not reused. Neither fixture acceptance nor native tests alone certify
reasoning, and no new training is authorized.

The completed fresh pilot has48/48 outcomes:0/24 fixed and1/24 selected qualify under
both independent audits. Selection costs3735 calls versus2465. Its sole positive
contains real reasoning and successful replay/native checks, but critic decisions
about hypotheses and multi-step testing plans are inconsistent. Fixed paths often
overrun budgets; selected paths also recall unavailable upstream solutions or fail
evidence serialization. No method is promoted. Preserve the complete matched
decision and automatic verdicts. Test source/message/range-bound citations with an
explicit same-call executed-result pair, epistemic positive/negative controls and a
public policy against reconstructed upstream solutions in an immutable capability revision before
fresh research or scale. Operational native setup failures remain separate from
teacher patch errors. No SFT is authorized.
Executable AST compilation must also select literal earlier headers instead of
retyping source. Actual successful edit results can ground source-effect claims;
refused edits cannot. Retain paired negative controls and fresh native/replay gates
before interpreting a corrected compiler as data quality.

The next completed diagnostic retains automatic0/6 fixed versus1/6 selected with
950 fresh calls and no unknown usage. Inspection finds a concrete direction error
in that sole accepted explanation: a prepended code is described as innermost.
The native, replay and model audits missed it. Preserve the automatic verdict and
all outcomes; this blocks campaign promotion rather than creating a manually chosen
subset. Test complete mixed-clause effect checks with actual negative/positive
public contexts. Also correct comparison binding in English prose: apostrophes,
sentence periods and explicit arrow-False markers caused technical refusals.
Keep genuine wrong comparisons, AST values, source/history and failure claims rejected.

The mixed-clause prompt revision stopped at47/49 factual controls with66 known calls,
zero unknown requests and no native work. Both original wrong-direction assertions
were still falsely accepted; corrected controls and all literal-prose cases passed.
Preserve this failure. Test a causal evidence brief generated without any assistant
assertions before factual, prefix and full judgments. Its notes are fallible critic metadata,
with source/range, chronology, provider and cost audits; they never become solver
observations. The component guide owns this opt-in candidate. Require all retained
actual positive/negative controls before a new native comparison or research pilot.

The independent-brief revision also stopped at47/49 unchanged factual controls,
with132 known fresh calls, zero unknown requests and no native work. Its isolated
intermediate direction negative passed, but the final wrong-direction assertion
was still accepted despite a correct source description. The corrected final
positive was refused for a bounded unchanged-file claim. Preserve both failures.
Next test an independent assessment of every original assertion fragment, without
the brief or compiler decision, and retain agreement with the original compiler as
a common gate. Bind complete coverage, earlier evidence and all extra provider cost;
file-scope deductions require actual retained edits and a matching submitted count.
No old verdict is repaired. All unchanged controls and fresh native/replay/audit
gates remain required before another all-stages-fresh research pilot.

The assertion-review candidate completed42/49 controls with196 known fresh calls,
zero unknown usage and no native work. Both original direction negatives and paired
corrected positives passed, but the new context omitted numeric result fields and
the executed command behind a legacy flat result. Preserve these regressions,
empty-citation technical errors and over-read navigation/bounded matching claims.
Next preserve complete original tool JSON alongside decoded text, recognize only
fully shaped and identity-matched legacy command results, and bind required
citations and stated exit values in the wire schema. Keep every unchanged control
and the original compiler's independent veto. No fixture is data quality evidence.

The complete-evidence revision completed46/49 controls with198 known fresh calls,
zero unknown requests and no public, selection or native work. Both original
wrong-direction assertions were again accepted by both critics; the bounded
zero/float statement was over-read as global equivalence. Preserve every raw
judgment and all costs. Next test a narrow, source-bound percent-format prefix
order probe and separately marked prior native language for discourse scope only.
Earlier assistant language cannot become evidence or a solver observation. Keep
all49 factual and23 public case data unchanged, preserve the independent vetoes
and require fresh actual gates before any native comparison or research pilot.

The source-prefix revision completed46/49 unchanged controls, with196 fully costed
calls,66 independently audited scopes and no native work. Both original direction
negatives are blocked by the bound source probe and both corrected positives pass;
the bounded zero/float statement also passes. The independent critic still falsely
supports the original final direction assertion, so this is bounded composed
capability rather than reliable semantic review. Three remaining technical failures
silently corrected an AST alias value, included a False marker in executable
comparison metadata and violated assertion-selector order. Preserve every raw
answer and all12 unstarted native outcomes. Next bind original expected AST members,
complete literal comparison metadata and each assessment's array position in the
wire schema. Keep all case data and every original semantic/native/replay gate.

The assertion-wire revision passed all49 factual controls, then stopped at21/23
public controls before selection and all12 native outcomes. Its independent audit
retains238 fully known fresh calls and no unknown usage. Both original wrong-direction
public contexts were accepted; the full reviewer even repeated the reversed claim.
The factual source probe still vetoes it, while the independent final assertion
assessment remains wrong. Preserve every raw judgment and the unstarted denominator.
Next expose the existing bounded source construction result beside the unchanged
assertion and exact earlier source candidates in public critic requests. This is
advisory metadata with explicit source-relevance and workspace/runtime limits, not
a forced verdict or a relaxed gate. Require unchanged actual controls and fresh
native/replay/audit evidence before any quality or research-yield claim.

The advisory source-order review revision stopped at48/49 factual controls with198
fully known fresh calls and no public, selection or native work. A diagnostic reader
used strict JSON decoding after the canonical worker audit had succeeded; a literal
ESC inside the original assertion assessment caused that metadata read to abort.
The later deterministic probe was not executed and is not counted as target detection.
The independent final assessment still supported the genuine wrong-direction claim.
Preserve all raw answers, costs and the twelve unstarted outcomes. Next align the
diagnostic assessment reader with the existing canonical record parser under a new
immutable registration, keeping original decoded values and every schema, citation,
order and semantic check. The public metadata candidate still needs actual gates.

The canonical-reader revision passed all49 factual,23 public and both selection
controls, then completed all12 diagnostic outcomes and separate independent
analysis/inspection. Both arms qualified0/6; fixed native-first/any was3/4, while
all18 selected attempts stopped before native checking. Nine actual candidate
replacements yielded no accepted recovery. Retain all36 attempts and1618 fully
known fresh calls, with historical copied expert/CPU costs separate. Genuine wrong
AST values, unseen implementation/history, budget overruns, issue misquotations,
missing checks and option loss remain failures. Independent assessments also refuse
normative references to the actual public system policy because that instruction
context is withheld. One exact143-fragment request/ordered answer conflicts with
the128-item post-validator cap. The next common candidate supplies exact earlier
system instructions only as passive instruction-scope context and aligns a bounded
complete assessment cap with the wire. Neither change proves physical permissions
or guard execution, rewrites an answer, repairs an old verdict or qualifies data.
Require original and paired negative controls, complete fresh native/replay/cost
evidence and independent audits before another source-order research pilot.

The instruction-scope revision stopped after53/54 factual controls, with213 fully
known fresh calls,71 independently audited causal scopes and no native work. Both
normative positives, both physical/guard negatives and the complete143-fragment
unseen-serializer negative passed. The remaining bounded zero/float positive was
falsely refused: the assessment recognized both listed matches, then added global
equivalence and used an outside-scope counterexample. Preserve that semantic miss,
the failed first read-only analysis helper and the separately completed second
audit. The next common candidate separates evidence-blind claim-scope planning
from evidence-dependent assessment, as described in the component guide. Keep
every original control and add paired explicit universal/exclusive negatives.
Questions are fallible metadata, never replacement reasoning or a truth verdict;
both existing vetoes and all fresh native/replay/cost gates remain. No method,
pilot, scale or SFT is selected from the failed gate.

| Priority | Next evidence |
|---|---|
| P0 | Fix false factual refusals while preserving executable AST/exit/count/failure negatives; distinguish quoted source from grounded code deductions |
| P0 | Compare fixed whole-attempt rejection with step selection before execution; verify real recovery from an actual rejected response |
| P1 | Keep identical public behavioral assertions across base/fix and detect unrelated edit losses before they enter a trajectory |
| P1 | Audit native acceptance fairness when expected diagnostic wording is not inferable from issue/base; keep verifier details controller-only |
| P1 | Test purposeful source retrieval and reasoning allocation after a qualified control exists, with matched cost and retention cases |

[SWE-Master](https://arxiv.org/html/2602.03411v1) motivates complete real thought/action
rollouts, executable feedback, successful-trace filtering and observation masking.
[Open-SWE-Traces](https://arxiv.org/html/2606.16038v1) motivates explicit rejection of
unfinished interactions and malformed tools while preserving native reasoning.
[Hindsight Hint Distillation](https://arxiv.org/html/2605.11556v1) uses ground-truth-derived
hints, so its conditional rollouts do not establish our stricter issue-only information
boundary. We use independent public re-solving without any transferred expert hint or
plan. [AutoCompact](https://arxiv.org/html/2610.02163v1) motivates context handling;
published gains are not our measurements. Component usage and export gates are owned
by [the trajectory guide](../../src/gemma4_agent/trajectories/README.md).

[AgentPro](https://aclanthology.org/2025.emnlp-main.506/) motivates testing process
selection before continuing an erroneous reasoning path. If qualified rollouts still
fail mainly on unsupported intermediate explanations, a later registered branch can
sample alternative responses from the identical public prefix and execute only a
passing candidate, preserving every rejected call and its cost. No critic advice,
reference solution or future observation would enter the selected solver request.
This is a proposed adaptation, not a reproduction of AgentPro's MCTS/reward training.
[Step Rejection Fine-Tuning](https://arxiv.org/html/2605.10674v1) retains erroneous
context while masking harmful targets; that is a distinct recovery-data option,
not permission to export erroneous reasoning into the current strict positive set.
Its reported imperfect harmful-step detection also reinforces the need to calibrate
automatic critics against actual positive and negative execution evidence.

The following paragraphs preserve preceding phase decisions and outcomes. Their
earlier no-training restrictions are superseded only by the explicitly authorized
old-action SFT comparison above; no publishing or submission is authorized.

On2026-10-11 the user rejected the low-yield manual-selection factory and authorized
a scalable automatic revision. The current gate is version6 eligibility limited to
complete solution disclosure or essential issue/patch mismatch, real reference-aware
tool generation, evidence-preserving actions-only compression and clean replay,
followed by automatic semantic/native/lineage/token acceptance. Manual observations
are diagnostic feedback, not per-record export decisions. The implementation owner is
[the trajectory component](../../src/gemma4_agent/trajectories/README.md#automated-collection-revision).
Actual eligibility positive/negative probes and three fresh real task replays
passed before [experiment351](../../experiments/2026-10-11_351_glm-automatic-action-sft100/experiment.md),
a registered fresh fixed100 comparison with automatic selection and no reused
diagnostic outcomes. Experiment351 completed all100 outcomes with36 automatic and
independently audited action traces. Historical350
and its manual subset remain immutable; new results must distinguish eligibility,
generation, compression, execution, native and operational failures. Do not conflate
failed public-check construction with proven bad tasks. No training is authorized.
The preceding indexed40-tool dispatchers were stopped before inference after the
user requested higher limits and stronger three-stage prompts. Their frozen inputs
remain preserved. The unexecuted source-grounded60-tool dispatcher was also stopped
before inference when the user requested proof of fixes for all three stages.
A separately frozen dispatcher now gates a bundled revision with schema-constrained actual stage responses and immutable
path/line/index bounds and an impossible-compression preflight, alongside the rewritten
three-stage prompts, canonical paths, actual shell-source visibility and issue-directed
navigation. The public student action policy also removes contradictory one-check,
forced unread-edit and new-check prohibitions; the teacher base already permits real
behavior verification. Pin the complete effective policies in the new registration.
It keeps32K context,8K generated and360 estimatedL4 seconds. Actual captured
positive/negative source checks and backend grammar compilation passed. The preceding
three-task gate accepted two tasks; mixed shell output could not unambiguously bind
source to edit anchors in the third task. That evidence remains rejected. The new
generation guidance requires direct read_file anchors before production edits,
keeps existing tests untouched and creates temporary checks with literal heredocs.
That prompt-only revision still produced existing-test edits and accepted two of
three diagnostic tasks. The subsequent candidate enforces a public file-write
guard in teacher and replay, records counted denials and independently checks the
unfiltered original workspace diff. Actual SDK denial/source-edit/temporary-check
execution and protected shell-write detection passed; captured valid executions
remain accepted and the test-mutating execution is rejected before compression.
Fresh eligibility and complete three-task replay/native/independent-audit gates must
pass before a fresh identical100 campaign. No diagnostic outcomes may be reused.
The file-guard diagnostic still found missing edit-anchor observations, omitted final
submission and oversized replay sequences. One mandatory original pytest command
took84.8s and its shortened replay repeatedly hit the unchanged60s watchdog.
A sequential correction adds an actual counted unread-anchor guard, initial student
budget/headroom guidance, explicit mandatory terminal submission in compressor inputs
and preflight feedback for observed mandatory command overruns. Real SDK capability
and the same fresh three-case full pipeline gates must pass before full registration;
local tests alone do not establish readiness or yield. No gate or export is manually
selected, and neither observations nor executed arguments are rewritten to fit.
The next fresh three-case gate accepted3/3, and352 started briefly, completing three
automatically audited records before an operational stop. A discarded native-positive
gate original exposed unsupported shell-created assertion scripts: its check passed
after the final edit but the tracker ignored the literal shell creation/update route.
Preserve352's three completed and97 unfinished outcomes, six unknown interrupted
requests and frozen inputs; never resume it or count it as a full-cohort comparison.
The sequential correction recognizes a bounded literal temporary-script protocol,
retains creation/update/setup dependencies and rejects new replay command failures.
Actual SDK execution and captured causal regression passed. The fresh three-case
full pipeline accepted3/3 with complete provider cost, and all17 eligibility/schema
fixtures passed. [Experiment353](../../experiments/2026-10-11_353_glm-automatic-shell-probe-sft100/experiment.md)
completed all100 outcomes:88 eligible,86 native/causal-qualified teacher solutions,
76 producer-accepted replays and63 independently audited automatic SFT records.
Eligibility excluded11 disclosed solutions and one unsupported patch, with no
format failures. Thirteen additional audit rejections hit the legacy native-origin
requirement on actual public file/source guard denials. A separately registered
[guard-origin audit](../../experiments/2026-10-11_353_glm-automatic-shell-probe-sft100/experiment.md#derived-guard-origin-audit)
recomputed their actual lineage and produced76 automatic records, preserving the
original63-record export and adding no model calls or manual selection. Compared with351,
the bundled system exports27 more records on the same100 cohort; budgets/tools
also changed, so no isolated prompt effect or student benefit is established.
No diagnostic outcomes were reused. The controller, server and owned native daemon
exited; GPUs4–7 were released. Two interrupted teacher sessions retain unknown
additional usage;3991 recorded calls have complete usage, but total factory cost
is not fully known. No training was started. Preserve351–353 inputs and outcomes;
never restart completed controllers or silently rewrite rejected audit results.
The user on2026-10-12 stopped compression refinement and selected the earlier
76/100 automated factory for1000-task collection. Restore only the trajectory
implementation, CLI and matching tests from353's separately registered
`audit-observed-guards-v4/source`; its guard-origin audit approved76 originals with
SHA256 `cb9dd53257081c230a05e73513d56430aa0d69a835060e97eb9118f935d541ef`.
Preserve all353–357 inputs, outcomes and rejected branches. Completed357 produced
F63/100 and G75/100; it does not replace the user-selected factory. No subsequent
compression candidate or queued analysis should start from the abandoned plan.

The restored implementation reproduced76/100 and the same approved export bytes;
restoration commit71a6cb75 is pushed. The registered scale collection is
[358](../../experiments/2026-10-12_358_glm-restore76-sft1000/experiment.md):1000 tasks
from591 owner families, with fresh judging, teacher execution and compression for
every ID. Its frozen source pool contains2226 native-accepted records;29 lack pinned
environment archives before research, leaving2197 materializable records. Unchanged
evaluation-family exclusions remove368 more, and the original seeded family round
robin selects1000. These availability exclusions are not teacher failures or judging
rejections. The prior100 overlap is99, but no prior outcomes or traces are reused.

On2026-10-13 the user required reasoning in SFT and a corrected restart. Collection358
was stopped at977 terminal outcomes and643 producer acceptances, preserving originals,
retries, its storage-adapter continuation and interrupted unknown usage. These are
partial action-SFT outcomes, not a final approved reasoning dataset. Never resume358.

On2026-10-14 the user restored GPU access and authorized a new factory architecture.
Stopped359 has63 terminal outcomes and37 independently audited producer records;
semantic inspection found unavailable-prefix claims, rationale/action mismatch,
repetition and unfinished original requirements. Preserve these outcomes. The current
gate is actual positive/negative GLM/native compatibility for the separately frozen
natural online-reasoning candidate: eligibility, private expert solve, independent
short public re-solving and fresh replay, then automatic public semantic/native and
lineage/token/mask audits. All public reasoning is actual model output generated before
execution; no post-hoc rewriting or expert/reference context reaches that solver.
Diagnostic expert reuse is declared and never becomes full-cohort yield. No manual
per-record selection, training, publishing or submission is authorized. Component
details belong in the [trajectory guide](../../src/gemma4_agent/trajectories/README.md#natural-online-reasoning-candidate).

The preceding gate was actual GLM/native compatibility for version7 causal_reasoning,
then a separately frozen fresh1000-task collection retaining358's exact task order,
snapshots and environment identities. Restore substantive reasoning and final answers
to actual Gemma loss targets. Prefix writers and automatic critics see only original
issues, prior public observations and the pending action, with no private reference
or future results. Literal citations, bounded local revisions and two complete semantic
checks supplement native verification, lineage, full cost and token/mask audits.
No manual per-record selection, training, publishing or submission is authorized.
Keep32768 context/sequence,8192 generated tokens INCLUDING reasoning,360 estimated
L4 seconds and7200-second reserve. Preserve all earlier branches and unknown costs;
do not weaken gates or silently rewrite the frozen action-only campaign.
The completion statements below describe the prior factory, not the current gate.

On2026-10-10 the user stopped harness search and authorized implementation of a
100-task verified teacher-trajectory pilot for later SFT/RL. Experiments339–344
are aborted and inconclusive; preserve their frozen inputs and partial outcomes.
Do not restart the old controllers. The new current gate is a pinned readable
w4-nvg policy, exact GLM-5.3-Flash serving, a training-disjoint mined task subset,
and solve→independent verification→compact action replay→verification→export.
The user authorized wide-budget solving, independent verification, action-only
compression, fresh replay and Gemma-tokenizer SFT export on100 diverse mined tasks.
[Experiment345](../../experiments/2026-10-10_345_glm-w4-verified-compression100/experiment.md)
froze the cohort. Its five-task gate produced no independently verified solution
in15 attempts and exposed context overflow. Preserve those outcomes; do not resume
that implementation. [Experiment346](../../experiments/2026-10-10_346_glm-w4-compaction-compression100/experiment.md)
retained exactly the100 IDs and environments with separately frozen context
compaction, complete request accounting and consistent compression/student checks.
Actual GLM tool execution, compaction and fresh compressed replay fixtures gate
the full100-task collection with8 workers. The user subsequently stopped this blind
collection and authorized GLM to see the correct production patch. Preserve its
partial outcomes and interrupted usage; do not resume345 or346. The active gate is
[Experiment347](../../experiments/2026-10-10_347_glm-reference-guided100/experiment.md),
a separately frozen reference-guided100 revision: correct production patch and
real base excerpts are private teacher inputs; original issue, real source actions
and fresh observations form the student sequence. Withheld tests stay private.
Require reference equality, repeated independent verification, complete provider
cost and exact student-template isolation before registration and export. Its actual
two-task GLM gate passed first attempt and independent SFT audit. Its completed
100-task run produced88 audited records, with12 preserved rejections.
[Experiment348](../../experiments/2026-10-10_348_glm-reference-grounding100/experiment.md)
completed the identical100-task comparison after a three-task actual GLM/native/audit
gate corrected official read-line boundaries and known optional whitespace-check
failures. Its final96-record export passed both complete audits, retaining all88
parent successes and adding8. Four rejected tasks remain recorded. The fixed100
SFT collection gate is complete; training and actual Gemma/L4 deployment quality
remain separate, unexecuted gates. Preserve both runs and their complete comparison. A literal production-hunk catalog prevents corrupted edit strings:
GLM selects actions and writes brief intentions; the executor obtains observations.
This is privileged reconstruction yield, not blind solve quality. Only independently verified and
Gemma-budgeted replay records qualify for SFT; no export yield is assumed. Component usage and export contracts
are in [trajectories](../../src/gemma4_agent/trajectories/README.md). This changes
the previous A+B prerequisite for this teacher pilot; it does not start training
or establish deployment quality. Native task acceptance still requires overlap
isolation and solver/verifier compatibility before trajectories become training data.

On2026-10-11 the user requested a semantic review of all collected traces and then
replaced reconstruction with three-stage collection: issue/patch alignment judgment,
actual reference-aware teacher tool execution, and evidence-preserving compressed
replay. The96 old records remain frozen; native replay acceptance does not establish
full-agent SFT suitability. The review is recorded beside experiment348. The current
gate is actual positive/negative GLM/native execution of the new mode, including
meaningful search, visible source diagnosis and unchanged public base/current checks,
followed by a separately frozen identical100-task collection and independent audit.
Compression must preserve necessary causal evidence; context overflow rejects instead
of silently discarding it. Implementation and prompt ownership are in the
[trajectory component](../../src/gemma4_agent/trajectories/README.md#historical-three-stage-collection).
No training starts from this change.

[Experiment349](../../experiments/2026-10-11_349_glm-reference-rollout-quality100/experiment.md)
was stopped after23/100 completed outcomes because private patch braces were
interpreted as ADK session-state placeholders. Preserve the partial results and
unknown interrupted usage; do not restart its frozen controller. Its sole automatic
acceptance is manually held for a future-observation claim; no349 record is approved
for training. The current gate is actual ADK literal instruction delivery and GLM
rollout/replay of a separately frozen correction, followed by a fresh identical100
collection. Original policy placeholders must resolve once; private source is data.
Actual positive/negative GLM/native fixtures, causal-prefix/final-summary checks and
an original-error recovery replay passed before registration; fixture counts and
cost remain separate. The current completion gate is all100 outcomes, complete
independent observation/usage/native/token audit and manual semantic review of every
accepted record. Automatic/native acceptance is not final training approval.
Keep rejected originals/compressions and alignment skips in the fixed denominator.

[Experiment350](../../experiments/2026-10-11_350_glm-literal-rollout-quality100/experiment.md)
restarts the same100 tasks with fresh judgment and generation after actual ADK
literal-source delivery, two positive complete replay cases, two negative alignment
cases, causal-prefix/final-summary probes and native original-error recovery checks.
The additional brace-bearing case reached native verification but remained rejected
by causal/compression gates; that rejection stays recorded. Preserve all technical
cases separately, including manual scope caveats; they establish capability rather
than training-data approval. Experiment350 now has all100 terminal outcomes, including
one separately registered operational Docker-cleanup rejection after the controller
exited. Exact registered-source independent audit accepted23; manual inspection of
all23 approved seven and held sixteen. The separately pinned curator produced the
nonempty approved subset/provenance; the requested fixed100 dataset gate is complete.
Current350 provider cost is fully known; historical interrupted pilots remain
separate. No training or Gemma/L4 quality claim follows.

A separately prepared revision addresses manual-review failures without changing350:
protect observed supporting source/context and write each action intention from only
its preceding fresh replay evidence. Implementation and actual compatibility gates
are owned by the [trajectory component](../../src/gemma4_agent/trajectories/README.md#prefix-only-annotation-revision).
CPU checks alone do not qualify it for collection. Two separately frozen two-case
version5 checks have completed real replay, native verification and independent
audits; all four automatic candidates were inspected manually. The shorter revision
corrects the numeric cause and preserves source/error recovery but still has
intention-coherence and exact-exception-grounding holds. Keep these diagnostic
branches without promoting a full collection. They reuse350 originals/judgments;
incremental inference cost excludes copied provider history. The requested approved
fixed100 dataset is complete. Do not add fixture outcomes or automatically launch
another100-task collection/training. Automatic exports, holds and limitations remain
preserved beside the approved subset. A future producer needs a complete actual
manual compatibility gate before registration.

The user changed the active evaluation campaign to exact external317 (cv_v2) and
requires deployable Kaggle packages for every new comparison. All previous native
runs and queues were stopped with their evidence retained. Completed native mini-SWE
and live-SWE results provide source references; incomplete methods have no established
best score. Their latest usable policies are references for explicitly declared ports.

All seven Kaggle packages passed compilation, registered tool/skill execution and a
small synthetic end-to-end scoring fixture on Andrey's pinned backend. Agentless uses
independent stage contexts with state outputs passed in instructions; final validation
alone exposes submission. These technical checks establish compatibility, not quality.

Experiments 018–024 were stopped after real tasks exposed missing stage reports,
an unavailable search function name in our routing instruction and the SDK's implicit
500-call cap despite null budgets. Preserve their partial outcomes as inconclusive.
Experiments 025–031 passed fresh technical probes but were stopped after the user
changed the desired speed/cost policy. Preserve their partial observations and frozen
unbounded inputs. The active comparison now includes mini-SWE, live-SWE, SWE-agent,
Agentless, OpenHands, OpenCode, Qwen Code and Andrey's exact no-LoRA sub1 baseline.
All eight use exact external317 and the same explicit sub1 budget profile from the
[validation contract](../../skills/gemma4-developer-agent/validation.md). Four shared
TP1 servers on GPUs 4–7 batch a measured number of independent workers.
Experiments 032–039 passed tiny technical fixtures but were stopped when real
32-worker load produced duplicate in-flight requests and queue growth. Preserve
their partial outcomes. The corrected transport observes direct SDK connections,
closes them on cancellation and starts with Andrey's 12 workers per GPU. Agentless
localization stages now receive localization-only budget guidance. Experiments
040–047 completed all 317 observations per method with
12 workers per GPU. The baseline package remains byte-for-byte identical to the
captured current sub1; the seven other packages retain declared ADK substitutions.
The outcome and trace analyses are recorded beside each experiment. Experiments
056–063 tested one recovery descendant per method plus an unchanged baseline
repeat: compact instructions, bounded reads/exact edits, source-only repair and
prompt termination after submission. Agentless replaces unbounded localization
loops with a tool-free query planner and one repair/validation stage. Generation
budgets change explicitly; task caps, task order, scorer and backend stay fixed.
Experiments 056–063 were aborted with 67–68 observations per method after all four
shared serving API event loops stalled in Gemma4 array parsing. Preserve every
partial outcome; these measurements cannot establish solver gains. A hash-pinned
serving parser repair passed fresh compatibility gates for all eight packages.
Experiments 064–071 completed all 317 observations per method under the repaired
runtime. The unchanged baseline has the highest observed solve count. Agentless,
OpenHands and Qwen Code improved over their previous completed comparisons, while
OpenCode regressed; these differences also include a changed serving parser and
unseeded repeat variation. Results and paired differences belong in the run index.
The campaign completed 2536 observations in 4 hours 38 minutes, without serving
health aborts. All frozen input hashes were verified. The baseline has complete
virtual L4 usage accounting; the seven ports have 1–3 observations each with unknown
usage, so their deployment budget qualification remains incomplete.
The failed and successful traces have been audited, and five targeted regression
comparisons completed 3920 observations across 122 registrations. These are repeated
adaptive debugging tasks, not 3920 unique tasks or a new complete external317 score.
They did not establish an improvement for every method; weakened candidates were
rejected. The [executor-clock review](../../experiments/2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#research-clock-correction)
identified a research timing confound that must be corrected for both controls and
descendants. Repeating the guarded-tool comparison under the corrected common clock
did not recover every method. The staged shell-helper descendants also failed to
terminate initialization reliably on actual issue inputs despite tiny fixture PASS;
their losses and useful successful branches are recorded in experiments 162–193.
The stock-tool and generation-budget comparison completed experiments 194–217.
Mini-SWE fast gained two net cases, stock-tool OpenHands gained two and baseline
fast gained two on forty adaptive tasks, with retained-case losses in each branch.
They require follow-up rather than promotion. Negative and tied branches remain
rejected, and the SWE-agent stock-tool workflow omission is explicitly documented.
The
[latest cross-method review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#latest-cross-method-and-andrey-review)
also separates Andrey's larger-budget references from submission candidates and
identifies an evaluator SDK difference. Experiments 218–242 completed the
complete-repair/import-versus-existing-test comparison on a twenty-task matched debugging
study with twelve successful-case controls and eight observed failure cases under
the common frozen official SDK update. The complete readable Andrey w4-nvg package
is a normalized-budget reference against the same baseline control; its prompt/tool/
sampling source hashes and runtime differences are retained. All 500 observations
completed. Mini import, live test, SWE import, OpenHands test, OpenCode test and
Qwen import had positive net counts; only OpenCode test lost no successful control
in this small cohort. Agentless descendants and both baseline descendants failed
to improve the matched solve count and are rejected. The readable Andrey reference
gained four/lost two. None is promoted from twenty adaptive tasks. Compilation,
actual tools and end-to-end fixture gates passed before research registration.
Preserve old SDK results and use contemporaneous controls;
SDK differences cannot be interpreted as isolated solver improvements. Then
compare justified retained descendants on complete external317. The user changed
the next research allocation to at most 360 seconds on 2026-10-10 and requested
continuous iterations toward the strongest combined harness. Keep completed 240-second
comparisons frozen; new six-minute comparisons need contemporaneous controls and
the same global runtime acceptance rule. Iterate alpha candidates now using the
reviewed useful components and rejected failure mechanisms; improving all eight
families first is no longer a prerequisite under this steering. Alpha candidates
must beat matched controls, retain previously solved behavior and fit measured
aggregate cost before promotion. A 240-second prompt finish target inside the
360-second hard allocation is a tested hypothesis, not an enforced deadline.
Avoid unproductive helper initialization and repeated multi-stage localization;
extra stages require evidence that their gain repays their model/tool cost.
The first alpha study freezes six new generic policy variants and five six-minute
reference controls on the same forty-task diagnostic cohort. Import versus visible
contract/import, existing-test versus adaptive verification and fast/deep generation
are explicit hypotheses. All eleven passed official CPU compilation and actual
execution/HTTP sampling/context/fixture gates. Experiments 243–253 completed all
440 observations after 218–242 with 48 independent workers on GPUs 4–7.
Small positive alpha counts retain losses and do not establish a winner; fast/deep
and other tied or negative branches are rejected. The
[completed alpha review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#first-alpha-comparison-243253)
owns scores, matched cases and timing qualifications. Preserve their frozen inputs.
Experiments 254–267 completed all 560 observations. Only the OpenHands and Qwen
branches have small positive counts, with retained-case losses and unstable
unseeded evidence; neither is promoted. The other family/reference branches tie
or regress. The [retention review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#retention-screening-254267)
owns all scores, usage defects and the 59 changed-case reviews. Six controls
duplicate the full issue and hints already supplied by the SDK user message,
overflowing one initial context; this is a separate minimal-fix hypothesis.
Experiments 268–271 completed all 160 observations. Alpha boundary review gains
six and loses three tasks, while smaller Andrey generation allowances regress;
neither is promoted. The [boundary/generation review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#boundary-and-generation-comparison-268271)
owns every changed pair and the measured uncapped-compaction tail risk. Cohort
proxy costs fit the reserve, but full317 and real L4 runtime remain open gates.
Experiments 272–277 completed all240 outcomes. The single-payload SWE branch and
unchanged OpenHands repeat regress and are rejected; Qwen's small repeat gain
retains losses and remains inconclusive. The [completed comparison](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#single-payload-and-repeat-comparison-272277)
owns all24 changed pairs, missing usage and the expensive official compaction tail.
No new candidate is promoted. Experiments278–280 completed all120 outcomes.
Boundary's repeat net+1 retains three successful-control losses; only its CRLF
gain repeats. The [repeat review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#boundary-repeat-278280)
owns every changed pair and incomplete baseline context-error usage.
Experiments281–283 passed fresh actual gates and completed120 outcomes for a
generic filtered-submission response contract and unchanged alpha/baseline controls.
The [finish review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#filtered-finish-comparison-281283)
owns all20 changed pairs and the reduction in terminal actions without a mean-time
gain. No candidate is promoted. Repeat the small unstable gain unchanged.
Experiments284–286 completed120 outcomes. The behavioral-verification descendant
regresses and fails the fitted reserve; it is rejected. The [behavior review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#boundary-behavior-comparison-284286)
owns all26 changed pairs, check-route noncompliance and the retained failure denominator.
Experiments287–289 completed another120 unchanged filtered-finish observations.
Its second net+1 versus alpha still ties baseline, retains losses and supplies no
overall speed gain. The [repeat review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#filtered-finish-repeat-287289)
owns all20 changed pairs and the unsuccessful empty-patch correction branch.
No candidate is promoted. Experiments290–292 completed all120 outcomes. Separate
argument guidance regresses and fails the fitted reserve; reject it. Shell editing
has a positive matched count with retained losses and an interval including zero.
The [tool argument review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#tool-argument-comparison-290292)
owns all13 changed pairs,24 distinct sides, syntax/schema mechanisms and complete
compaction overshoot. Repeat the exact shell package against the unchanged baseline
on the same40 failure/retention tasks. Preserve repair/import policy, bounded reads,
sampling and six-minute caps; no gain is inferred from schema validity alone.
Experiments293–294 completed all80 repeat observations. The shell gain does not
reproduce; retain all five changed pairs, exploratory timeouts and incomplete
baseline DVC usage. The [repeat review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#shell-edit-repeat293294)
owns the combined repeated-task denominator and successful/failing mechanisms.
No unchanged full317 advancement is justified. The next registered comparison
retains both controls and tests generic literal/count guidance separately from
baseline output6144 with thinking4096 retained. Require fresh actual gates and
complete matched retention/cost evidence; neither changes the official compactor.
Experiments295–298 completed all160 observations. Literal guidance gives13/40
versus12/40 baseline and10/40 shell, with retained losses and paired intervals
including zero. The [literal/headroom review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#literal-and-context-headroom295298)
owns all41 changed comparison pairs,59 distinct sides and the incomplete-cost
qualification. Shell has no stable repeated gain. Output6144 eliminates the observed
DVC reservation rejection but still fails that task and regresses to11/40 overall;
its cohort timing has complete usage and fits the reserve. No candidate is promoted.
Repeat the exact literal and baseline, retain unchanged6144 as a diagnostic
reference and test only6144 output in the literal descendant. Thinking4096,
official compactor, tools and all other caps remain unchanged. Fresh actual
execution gates precede registration of the next160 observations on the same40 IDs.
Experiments299–302 completed160 outcomes:10/10/8/11 PASS per40 tasks. Literal
guidance does not reproduce a gain;6144 alone regresses again. Combined302 gains
three tasks without losses against301 but retains four losses against299 and
three against300. The [repeat review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#literal-and-headroom-repeat299302)
owns all33 changed comparison pairs,45 distinct sides and complete compaction
overshoots.302 narrowly fits the cohort reserve and cannot qualify deployment.
No candidate advances to full317. Experiments303–306 passed fresh actual HTTP
sampling/context/fixture gates and started their160-observation comparison with
48 workers on GPUs4–7. The comparison changes only root sampling
temperature0.2 to0 within unchanged baseline299 and combined302 policies, with
both exact0.2 controls. Greedy decoding is not a deterministic-batching guarantee.
All160 outcomes completed:11/13/8/10 PASS per40 tasks.304 gains four/loses two
against303 and has complete usage, but its interval includes zero.306 gains six/
loses four against305 while remaining below baseline with incomplete DVC usage.
The [completed temperature review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#completed-temperature-results)
owns all44 changed pairs,57 sides,13 greedy successes and retained full cost.
Repeat304 unchanged against303. Test roottemperature0 in the earlier shell-edit
policy against its exact0.2 control and greedy baseline;43 malformed edit calls
justify this interaction check. No candidate advances to full317.
Experiments307–310 passed fresh actual HTTP/context/execution gates and started
the registered160-observation comparison on the same40 IDs.307/308 repeat the
exact303/304 packages;309 retains296 shell-edit policy at0.2, and310 changes
only its root temperature to0. The shell policy retains bounded read_file and
structural lookup tools; source edits use run_command. Primary comparisons are
308 versus307 and310 versus309, with310 versus308 declared as a policy/tools
interaction. Require complete outcomes and retained-case/cost review before
selection. All160 outcomes completed:12/12/12/10 PASS per40. Greedy baseline's
net0 repeat does not establish a quality gain;shell greedy regresses and lacks
DVC usage. The [completed review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#temperature-repeat-and-shell-interaction307310)
owns all46 changed pairs,47 sides,46 successful patches and complete cost.
No full317 advancement is justified. Next isolate a bounded behavioral verification
route in baseline at both root temperatures with unchanged controls. Preserve
localization,tools,sampling and caps;do not assume the earlier rejected alpha
behavioral fork transfers. Experiments311–314 passed fresh actual HTTP/context/execution gates and started
160 observations on the same40 IDs with48 workers on GPUs4–7. The
[registered comparison](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-behavioral-verification311314)
owns312 versus311 and314 versus313. Wait for complete outcomes;inspect actual
verification compliance,all matched gains/losses,retained solves and full cost.
All160 outcomes completed:10/13/12/10 PASS per40.312 has an inconclusive net+3
but fails usage/reserve;314 regresses.No candidate advances.The completed
[review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-behavioral-verification311314)
owns28 changed pairs,45 successful implementations,the scratch-tool path mismatch,
misleading print-only probes and missing official compaction usage.Next isolate
inline verification without new fixtures/files,then an edit-first precedence
contract,against exact contemporaneous import/behavior0.2 controls.Require actual
gates,complete retention and full cost before repeat or unchanged full317.
Experiments315–318 passed fresh actual gates and started160 observations with48
workers on GPUs4–7.The [comparison](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-inline-and-edit-first315318)
owns317 versus316 and318 versus317,with exact315 import and316 behavior controls.
All160 outcomes completed:13/8/11/15 PASS per40.316 regresses;317 remains below
baseline;318 has an inconclusive net+2 versus baseline and fails reserve by846s.
The completed review owns36 changed pairs,47 successful patches and unenforced
inline/edit-first routes.No candidate advances.Next isolate edit-first precedence
in the cheaper import baseline and no-existing-test inline verification in318,
with both exact contemporaneous controls.Require fresh actual gates,complete
retention and full cost;318 remains an unpromoted diagnostic reference.
Experiments319–322 passed fresh actual gates and started160 observations with48
workers on GPUs4–7.The [comparison](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-check-route319322)
owns321 versus319(import precedence) and322 versus320(inline-only),with exact315
and318 controls.Keep both new hypotheses separate;review complete matched repairs,
actual compliance,retention and full cost before selection.
All160 observations completed:10/12/10/13 PASS per40.321 has no net gain;322 has
an inconclusive net+3 versus baseline,retained losses and18-second proxy reserve
margin;320 has one unknown model usage.The completed review owns36 changed pairs,
45 successful patches and all unresolved denominators.No deployment promotion.
The user challenged40-task candidate assessment;next compare full systems on all
317 exact external_dev IDs with contemporaneous controls.Small cohorts serve bug
checks only. The next eight full systems comprise exact import and inline controls,
two fresh-context read-only patch reviewers (required or conditional), and four
source-expert systems (source analysis or implementation, each with medium or
deep expert generation). Optional AgentTools were ignored in all six technical
descendants; the actual-role gate rejected the v1 campaign before any research
registration. Its frozen inputs remain technical evidence. Revised systems use
explicit SequentialAgent stages and output_key handoffs: implement/review/finalize
or expert/finalize. Only the final stage can submit. These are bundled changes,
not isolated prompt or sampling ablations. Delegation and review costs share the
360-second budget; per-stage action bounds and review skip conditions are guidance.
Require actual nested source/tool/usage/result delivery gates, then complete
matched quality, retention and total cost. No candidate is a combined oracle.
The initial explicit-stage series323–330 was stopped after actual HTTP inspection
found the first issue duplicated in system and SDK user messages. Preserve its
incomplete outcomes and frozen inputs. Corrected packages require one complete
issue per first stage request: SDK user delivery initially, instruction state in
later fresh stages. Restart all eight full317 arms with contemporaneous controls
after this additional compatibility gate; do not rank the stopped series.
Experiments331–338 completed all2536 observations after fresh actual gates. The
[completed systems review](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-full-systems331338)
owns paired gains/losses, mechanisms and cost.331 remains the quality reference;
none of the staged descendants improves it, and missing usage prevents every arm
from runtime qualification. Reject current333–338 packages and preserve332 as an
unpromoted diagnostic. Proceed with the prepared six-arm fixed159 structural study
only after actual packaged component gates; keep contemporaneous controls. The target127/317 is an
objective, not an achieved result. After complete review, prioritize structural
descendants addressing measured remaining failures: source slices connecting
changed APIs to callers/exports/default consumers, cheaper navigation followed
by deeper repair reasoning, bounded executable checks, and reversible alternative
repairs when concrete evidence contradicts the first patch. Do not add all mechanisms
at once or assume that another prompt paragraph realizes a new architecture.
A full317 development system comparison is authorized despite inconclusive small
screening;this is evaluation,not promotion or an independent blind result.
Keep one active controller and one sequenced follow-up; preserve frozen inputs
and full overshooting usage, without serving clamps. Technical packages and
specifications remain under .runtime/diagnostics/alpha-search/20261010.
The user subsequently authorized fixed159-task comparisons to accelerate search.
Future structural comparisons use search_half_v1 with contemporaneous controls;
exp331–338 retain their full317 inputs. Promising unchanged packages advance to
complete matched external317 confirmation. The cohort protocol belongs in cv_v2.
Prepare single-loop component comparisons for compact contract/caller source
context, syntax-guarded exact edits and discriminating base/current import probes,
separately and combined, against both exact baseline and a common coherent-loop
control. These address prior missed consumers, edit payload errors and self-confirming
checks without another compulsory long source-analysis stage. Keep inherited
sampling and shared costs; require actual packaged feature execution before research
registration. Generated assertions and lexical relations remain diagnostics.
The first six technical fixtures solved the public-default example but bypassed all
four declared script-bearing mechanisms; v3 was rejected before any research
registration. Preserve its traces. Revise only early skill-loading guidance in
new packages and repeat actual feature gates; do not accept a solved fixture
without executed mechanisms or mutate prior inputs. Early loading enabled the
combined and edit routes; separate context/probe still bypassed their routes on
the generic fixture. Keep these rejected technical observations. The next fixture
explicitly requests available script dispatch without changing solver bytes or
external task issues. This tests capability; quality runs must separately audit
actual adoption, retention and total overhead.
Experiments339–344 passed fresh actual dispatch, issue, usage and retention gates
and started954 observations on the fixed159 IDs before the user stopped the series. The
[component comparison](../../experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#contract-components339344)
owns controls, technical-gate limitations and the incomplete stop record. Its
controller, servers and waiting completed-analysis job were stopped; preserve
all frozen inputs and partial traces. No candidate is selected from this series.
An independently prepared thought-history fork retains internal reasoning while
omitting prior thoughts through permitted YAML. Pinned SDK CPU execution confirms
the serialization distinction and preserved usage; no actual-model gate or quality
claim exists yet. After the active comparison, consider it with contemporaneous
controls against measured context/compaction losses. It does not cap the official
compactor or alter active frozen inputs.
Preserve the full development denominator and resolve missing usage accounting
before candidate promotion. Preserve package hashes and declared substitutions;
ADK ports are not native reproductions, and the H200 token fit does not certify
real L4 compliance or competition parser parity.

Validation and protected historical pools belong in [validation.md](../../skills/gemma4-developer-agent/validation.md).
Run registration belongs in [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Technical compatibility checks stay in .runtime/diagnostics; measured research
outcomes belong in the [run index](../../experiments/README.md).

The GitHub data pipeline has a verified CPU pilot and resumable collection. The
new teacher pilot has started wide GLM inference and verified compression. Gemma
training and final submission selection have not started.
