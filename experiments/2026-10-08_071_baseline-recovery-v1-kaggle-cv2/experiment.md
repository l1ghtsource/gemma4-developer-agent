# 2026-10-08_071_baseline-recovery-v1-kaggle-cv2

Hypothesis: Measure repeat variation of the unchanged sub1 control.

Parent: 2026-10-08_047_baseline-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'timeout_seconds': 300, 'max_tool_calls': 45, 'max_time_minutes': 4.5, 'max_turns': 80}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_063_baseline-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 91 PASS (28.71%), repository macro 28.87%. The previous completed method run 2026-10-08_047_baseline-kaggle-cv2 recorded 84 PASS; the raw difference is +7. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 0 exclusive PASS and misses 0 baseline PASS.

Outcome counts: {'timeout': 202, 'pass': 91, 'fail': 21, 'agent_error': 3}. Provider-usage accounting is incomplete for 0 observations. The recorded 120-task virtual-L4 projection is 9.19 hours; complete provider usage supports this fit estimate, but real L4 memory and runtime remain unverified. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 1 | 1 |
| edit_contract | 119 | 54 |
| invalid_source | 4 | 4 |
| no_edit_before_timeout | 15 | 0 |
| post_submission_actions | 39 | 58 |
| test_modification | 5 | 2 |
| verification_patch_conflict | 3 | 0 |
| verification_setup_loop | 8 | 2 |

| Evaluator observation | Cases |
|---|---:|
| multiple_failed_tests | 55 |
| no_non_scaffold_patch | 119 |
| pass | 91 |
| one_failed_with_other_passes | 42 |
| syntax | 2 |
| patch_application | 3 |
| collection | 2 |
| other_test_failure | 2 |
| one_failed_without_other_passes | 1 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 48 | 18 |
| command_error | 211 | 68 |
| edit_mismatch | 126 | 40 |
| edit_or_skill_error | 111 | 48 |
| fixture | 1 | 2 |
| missing_dependency | 44 | 10 |
| search_miss | 157 | 51 |
| syntax | 2 | 4 |
| timeout | 17 | 14 |
| wrong_path | 38 | 36 |

### Budget and termination

Provider-usage accounting is complete in 317/317 cases. Automatic compaction consumed 13.1% of observed output tokens. Successful cases contain 1075 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 21/91 |
| 20 | 36/91 |
| 25 | 53/91 |
| 30 | 75/91 |
| 35 | 83/91 |
| 40 | 90/91 |
| 45 | 91/91 |

Only 23/91 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 198/317 cases. Their median observed output before that action was 4022 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

This contemporaneous control has the highest raw score, 91/317, and few test modifications. Its strongest repairs honor the literal requirement and follow the public entry point rather than implementing a remembered upstream change. It must remain a matched-budget reference.

Failure examples reviewed:

- `x_amaranth-lang__amaranth-1570`: Replacing the None warning with a TypeError did not preserve the required source-location error format or update the self-elaboration error. The evaluator failed two cases and passed 118. Exception class alone was an incomplete contract.
- `x_Flexget__Flexget-4518`: Even the control occasionally modified tests and lost acceptance-patch application. A prompt-level prohibition is not a complete enforcement mechanism.

Success examples reviewed:

- `x_MahjongRepository__mahjong-62`: The backtracking repair corrected bitmask clearing for an isolated tile and verified the actual converter entry point after an initial incorrect import. Five evaluator tests passed.
- `x_macbre__sql-metadata-625_interface`: The literal requirement was to avoid user-visible warnings. The patch passed the generator's unsupported_level=IGNORE at the internal rendering boundary; ten evaluator tests passed. The trace spent 39 counted tools, so an early 25-tool cutoff would discard this success.

### Proposed changes and retention checks

Retain: Literal issue interpretation, willingness to inspect a concrete wrong output, and the successful neighboring-case conventions.

Test: The 91 successful cases contain 786 submit_patch calls and 1075 actions after their first submission. A repair-then-finisher experiment targets that termination loss while retaining the control's useful reasoning. Do not assume a short generic prompt automatically preserves its successes.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.

## Latest cross-method and Andrey review

Reviewed 2026-10-10 against completed experiments 064–217,
and readable Andrey external317 manifests/results. Technical evidence is retained
in .runtime/diagnostics/agent-audit/20261009/andrey-latest-review.json and
andrey-trace-mechanisms.json. Historical cv_v1 feedback, denied source files and
unverified Rich/FastAPI worked examples were excluded. No task-specific example
or evaluator result enters a solver package.

The complete stock-tool comparison 194–217 has 960 observations. Control / stock /
stock-fast PASS counts on the same forty adaptive tasks are mini 7/5/9, live 7/1/4,
SWE 7/8/8, Agentless 1/1/1, OpenHands 5/7/5, OpenCode 6/5/5, Qwen 5/5/1 and
baseline 4/1/6. These are diagnostic scores, not new external317 scores. Mini fast
gained three/lost one, OpenHands stock gained four/lost two and baseline fast gained
four/lost two; none is promoted. The SWE stock builder removed its whole workflow
paragraph while dropping an unavailable helper clause. Its frozen results remain,
but this method-preserving interpretation is rejected; subsequent complete-repair
packages preserve the workflow before removing the helper clause.

All 960 traces were parsed for observable actions, errors and patch features; the
paired review preserves 35 gains and 47 losses across the sixteen descendants.
Targeted reading of mini-fast, OpenHands stock and baseline-fast changes shows
useful complete exception/default repairs and losses from unconnected helpers,
altered caller signatures, verification setup and malformed calls. The final-patch
path heuristic for first source edits does not prove no source edit occurred when
the final patch lacks that path. Scratch writes also count as edit actions. Use
these diagnostic indices with trace/source review rather than treating them as
causal localization measurements.

Mini fast has one trace without any observed edit action versus seven in its
control and one schema error versus twelve; OpenHands stock has two versus six
without edit actions and twenty schema errors versus sixty. These aggregate action
counts include scratch and failed actions. Baseline fast still has thirty-one
post-submission actions versus twenty-five in its control. Schema/setup/termination
problems remain, so shorter generation alone is insufficient. One concrete masking
error is pytest followed by tail: a zero exit code from tail does not show pytest
PASS. The new alpha contract requires capturing and returning the check's own code.

Experiments 218–242 completed the complete-repair/import-versus-existing-test study
under the common official SDK update. Its matched results and remaining failures
are reviewed below. Six new alpha variants and five matched-budget references
passed actual execution, HTTP context/sampling and scoring fixtures and started
experiments 243–253 on forty diagnostic tasks with a 360-second allocation.
Alpha is a new Kaggle policy synthesis, not a native upstream reproduction.
No complete alpha quality or runtime gain has been measured yet; the global
reserve rule remains unchanged.

The completed full external317 scores remain 84 mini-SWE, 81 live-SWE, 84 SWE-agent,
70 Agentless, 88 OpenHands, 79 OpenCode, 87 Qwen Code and 91 baseline out of 317.
Five completed adaptive debugging studies did not establish a stronger version of
every method. Their 3920 observations are repeated task-by-variant measurements,
not 3920 distinct tasks or a new complete validation score. Staged shell helpers
failed to stop initialization reliably, and guarded edits lost successful repairs.
Those candidates remain rejected rather than becoming alpha components.

| Method | Useful behavior to retain | Repeated weakness and next tested change |
|---|---|---|
| mini-SWE | Thin loop; an earlier compact policy gained four cases without a loss in its first cohort | Exact-edit errors and generation before the first source fix; test a complete repair with one cheap check, then repeat any gain |
| live-SWE | Revises hypotheses using executable observations | Repeated exploration and helper initialization consume the repair budget; retain the loop without adding a bootstrap stage |
| SWE-agent | Precise source navigation and sibling API conventions | Tool argument/path errors and incomplete callers/signatures; use stock schemas and a short visible affected-sites note |
| Agentless | Issue query plan passed to an independent repair context | Planner/stage cost and earlier builder context loss; preserve both issue and query plan, avoid additional stages, test complete repair in the existing stage |
| OpenHands | Executable causal actions can recover difficult cases | Verification setup loops and reverting an evidenced source change after timeout; compare import-only and bounded existing-test verification |
| OpenCode | Public names, exports and default conventions | Longer exploration and test spending; retain useful reasoning under the same 240-second budget, with complete affected-site repair and one check |
| Qwen Code | Explicit locate/implement/verify sequence | Malformed exact-edit payloads and missed public behavior; retain the plan and sampling while shortening the conflicting tool/verification instructions |
| baseline | Literal requirements and public-entry-point repair; best completed raw full score | Reproducer/test setup and post-submission actions; compare one import against one existing test, preserving evidenced source repairs |

Andrey's completed w1-r13 is 60/159, w3-nv 58/159, w3-fr-b 61/159,
w3-lf 42/159 and w4-nvx 57/159 on the same 159 development task IDs.
The frontier w3-fr-b manifest explicitly labels its twelve-minute/44-tool setting
informational rather than a submission candidate. The eight-minute/28-tool w3-nv
uses one import check instead of pytest, unittest or reproducers; w4-nvx did not
improve it despite a twelve-minute/44-tool allocation. Separate locator/fixer w3-lf
hit 28 counted tools in 88/159 cases. These results motivate hypotheses; they do
not establish gains at our four-minute/40-tool profile. Reported duration_seconds
includes evaluator verification, so it cannot be used as stage1 L4 cost.

The external-only tool audit covers all 795 traces across those five references.
In w3-nv, the median first edit action index is 4 for solved cases and 9 for failed
cases; w3-lf reaches 14 and 25 respectively. These are zero-based observed edit
actions, including possible scratch writes, not a causal localization-time estimate.
w3-nv has 147 edit_file schema errors, 144 on failed cases: complex payloads can
merge old_string into new_string or create spurious argument keys. The parsed
traces alone do not identify whether generation or serving parsing caused the
corruption. Do not silently reconstruct malformed calls or treat the SDK error
callback as a parser repair. Test raw serialization separately before changing
the serving parser. w3-nv has 14 actions after first submission on successful cases,
versus 195 in w1-r13; this is an observed termination improvement under unmatched
policies/budgets, not an isolated causal result.

The w3-nv/r13 paired contrast gained five cases and lost seven. Reviewed examples
show both useful repair and failure mechanisms: plopp-445 repaired the backend-specific
axis setters and passed 134 tests; graphistry-1107 instead wrote escaped quote
characters into source and left the binder invocation as a comment, failing import.
jsonargparse-839 used the internal subclass predicate to handle nested dataclasses
and passed 54 tests, while r13 spent time on reproduction files and failed the nested
case. toqito-1484 had an acceptance-patch conflict in r13 and passed in w3-nv, so
its gain cannot be assigned solely to better implementation reasoning. All twelve
changed outcomes retain patches, tool events and evaluator evidence in
andrey-nv-paired-review.json; other reviewed r13 successes lost to w3-nv
include no-edit timeouts and API/schema failures. Budgets, SDK and sampling are
unmatched, so this is a mechanism review, not an import-only ablation result.

The w5 prefixes have now completed the same 159 external-development tasks.
Against w4-nvg's 57/159, w5-min and w5-nm each solve 49 (gain 5/loss 13),
w5-reg solves 57 (7/7), w5-pre solves 56 (6/7), w5-fin solves 53 (7/11), and
w5-stack solves 56 (9/10). The ICL branch has 50/159; only its aggregate is used.
The other comparisons use task-level outcomes, but min/nm/reg source restrictions
remain intact. Tool-event audits cover all 477 readable pre/fin/stack traces;
the fifty changed pre/fin/stack pairs retain patch excerpts and evaluator tails
in andrey-w5-changed-case-review.json. Twelve patch artifacts and two evaluator
logs are missing; they are recorded as absent, not inferred to be empty or passing.

These references use eight-minute sessions (fin uses nine), 28 tools (fin 30),
80 turns (fin 90) and 240-second commands, SDK 0.2.10/0.2.13 and stand epoch v29.
Their durations include verification and cannot supply our phase1 L4 projection.
No newer prefix beats 57 on this matched cohort, and their differences cannot
isolate an analyst, finisher or prompt effect. No extra stage is adopted from an
assumed gain, and no denied file or ICL demonstration is reconstructed.

Readable successful examples refine the complete-repair hypothesis: pre's linopy
repair covers both variable and constraint attribute access (14 tests); its matchms
tokenization handles separator formats that whitespace splitting missed (19 tests).
Fin's MetPy repair preserves the empty-input branch (225 tests), and Babel tracks
the call and message positions separately across nested extraction (42 tests).
Stack's ARMI repair follows the setting's declared underlying type rather than
the temporary value's list shape (28 tests). Losses expose the same weaknesses:
pre drops coordinate labels by looking only in data variables; fin leaves literal
escaped quotes in the binder; stack loses scalar-default behavior. The latter's
patch artifact is absent, so no specific editing cause is assigned. Observed
post-submission actions total 23/83/106 in pre/fin/stack, and schema errors total
126/79/213. More stages or richer instructions did not remove these errors.

Andrey's newer manifests use swegemma 0.2.10/adk-submission 0.2.13; our completed
comparisons used 0.2.7/0.2.12. The official wheelhouse retrieved on this date now
contains 0.2.11/0.2.13. Its runner returns undeclared-tool/runtime exceptions to
the model as structured tool errors. An isolated import overlay is prepared for
fresh controls and descendants, leaving active runs and installed packages intact.
This is a common research environment change, not a solver improvement. Some current
agent_error outcomes instead come from oversized context or modifying tests so the
acceptance patch cannot apply; an SDK upgrade alone does not repair those failures.
The official update additionally strips protected test/config patch sections in
submit_patch and verification, then resets protected files before applying tests.
Task-free non-mock probes confirm source sections survive while test/config sections
are removed. This changes patch handling for all new controls and descendants;
historical conflicting-patch failures stay in their original scores. Backend script,
tasks, locks and test bytes remain frozen. Model-generated syntax and context failures
still require solver changes.

Three task-free serialization probes recorded raw output tokens and API tool arguments.
The parser preserved the model's native strings in all three; two did not copy the
requested escaped strings exactly. This demonstrates generation mismatch in these
probes, without identifying the cause of historical missing-old_string calls.
No additional serving parser change is made on that evidence.

The prepared next study compares control240, complete-import and complete-test for
all eight methods on twenty adaptive debugging tasks. Eight target observed failures;
twelve retain previous successful cases, including at least three per method.
Both descendants keep original sampling and independent planner handoffs, use six
stock functions, apply a coherent API/caller/default repair and preserve tests/config.
They differ only in verification: one import with a dependency-only py_compile
fallback, or one combined import and twenty-second existing targeted test with at
most one source correction. There are no new helpers, examples or stages. Review
paired gains/losses and complete usage before repeating retained candidates; require
complete external317 comparison before claiming a stronger agent. Alpha remains
blocked by this quality gate, not by a presumed benefit from combining architectures.

The same study also includes the complete readable w4-nvg package as an external
reference: four source files with recorded original hashes, original eight tools
and 8192-output/4096-thinking sampling. Only eval_config and the two explicit budget
phrases are normalized to 240 seconds/40 tools/60 turns/60-second commands. It pairs
to the same baseline control under the common official SDK. Graph tools remain
declared, but research graph/embedding assets are unpopulated; no original v29
runtime parity is claimed. No denied source file or worked example is reconstructed.
The complete prepared study has 25 candidates and 500 planned observations. Technical
source/provenance corrections were made before any research registration/execution;
superseded prepared inputs remain in technical diagnostics. Existing experiments and
their frozen inputs are untouched.

## Complete-repair comparison 218–242

All 500 planned observations completed under the same frozen swegemma 0.2.11 /
adk-submission 0.2.13 / adk-eval-core 0.1.0 overlay and corrected skill clock.
Each run uses the same twenty adaptive external_dev tasks: eight observed failure
cases and twelve successful-case controls. Session/tool/turn/command caps are
240 seconds / 40 / 60 / 60 seconds. Model RNG is unseeded and unpaired. The table
reports actual PASS counts, including every timeout and error in its denominator.
The official protected-file filtering applies to all contemporaneous controls;
these results cannot isolate a prompt gain against previous SDK epochs.

| Family | Control | Complete/import | Complete/existing-test | Best branch versus control | Decision |
|---|---:|---:|---:|---|---|
| mini-SWE, 218–220 | 5/20 | 7/20 | 5/20 | Import gained 3, lost 1 | Expanded retention screening |
| live-SWE, 221–223 | 4/20 | 4/20 | 7/20 | Test gained 4, lost 1 | Expanded retention screening |
| SWE-agent, 224–226 | 4/20 | 6/20 | 4/20 | Import gained 3, lost 1 | Expanded retention screening |
| Agentless, 227–229 | 6/20 | 3/20 | 4/20 | Both descendants regressed | Reject descendants; retain control |
| OpenHands, 230–232 | 5/20 | 4/20 | 6/20 | Test gained 3, lost 2 | Weak signal; expanded screening |
| OpenCode, 233–235 | 3/20 | 4/20 | 5/20 | Test gained 2, lost 0 | Expanded retention screening |
| Qwen Code, 236–238 | 4/20 | 6/20 | 4/20 | Import gained 3, lost 1 | Expanded retention screening |
| baseline, 239–241 | 4/20 | 2/20 | 4/20 | No improved descendant | Reject descendants; retain control |
| Readable Andrey w4-nvg, 242 | 4/20 baseline | 6/20 reference | — | Gained 4, lost 2 | Repeat normalized reference |

None is promoted from this cohort. All estimated 95% repository-cluster intervals
include zero; OpenCode's lower bound equals zero. These conditional intervals do
not account for adaptive task/candidate selection. Candidate 234 has a net gain
of one, but the stronger OpenCode 235 branch is selected for the next screening.
The full external317 best remains the previously completed baseline 91/317.

The automated audit covers all 500 traces and preserves all 73 changed candidate /
control outcomes. Case indices, added-patch excerpts, actual evaluator tails and
final actions are retained in .runtime/diagnostics/alpha-search/20261010;
full original artifacts remain beside each run on stage-h200-node2. Targeted source
and trace review of changed outcomes identifies these useful and failed mechanisms:

- mini-SWE import fixed the public wrapping boundary, environment override precedence
  and declared container type. Its retained param case used the wrong warning
  category; the None default alone does not explain the loss. Import verification
  cannot establish warning behavior. Schema errors fell from 14 to 1 across the
  cohort, but actions after the first submission rose from 7 to 18.
- live-SWE test repaired all formatting paths and both continuation contexts, and
  retained declared setting types. Its tabulate loss changed None to an empty
  string even though the caller needed the original string representation. Its
  21 post-submission actions exceed the control's 12; the useful behavior is not
  reliable terminal submission.
- SWE-agent import connected a typed binder, handled both continuation sites and
  guarded overflow in the actual numerical evaluation paths. It lost a Loguru
  success by timing out without a patch. Five traces have no observed edit action
  versus four in its control, so a net solve gain is not evidence of uniformly
  faster localization.
- Agentless lost prior repairs to no-patch timeouts, repeated malformed edits and
  an incorrectly nested environment override. Its scalar-coercion test success
  does not offset three or four lost successful controls. Keep the existing planner
  and repair policy available; do not adopt either weakened complete-repair variant.
- OpenHands test fixed the binder invocation, the full notebook caller/helper pair
  and string/object validation. Its two losses exhausted the budget on repeated
  malformed edit_file payloads. Import-only also introduced a continuation helper
  without completing its required use and mishandled CRLF branch order. Adding a
  test instruction does not repair an edit-transport loop; test 232 is a weak,
  explicitly inconclusive follow-up.
- OpenCode test repaired the binder's actual import/hook and preserved type
  rejection at a string/object boundary. Those two gains have no retained-case
  losses in this small cohort. Import-only instead lost a help-handling success
  to repeated exploration with no source patch. No complete external317 gain is
  established for either variant.
- Qwen import fixed string coercion, continuation parsing and declared list types.
  Its notebook loss widened a branch but left the obsolete helper/caller contract
  intact. The test variant additionally replaced a required KeyError with
  ValueError and lost an existing converter repair without editing. Preserve
  exact exception classes as well as messages and complete connected call sites.
- Baseline import created a second same-named IR class instead of reusing the
  repository's canonical type; imports succeeded while isinstance failed. Its
  other losses were edit schema loops and exploration without a patch. Baseline
  test gained nested subclass detection through the existing predicate and correct
  warning behavior, but lost equally many cases to schema, override and caller
  failures. Neither becomes an alpha component by claiming a net improvement.
- Andrey's normalized reference has zero observed post-submission actions versus
  baseline's 29. Complete formatting-helper connections, warning convention and
  container-type preservation are useful observed branches. It still lost the
  binder case by writing literal escaped quotes into Python and lost config
  precedence by nesting an explicit override under the suppression branch. This
  is the readable package at our 240-second caps, not its original 480-second run.

An import-versus-test causal effect is not established: both candidates bundle
complete-repair instructions, and several import-labelled traces still run
reproducers/assertions or repeat commands. The test-labelled successful Graphistry
trace used an invalid pytest --timeout option, then corrected syntax; its PASS
cannot be credited to a successful bounded test. Judge executed traces, not policy
labels. Scratch or failed edit actions count in the observed edit index; absence
of a final patch does not prove no implementation edit was attempted.

The stronger signals enter a fourteen-package matched 360-second screening:
mini import, live test, SWE import, OpenHands test, OpenCode test, Qwen import and
readable Andrey reference, each with its respective contemporary policy control.
The exact forty-task cohort expands the twenty-task study with twenty additional
failure/retention tasks in source order. Only session allocation and matching
budget wording change in these frozen packages. This evaluates retained policies
at the new allocation; it cannot assign a historical score change to extra time.
The campaign is sequenced after alpha 243–253 and must pass fresh compatibility
fixtures before registration. Reject regressing branches, correct or repeat unstable
gains, then advance promising unchanged packages to complete external317.

Complete usage is false in seven of eight controls (Agentless is complete) and
in Agentless test 229. Known candidate means are 223.7–260.2 fitted seconds; full
overshooting responses are retained and unknown costs remain unqualified. Prompt
finish targets and aggregate H200 throughput do not satisfy the L4 runtime gate.
No candidate is deployment-qualified without complete usage, setup/startup/tool
cost, the documented two-hour reserve and actual competition-like L4 evidence.

## First alpha comparison 243–253

All 440 planned observations completed on the same forty adaptive external_dev
tasks under the official 0.2.11/0.2.13/0.1.0 SDK snapshot and corrected skill clock.
The study took 56 minutes 38 seconds after research started, with 48 independent
workers on GPUs 4–7. Caps are 360 virtual seconds, 40 tools, 60 turns and 60 seconds
per command. Every timeout, no-patch result and error remains in the denominator.
The common baseline control is 249; model RNG is unseeded and unpaired.

| Run / policy | PASS | Gain / loss versus 249 | Mean fitted phase1 seconds | Complete usage | Decision |
|---|---:|---:|---:|---|---|
| 243 alpha import | 13/40 | 6/4 | 290.2 | No | Inconclusive; not promoted |
| 244 alpha contract/import | 12/40 | 3/2 | 286.3 | Yes | Boundary-review follow-up |
| 245 alpha existing-test | 11/40 | 3/3 | 318.1 | Yes | Reject tied branch |
| 246 alpha adaptive verification | 12/40 | 4/3 | 290.1 | Yes | Inconclusive; not promoted |
| 247 alpha fast | 9/40 | 2/4 | 295.6 | Yes | Reject regression |
| 248 alpha deep | 10/40 | 5/6 | 313.3 | Yes | Reject regression |
| 249 baseline control | 11/40 | — | 347.8 | Yes | Contemporary reference |
| 250 mini fast360 | 9/40 | 3/5 | 310.8 | Yes | Reject on this comparison |
| 251 OpenHands stock360 | 10/40 | 3/4 | 292.1 | No | Reject on this comparison |
| 252 baseline fast360 | 11/40 | 2/2 | 323.2 | Yes | Reject tied branch |
| 253 Andrey w4-nvg360 | 12/40 | 4/3 | 248.6 | No | Generation-room follow-up |

All repository-cluster difference intervals include zero. They are conditional
on adaptive selection and do not correct for candidate search. Import's two net
cases do not establish a stronger full-set harness. Contract versus import gains
five and loses six; test versus contract gains three/loses four; adaptive versus
test gains three/loses two; fast versus adaptive gains one/loses four; deep versus
adaptive gains six/loses eight. None establishes an isolated component improvement.
The full external317 best remains the earlier 91/317 baseline, under its older
protocol; this table is not a new score on 317 tasks.

The audit covers every trace and all 71 changed outcomes against control 249.
Its indexed patches, evaluator tails and final actions are retained in alpha-v1
diagnostics. Excerpt review of every changed outcome, with deeper inspection of
contract/adaptive gains and retained-case losses, supports these next hypotheses:

- Successful repairs connect the full notebook caller/helper contract, reuse the
  canonical binder type and invoke the binder, preserve object-type rejection
  when adding a string route, remove index/grouping ambiguity, and guard the actual
  arithmetic overflow paths. The relevant evaluator suites pass 52, 7, 62, 26 and
  7 tests respectively. These are observed mechanisms, not isolated prompt effects.
- All ten non-control policies lose the independently configured system
  override by nesting it under the global/default branch. The repeated precedence
  failure is a behavioral omission, not a setup error; baseline's independent
  branches pass 103 tests. A short option-interaction map is worth testing.
- Return conversion fixes miss default PMF/PDF constants; wrong warning categories
  fail despite imports and apparently reasonable sentinel handling. All required
  return/default branches and exact exception/warning classes need checking.
  More thinking does not solve this: deep loses these same cases.
- Fast changes lose None string semantics and help behavior; deep additionally
  leaves literal escaped quotes in a new module and times out on a malformed edit.
  Both lose retained cases and are rejected. Smaller generation is not uniformly
  beneficial, so the next allowance experiment keeps its original-policy control.
- Existing-test and adaptive labels do not ensure that executed verification follows
  the intended route. Several traces create root reproducers or repeat tests; a
  successful scratch assertion misses scalar defaults. Imports alone also cannot
  prove branch priority or warning category. No verification route is promoted here.
- Termination remains unreliable: post-submission actions total 22/7/15/28/19/53
  for alpha import/contract/test/adaptive/fast/deep. Contract has the smallest count
  but still repeats malformed edits. It is selected as a follow-up ancestor for its
  complete usage, modest positive count and lower observed cost, not as a winner.

Usage remains incomplete for Schemathesis3933 in 243, jsonargparse717 in 251 and
DVC10831 in 253. The first two have unreturned requests. DVC has context growth
after earlier model calls: the requested 8192 output plus at least 24577 prompt
tokens exceeds 32768. It is not an initial-input overflow. Unknown costs prevent
qualification, even when the known mean is low. The control's 347.8-second mean
already exceeds a ten-hour fitted 120-task allocation before startup; contract's
286.3-second cohort mean leaves proxy headroom, but this selected cohort cannot
certify complete external317 cost or real four-L4 compliance.

## Retention screening 254–267

All 560 observations completed: fourteen packages on the same forty adaptive
failure/retention tasks, seven method-specific pairs, one unseeded replicate.
The official 0.2.11/0.2.13/0.1.0 SDK, corrected skill clock and six-minute caps
match the preceding alpha study. Forty-eight independent workers use GPUs 4–7.
Every timeout, error and empty patch remains in the denominator. These counts
are not new full external317 scores or independent validation.

| Run / policy | PASS | Gain / loss versus own control | Mean fitted phase1 seconds | Complete usage | Decision |
|---|---:|---:|---:|---|---|
| 254 mini control | 10/40 | — | 317.1 | No | Reference |
| 255 mini complete-import | 10/40 | 5/5 | 265.3 | No | Reject this comparison |
| 256 live control | 12/40 | — | 322.8 | No | Reference |
| 257 live complete-test | 9/40 | 3/6 | 301.8 | Yes | Reject this comparison |
| 258 SWE control | 13/40 | — | 319.3 | No | Reference |
| 259 SWE complete-import | 9/40 | 2/6 | 287.5 | Yes | Reject this comparison |
| 260 OpenHands control | 11/40 | — | 313.5 | No | Reference |
| 261 OpenHands complete-test | 12/40 | 6/5 | 300.9 | Yes | Repeat; not promoted |
| 262 OpenCode control | 10/40 | — | 325.2 | No | Reference |
| 263 OpenCode complete-test | 10/40 | 3/3 | 341.8 | Yes | Reject this comparison |
| 264 Qwen control | 10/40 | — | 320.1 | No | Reference |
| 265 Qwen complete-import | 12/40 | 5/3 | 264.0 | No | Repeat; not promoted |
| 266 baseline control | 12/40 | — | 330.0 | Yes | Reference |
| 267 Andrey w4-nvg repeat | 9/40 | 2/5 | 249.7 | Yes | Reject this comparison |

All non-control repository-cluster difference intervals include zero; the intervals
condition on adaptive cohort selection and do not correct for candidate search.
OpenHands gains six and loses five; Qwen gains five and loses three. Neither is
accepted as an improvement. Other branches tie or regress, including the readable
Andrey repeat. Increased allocation did not rescue the earlier family screen.

The automatic audit indexes all 560 traces, outcomes and cost defects. Manual
excerpt review covers all 59 changed pair outcomes: proposed source changes,
evaluator tails and final actions, with deeper inspection of repeated losses.
Full original evidence remains in each experiment on the node; the indexed audit
and changed-case review are in retention360 diagnostics. Key mechanisms are:

- The successful binder repairs reuse the canonical exported type and connect it
  to the actual hook; caller/helper or declaration-only edits fail. Successful
  coordinate assignments, declared setting types and object-type validation retain
  their public contracts. These are observed fixes, not isolated policy effects.
- Both correct newline variants and backslash parity can pass the Dulwich1568 suite;
  literal escaped bytes or incorrect CRLF ordering fail. SWE's lost repair uses a
  multi-byte argument to ord and fails 27 tests. Qwen leaves literal escape text.
  The independent override in Dulwich1699 remains incorrectly nested in several
  policies, losing a retained case. More time and generic completeness wording
  do not ensure that these decision branches are actually followed.
- Skpro scalar conversion often misses fallback constants and early returns.
  Qwen's np.float64 conversion passes three tests, while the other variants lose
  default behavior. Tabulate repairs preserve None when string conversion is
  required, or convert it to an empty string; the correct str(cell) path succeeds.
  These losses motivate the already registered alpha boundary comparison.
- OpenHands and Qwen lose the Kedro caller/helper repair; their added helper is not
  connected to the caller. Mini loses object-type rejection while adding the string
  route. Loguru changes the required exception class or incomplete formatting path.
  A plausible local edit or passing import is insufficient evidence of the full
  observable contract.
- Empty, scratch-only or unfinished patches lose Cy633, Cfn4368, SQLmetadata625 and
  Mahjong cases. SWE Param1073 ends with an agent error after 24 schema errors and
  no implementation patch; OpenCode retains long unsuccessful editing/verification.
  Verification and termination remain practical failure sources across both groups.

The measured schema-error/post-submission-action totals are 22/21 vs 30/21 for
mini, 2/28 vs 22/39 for live, 89/48 vs 67/18 for SWE, 53/16 vs 26/8 for OpenHands,
37/6 vs 56/23 for OpenCode, 32/25 vs 27/30 for Qwen, and 25/92 vs 3/1 for the
baseline/Andrey pair. They include passing tasks as well as failures; they are
trace signals, not counts of independently caused failures. OpenHands reduces
both counts but still loses five source repairs. A lower tool-error count alone
is not a reason to promote a package.

Usage is incomplete for the six skill controls 254/256/258/260/262/264 on DVC10831:
their first request reserves 4096 output and needs at least 28673 prompt tokens,
exceeding 32768. Separate unreturned requests occur in 255 jsonargparse839 and
Schemathesis3933, and 265 Flexget4441. No case or cost defect is removed. Means in
rows with incomplete usage are incomplete-cost summaries, not runtime guarantees.
Even most complete rows exceed 300 seconds per task before startup and therefore
fail the ten-hour fitted 120-task allocation. Andrey's lower cohort mean cannot
establish quality superiority or four-L4 deployment compliance.

Actual initial HTTP requests prove that all six skill controls duplicate the full
issue and hints: 10815 issue characters plus 26280 hint characters appear once in
system content and once in the SDK user message. The official agent_runner already
supplies both user payloads. The new single-payload fork removes only the repeated
system block; it retains full input, workflow, tools, skills, sampling and caps.
An execution compatibility gate checks full unique user delivery. No truncation,
task-specific example or serving output clamp is added. The isolated test uses
SWE control 258, which has the strongest count in this screening, while accepting
neither its incomplete usage nor its 13/40 count as a deployment result.

Experiments 272–277 passed fresh execution/sampling/context/fixture gates and
ran the isolated single-payload SWE comparison and unchanged OpenHands/Qwen repeats.
All240 outcomes are now complete; their matched review appears below.
The actual SWE compatibility request retains the complete issue once in user content
and zero times in system content. The fixture has no hints; nonempty-hint retention
is covered by gate unit tests, SDK source and the actual long-input DVC research
request in 273: full issue and hints each occur once in user content and zero times
in system content. Its first response uses 18897 prompt and 570 output tokens.
The initial overflow is removed, but the task still times out; this is input-integrity
evidence, not a solve gain. No truncation or frozen-input changes were introduced.

## Boundary and generation comparison 268–271

All 160 outcomes completed in the same official SDK epoch and six-minute profile,
with the exact forty-task adaptive cohort. Each hypothesis has its own unchanged
policy control; all failures and overshooting response costs remain included.
Every usage record is complete. The audit covers 160 traces; manual patch/evaluator/
final-action excerpt review covers all thirteen changed pair outcomes.

| Run / policy | PASS | Gain / loss versus own control | Mean fitted phase1 seconds | Decision |
|---|---:|---:|---:|---|
| 268 readable Andrey control | 14/40 | — | 253.8 | Contemporary reference |
| 269 smaller generation allowances | 12/40 | 1/3 | 237.4 | Reject quality regression |
| 270 alpha contract control | 11/40 | — | 286.0 | Contemporary reference |
| 271 alpha boundary review | 14/40 | 6/3 | 283.1 | Inconclusive; repeat unchanged |

The conditional repository-cluster difference interval for 271 is
[-0.0541, 0.2143]; for 269 it is [-0.1500, 0.0488]. Both include zero. These
adaptive, unseeded comparisons do not establish a general or isolated causal gain.
Boundary's three net cases require repetition because it still loses three
successful tasks. Its count ties the contemporaneous readable Andrey reference;
it has not established superiority or a new full external317 result.

The successful boundary repairs follow the intended mechanisms: canonical BoundIR
and its actual compiler hook (7 tests), the exact FutureWarning category and a
sentinel distinguishing omitted input (29 tests), both CRLF/LF continuation sites
(83 tests, 2 skipped), a connected caller/helper notebook change (52 tests, 1 skipped),
validation before stripping linked target fields in both dump/save paths (57 tests,
22 subtests), and declared setting types rather than inferred runtime container
shape (28 tests). The ARMI repair is also the smaller-generation branch's sole gain.
Successful Graphistry and Dulwich traces contain earlier recovered syntax errors;
these signals are retained, not treated as failing final patches.

Boundary still loses the scalar fallback contract: it fixes x[()] but leaves integer
PMF/PDF constants, whereas the control fixes those constants too. Its new SQLfluff
option reaches the default and registry keyword list but omits config_info and the
consuming behavior; seven tests fail after a malformed final edit and timeout.
Its Canvas string route retains a permissive getattr before type validation, so an
unsupported object still passes instead of raising TypeError. These are incomplete
source repairs, not environment or scorer failures. The boundary paragraph alone
does not guarantee that the agent actually performs each requested check.

Smaller generation reduces measured mean cost but loses the canonical binder type,
CRLF precedence (checking LF first consumes the Windows suffix), and coordinate
membership (data rather than data.coords). All three are behavior regressions;
no extra verification or fallback repairs them here. The allowance change is
bundled: the root output/thinking configuration also changes inherited summarizer
thinking. It is not an isolated output or thinking ablation and is not promoted.

Schema-error/post-submission totals are 1/23 versus 0/4 in the Andrey pair and
23/53 versus 13/41 in the alpha pair. No-edit timeout counts are 4/0/3/4 across
268–271; no guarded-skill task-deadline refusal is observed. Boundary still spends
4949 mean output tokens before a source edit versus 4559 in its control; compact
spends 4532 versus 5641. These observational signals do not establish why an
individual repair changed. Lower overhead counts cannot compensate for lost fixes.

All four selected-cohort cost summaries satisfy the fitted two-hour reserve rule,
but none establishes full317 or real four-L4 compliance. A concrete tail risk remains:
268 Schemathesis3933 performs nineteen agent requests without a source edit, then
an official compaction request with no output cap. That request consumes 5029 input
and 20077 output tokens, 584 fitted model seconds and 738 H200 seconds; total phase1
cost is 701 fitted seconds. The complete cost and timeout remain included. Root
max_output_tokens does not bound this official request. Actual compaction thinking
is 4096 for 268 and 1024 for 269–271, with no output cap in all 200 observed calls.

The stock compaction configuration belongs to the evaluator App. No package-supported
compaction override has been demonstrated; schema callback names require an organizer
registry that this runner does not supply. Do not introduce a serving-side clamp or
claim that the six-minute allocation is a strict per-call wall-time ceiling. The
legacy compaction metadata helper now reflects inherited route thinking instead of
hardcoded 4096/true; this changes recording only. Existing run.json/config bytes
remain frozen, with measured HTTP details retained in compaction diagnostics.

An unchanged-package three-way repeat is sequenced after 272–277: alpha control270,
boundary271 and readable baseline268 on the same forty tasks. Both the method-specific
alpha pair and the common baseline comparison will be reported. CPU compilation
passes all three; fresh execution gates are still required before registration.
Reject repeated losses and regressions; only stable, usage-complete evidence can
advance an unchanged package to full external317. The 12-hour objective, documented
reserve and actual L4 deployment check remain open gates.

## Single-payload and repeat comparison 272–277

All240 observations completed on the same forty adaptive development tasks,
with unchanged data, SDK, six-minute caps and contemporaneous controls. The
240-trace audit and manual implementation/evaluator/final-action review cover
all24 changed pairs. No task or failure is excluded and no candidate is promoted.

| Run / policy | PASS | Gain / loss versus own control | Mean recorded phase1 seconds | Usage complete | Decision |
|---|---:|---:|---:|---|---|
| 272 SWE control | 14/40 | — | 309.7 | No | Reference |
| 273 SWE single payload | 8/40 | 2/8 | 316.5 | No | Reject regression |
| 274 OpenHands control | 13/40 | — | 302.2 | No | Reference |
| 275 OpenHands complete-test repeat | 10/40 | 2/5 | 320.3 | Yes | Reject regression |
| 276 Qwen control | 11/40 | — | 306.8 | No | Reference |
| 277 Qwen complete-import repeat | 12/40 | 4/3 | 281.4 | Yes | Inconclusive |

The SWE difference interval is [-0.2927, 0.0000], OpenHands [-0.2105, 0.0500]
and Qwen [-0.1000, 0.1579]. They are conditional repository-cluster intervals
on an adaptive cohort with independent unseeded model draws. Lower overhead or
removed initial overflow cannot compensate for lost successful repairs. These
counts are not complete external317 scores or blind generalization evidence.

SWE's two gains propagate event_name to both plotting labels and retrieve coordinate
units. Its eight losses retain an unimported debug symbol, substitute CypherBinder
for the expected concrete FrontendBinder, leave only a continuation reproducer,
change a notebook caller without its helper, introduce unmatched dialect plumbing,
fail edits after repeated schema errors, omit option default registration, or
leave a declared-type list fix unapplied. Six net losses reject this package even
though full single-user delivery removes the DVC initial overflow. No role-priority
causal explanation is established; a hints-only duplication fork is not selected.

OpenHands gains independent environment-override precedence and coordinate units,
but loses bool wrapping, warning suppression, squared-residual overflow, scalar
float defaults and invalid-object rejection. One loss has only scratch files;
one has no patch; the remaining patches omit required behavior. The unchanged
branch's earlier +1 count becomes -3 here: across two repeats, 22/80 observations
versus 24/80 for controls on the same40 tasks. Only the coordinate gain and
warning-suppression loss repeat; the branch is rejected rather than promoted.

Qwen gains plot labels, lexical bool-string wrapping, coordinate lookup and scalar
float defaults. It loses a deduplicated negative flag to an empty submission,
a caller/helper notebook repair, and invalid-object rejection. Earlier +2 becomes
+1 here: 24/80 observations versus 21/80 on the same40 tasks. Only the scalar-default
gain and notebook loss repeat. Import-only verification can pass while those source
contracts remain wrong. The small, unstable advantage stays inconclusive.

Unknown usage remains for DVC and Schemathesis3933 in272/274, Schemathesis3933 in273,
and DVC in276. These are timing-unqualified rows, not removed failures. The complete
275 mean fails the fitted two-hour reserve; 277 satisfies the cohort proxy reserve,
but neither qualifies full317 or real four-L4 deployment. Qwen276's Skpro compaction
returns all27686 output tokens, ending at32768 total tokens. Its phase1 reaches
1114 recorded seconds; the complete overshooting cost is retained. The research
session allocation does not cap an in-flight official summarization response.

The separate filtered-submission diagnosis inspects all160 completed268–271 traces.
Alpha270 has53 actions after nonempty successful submission, including37 repeated
submits; alpha271 has41 actions, including9 repeated submits. Their model costs after
first successful capture total150 and279 fitted seconds, respectively. These sums
include legitimate corrections and final responses; they are not removable cost
estimates. Actual reasoning in the longest loops misreads files_changed after the
SDK strips protected tests/configuration, as confirmed by execution.py on the pin.

A generic filtered-finish fork adds that response contract and distinct nonempty/
empty submission branches to unchanged alpha270. Tools, sampling, verification and
caps remain unchanged. CPU compilation and788 repository tests pass; quality and
actual execution remain unmeasured. A three-package matched study with alpha270 and
baseline268 is sequenced after278–280. Fresh execution/sampling/context/fixture gates
precede registration. Require preserved solves and complete cost; a shorter terminal
loop alone does not establish a stronger harness.

Experiments278–280 already passed fresh actual gates and repeat unchanged baseline268,
alpha270 and boundary271. Report boundary versus its alpha control and separately
versus the common baseline. Complete317 confirmation, retained-case stability,
documented reserve and real L4 deployment remain open gates. Diagnostic evidence
is in .runtime/diagnostics/alpha-search/20261010/single-payload-repeat-final-analysis.json,
single-payload-repeat-final-audit.json, single-payload-repeat-changed-case-review.json
and filtered-submit-loop-review.json; full immutable execution evidence stays on node.

## Boundary repeat 278–280

All120 observations completed on the unchanged forty-task adaptive development
cohort. Each package matches its completed268/270/271 ancestor. Fresh actual
execution, HTTP sampling/context and scorer-fixture gates preceded registration.
All120 traces were audited; all22 changed pairs across the own-alpha and common-
baseline comparisons received manual implementation, evaluator and action review.
The33 distinct run/task sides include unsuccessful and successful mechanisms.

| Run / policy | PASS | Gain / loss versus alpha control | Mean recorded phase1 seconds | Usage complete | Decision |
|---|---:|---:|---:|---|---|
| 278 unchanged baseline | 9/40 | — | 249.3 | No | Reference |
| 279 unchanged alpha | 11/40 | — | 270.6 | Yes | Reference |
| 280 unchanged boundaries | 12/40 | 4/3 | 262.0 | Yes | Inconclusive |

The boundary gain shrinks from +3 to +1. Across both repeats it resolves26/80
observations versus22/80 for alpha, on the same40 tasks rather than80 independent
tasks. Only the Dulwich1568 gain repeats: parity checking handles both LF and CRLF,
while the control's newline ordering consumes LF before CRLF and leaves a trailing
escape. New gains propagate a plotting option to both label sites, clear an isolated-
tile bit during recursive rollback, and avoid assigning a grouping column over
an existing index level. Mahjong's control reaches timeout with scratch code only;
PyPSA's rename-based control retains tuple-valued names and fails the behavior test.

The three losses survive import checks: Tabulate still calls NoneType during text
wrapping; Param selects PendingDeprecationWarning instead of the required FutureWarning
subclass; Xarray tests membership in the data container rather than indexed coordinates.
The earlier Param gain reverses here. Earlier Graphistry, Kedro and jsonargparse717
gains are absent; both sides fail those cases. The general boundary instructions
do not establish that required branches were inspected or executed.

Against the contemporaneous baseline, alpha gains4 and loses2; boundaries gain6
and lose3. Alpha's gains deduplicate or prioritize negative flags, preserve the
warning class, retrieve coordinate units and handle both expression evaluation and
squared-residual overflow. Baseline loses the latter after adding exception handling
only around value(), then spending actions cleaning scaffold files. Both alpha
packages lose jsonargparse839 after scratch reproduction and exploration without a
source fix; baseline relaxes subclass-spec recognition and passes54 tests. Both
also leave CanvasAPI's permissive getattr path accepting invalid objects; baseline
uses the declared type guard and passes62 tests. These are retained-case losses.

The conditional repository-cluster intervals include zero: boundary versus alpha
[-0.1026,0.1579], alpha versus baseline[-0.0698,0.1795], boundary versus baseline
[-0.0571,0.2286]. The baseline itself moves from14 to9 solves with identical inputs.
Across these two comparisons, alpha has22/80 versus baseline23/80; boundaries26/80
versus23/80. Independent unseeded rollout variation and adaptive cohort selection
prevent a stable superiority claim. No candidate advances to full317 from these counts.

Baseline278 has a DVC context-growth error: an8192-token requested output with at
least24577 prompt tokens exceeds32768. The failed response lacks token usage; keep
its agent_error in the denominator and leave aggregate timing unqualified. Both
alpha packages have complete usage, including full overshooting responses, and
fit the cohort two-hour reserve projection. This does not qualify full317 or actual
four-L4 deployment. No serving-side output clamp or SDK alteration is introduced.

Observational schema-error counts are14/25/29 for baseline/alpha/boundaries; actions
after submission are3/32/17. Passing repairs also contain transient schema or syntax
errors. These signals motivate diagnosis but are not causal gains. The repeated
CRLF success and new contract losses justify a separate import-to-behavior check
fork from280, retaining every non-verification package byte. Earlier alpha-adaptive
results do not establish this interaction; a fresh matched comparison is required.

Experiments281–283 passed fresh actual gates and now compare a filtered-response
finish contract against unchanged alpha and baseline. Do not merge that hypothesis
into the boundary fork before its completed comparison. The next prepared study
compares unchanged280, its one-route behavioral-check descendant and baseline268;
it requires fresh compatibility gates and complete paired failure/retention review.
Diagnostic evidence is in .runtime/diagnostics/alpha-search/20261010/
boundary-repeat-final-analysis.json, boundary-repeat-final-audit.json and
boundary-repeat-changed-case-review.json. Full immutable research evidence stays on node.

## Filtered finish comparison 281–283

All120 outcomes completed on the same forty adaptive development tasks, after fresh
actual gates. All120 traces were audited; all20 changed pairs versus own alpha and
common baseline received manual review, covering30 distinct run/task sides.

| Run / policy | PASS | Gain / loss versus alpha | Mean phase1 seconds | Usage complete | Decision |
|---|---:|---:|---:|---|---|
| 281 baseline control | 11/40 | — | 232.1 | Yes | Reference |
| 282 alpha control | 10/40 | — | 277.7 | Yes | Reference |
| 283 filtered-finish alpha | 11/40 | 5/4 | 292.1 | Yes | Inconclusive |

The candidate gains ordered negative-flag deduplication, lexical text wrapping,
connected notebook caller/helper changes, declared-object validation and a new
independent-vector function with its public export. The control reaches an empty
submission after40 tools on Cyclopts, loses None/bool wrapping, omits the notebook
helper, preserves permissive getattr, or repeatedly writes without required filepath.
These solve differences arise before submission; they do not prove a termination
mechanism caused the improved repairs.

Four retained-case losses remain. The candidate clears a rollback bit but also removes
a required shanten adjustment; it writes literal backslash-n/backslash-r-n byte strings
instead of LF/CRLF; it spends jsonargparse839 on scratch reproduction without a source
fix; it guards value() overflow but omits squared-residual overflow. The control handles
each required behavior and passes. Against baseline, filtered finish gains the notebook
and object contracts but loses the warning subclass and nested dataclass recognition:
2 gains/2 losses, equal11 solves. Alpha alone gains3 and loses4 against baseline.

The candidate-versus-alpha conditional repository-cluster interval is[-0.1190,0.1750];
against baseline[-0.0976,0.1026]. Independent unseeded draws, adaptive tasks and four
retained-case losses prevent promotion from this net+1. This is neither a complete
external317 score nor evidence that the new contract increases solving quality.

Successful nonempty patch captures are followed by23 actions in the alpha control
and4 in filtered finish; baseline has0. Control reasoning again confuses protected
file filtering with full working-tree counts on Flexget and Pyinaturalist, and includes
verification or scratch cleanup after submission on other cases. The candidate still
checks a scratch-file count once on Skpro and cleans scratch files on SQLmetadata.
Its response contract does not enforce termination. Seven empty submissions occur
in the control, none in the candidate, so the candidate's zero-patch recovery branch
was not exercised by this cohort. Do not infer that branch is fixed.

All usage is complete, including overshooting calls. DVC281 ends without submit_patch
and remains agent_error, not removed or reinterpreted as an infrastructure failure.
All three satisfy the cohort fitted two-hour reserve. Despite fewer terminal actions,
the candidate's mean is14.4 seconds higher than alpha and60.0 seconds higher than
baseline, with more timeouts. It does not demonstrate an aggregate speed advantage.
Full317, deployment parser parity and actual four-L4 runtime remain unqualified.

The boundary behavioral-check study is independent of this finish change and retains
all non-verification bytes from280. Repeat the unchanged filtered-finish package with
contemporaneous unchanged alpha/baseline controls before retaining its small, unstable
gain; do not merge the two hypotheses yet. Technical evidence is in
.runtime/diagnostics/alpha-search/20261010/filtered-finish-final-analysis.json,
filtered-finish-final-audit.json, filtered-finish-changed-case-review.json and
filtered-finish-terminal-review.json. Full frozen evidence stays on node.

## Boundary behavior comparison 284–286

All120 observations completed on the same forty adaptive development tasks after
fresh actual gates. All120 traces were audited and all26 changed pairs against own
boundary control and common baseline were manually reviewed, covering39 distinct
run/task sides. Run285 repeats the exact boundary280 package, despite its control360
variant name. Run286 changes only its import-check paragraph to adaptive verification.

| Run / policy | PASS | Gain / loss versus boundary | Mean phase1 seconds | Usage complete | Decision |
|---|---:|---:|---:|---|---|
| 284 baseline control | 15/40 | — | 249.5 | Yes | Reference |
| 285 boundary control | 10/40 | — | 290.8 | Yes | Reference |
| 286 boundary behavior | 9/40 | 3/4 | 321.4 | Yes | Reject |

The three gains use the canonical future-warning class and omitted-argument
sentinel, retrieve coordinate units through data.coords, and avoid assigning duplicate
indexed grouping columns. They pass29,517 and26 tests respectively. The warning
reproducer calls the wrong owning API and continues exploration; the plotting
reproducer succeeds but is followed by unrelated secondary investigation; the grouping
reproducer repeatedly returns uninformative empty statistics. Correct source repairs
and measured PASS do not establish that the added verification caused the gains.

Four retained-case losses remain: inferred bool conversion changes lexical strings;
duplicate unconnected Loguru helper definitions leave formatting calls untouched;
Kedro dispatch changes omit the required helper change; Canvasapi retains permissive
getattr on unrelated types. The last case spends14 checks and proposes changing
existing tests instead of correcting the source. The successful controls use lexical
str(cell), connected formatter error handling, consistent caller/helper updates and
declared-type validation. None is a fixture-only failure to remove from the denominator.

Compared with baseline, boundary285 gains the two plot-label branches and lexical
wrapping but loses ordered flag deduplication, rollback-bit restoration, warning class,
LF/CRLF continuation, generator-warning suppression, requested grouping levels and
numeric version-prefix parsing:2 gains/7 losses. Behavior286 gains plot labels and
coordinate units but loses flag deduplication, rollback, formatter diagnostics,
LF/CRLF, notebook helper, generator warning, version parsing and object validation:
2 gains/8 losses. Both alpha variants exhaust40 tools before a source edit on some
cases. The version descendant's generated four-example check passes while six
required tests fail because standalone version output and vendor suffixes are absent
from its examples. A passing custom check is not sufficient contract coverage.

Verification actions rise from112 in boundary control to138 in behavior286; scratch
routes rise56→63 and existing-test routes5→19. These are observational action counts,
including checks before repair, not a count of successful verification. Neither policy
obeys its single-check guidance consistently. Repeated fixture/API assumptions and
escaped source edits produce16 timeouts in286 versus13 in285 and8 in284. Import
verification also fails to enforce its own route, so this is an instruction comparison,
not an isolated execution of exactly one check per task.

All usage is complete, including full overshooting responses. The fitted120-task
projection plus two-hour reserve is45845.2 seconds for286, exceeding43200; its mean
is30.5 seconds higher than own control. Both controls satisfy this cohort proxy rule.
The own-control conditional repository-cluster interval is[-0.1500,0.1053], but net
regression, four retained losses and failed reserve suffice to reject286. No full317
or real L4 deployment qualification follows from this cohort.

Baseline284 also exposes93 malformed tool calls:53 on Pyjanitor,21 on Pymdown and15
on Tabulate. Repeated missing old_string payloads and misplaced argument keys consume
model time even when refused calls do not increment the normal counted-tool counter.
This supports a narrow argument-recovery comparison on the fast baseline, preserving
its repair/import policy. An independent shell-edit arm removes only edit_file and
write_file, keeping bounded reads and the remaining tools. Earlier159 removed reads
and replaced the whole repair workflow at240 seconds; its rejected result remains
evidence against that broader recipe, not a measured gain for this new intervention.

Evidence is in .runtime/diagnostics/alpha-search/20261010/
boundary-behavior-final-analysis.json, boundary-behavior-final-audit.json,
boundary-behavior-changed-case-review.json and boundary-behavior-verification-review.json.
All raw source patches, scratch patches and evaluator outcomes remain on node.

## Filtered finish repeat 287–289

The unchanged281–283 packages completed another120 observations after fresh gates.
All120 traces and all20 changed pairs received review, covering30 distinct run/task
sides. No frozen solver inputs changed between repeats.

| Run / policy | PASS | Gain / loss versus alpha | Mean phase1 seconds | Usage complete | Decision |
|---|---:|---:|---:|---|---|
| 287 baseline control | 11/40 | — | 263.0 | Yes | Reference |
| 288 alpha control | 10/40 | — | 299.4 | Yes | Reference |
| 289 filtered finish | 11/40 | 3/2 | 295.9 | Yes | Inconclusive |

The candidate gains lexical wrapping, connected notebook caller/helper changes and
float-valued scalar fallback on both pdf/pmf branches. Wrapping and notebook gains
repeat the first comparison; scalar fallback is new. It loses Windows continuation
because LF is checked before CRLF, and loses linked-argument dump/save repair to
scratch-only exploration. The CRLF loss repeats; the linked-argument loss is new.
These repairs differ before submission, so they cannot be attributed causally to the
finish contract. Both repeats gain only one net solve over alpha and retain losses.

Against baseline, both alpha variants gain connected canonical binder integration
and declared-object validation. Alpha additionally gains CRLF and linked-argument
validation order; filtered finish gains the notebook helper. Alpha loses lexical
wrapping, complete numerical overflow handling, grouping-level retention, float scalar
fallback and quote-style configuration. Filtered finish loses numerical overflow,
grouping retention and quote-style configuration:3 gains/3 losses, equal baseline's
11 solves. Its numerical guard omits squared residual; its grouping rewrite drops a
requested existing level; its quote-style changes corrupt a validator declaration
with literal newline escapes. The baseline covers both overflow expressions, retains
requested index levels and connects configuration registration to a safe default.

Across both unchanged repeats, filtered finish records22 PASS observations versus
20 for alpha and22 for baseline, on the same40 tasks observed twice. These are80
observations per package, not80 independent tasks. Its mean over both repeats is294.0
seconds versus288.5 for alpha; there is no overall speed improvement. The second own-
control interval is[-0.0769,0.1500], and the common-baseline interval[-0.1163,0.1250].
No candidate is promoted or advanced to full317 from this unstable retained-case evidence.

Actions after the first nonempty patch capture are24→11 in alpha versus filtered
finish, compared with23→4 in the first study. Baseline itself has25 in this repeat.
The candidate still reviews scratch counts on Skpro and takes extra actions on Loguru,
the editor, generator-warning and version tasks. Unlike the first study, its empty-
patch branch is exercised: Xarray captures zero three times after exhausting40 tools,
retries malformed edits and receives BudgetExceeded for a correctly shaped edit.
The prompt does not enforce either one empty-patch correction or immediate nonempty
termination. No successful zero-patch recovery is demonstrated.

All usage is complete. Baseline and filtered finish satisfy the cohort fitted reserve;
alpha288 exceeds it slightly. Candidate289 projects42786.8 seconds including the
two-hour reserve, leaving only413.2 fitted seconds beyond that reserve. The actual
four-L4 runtime, full317 behavior and deployment parser remain open gates. Fewer
terminal actions or a cohort fit cannot override the reported real Kaggle overrun.

Evidence is in .runtime/diagnostics/alpha-search/20261010/
filtered-finish-repeat-final-analysis.json, filtered-finish-repeat-final-audit.json,
filtered-finish-repeat-changed-case-review.json and filtered-finish-repeat-terminal-review.json.
Full frozen execution evidence remains on node.


## Tool argument comparison (290–292)

All120 registered observations completed on the same forty adaptive cv_v2 tasks.
The official SDK, model,32768 context,360-second sessions,40 counted tools,
60 turns and60-second command cap match the preceding campaign. Both descendants
retain baseline284's repair/import policy, bounded reads and sampling.291 adds
separate-field and one-malformed-edit recovery guidance;292 also removes only
edit_file/write_file, replacing their editing route with quoted Python commands.
Reading and other tools remain. These are deployable Kaggle packages, not native
upstream reproductions. Earlier159 changed the entire workflow and removed reads;
its regression stays rejected.

| Run | PASS/all40 | Paired gains/losses against290 | Mean fitted stage1 s | Complete usage | Fitted120 +2h reserve s | Decision |
|---|---:|---:|---:|---|---:|---|
|290 unchanged baseline |10/40 |— |257.4 |yes |38168.8 |reference |
|291 argument guidance |9/40 |2/3 |307.1 |yes |44134.4 |reject |
|292 shell edits |14/40 |6/2 |276.5 |yes |40458.2 |inconclusive; exact repeat |

291's projected total exceeds43200 seconds.292 fits the cohort reserve but has
no measured production L4 qualification or full317 score. Its clustered95%
paired-rate interval is[-0.0256,0.2432];291's is[-0.1463,0.0789]. The independent
unseeded rollouts are paired by task identity, not model RNG. Selected tasks and
repeated candidate search prevent a blind/generalization claim. Preserve all
failures, timeouts and the baseline's one agent_error in their40-task denominators.
The campaign retained setup/tools and full overshooting model cost; its last task
completed at03:28:58UTC after research started03:09:41UTC.

All120 traces were audited and all13 changed pairs were manually reviewed, covering
24 distinct sides. Complete raw patches, tool arguments and results remain on the
node; the audit and annotated comparisons are in
.runtime/diagnostics/alpha-search/20261010/tool-arguments-{final-analysis,final-audit,changed-case-review}.json.

291 gains Cyclopts633 by removing None/NoneType from negative-flag types, while the
control spends its budget on invented App.cmd/App.help reproducer APIs. It gains
PyPSA1653 by joining only non-index grouping columns while preserving requested
levels; control's droplevel produces an empty name group. The candidate initially
makes a wrong Cyclopts API call too, so these observed mechanisms do not isolate
schema guidance as the cause of better inference.

291 loses Param1073 after40 discovery tools and an empty submitted patch; refused
late edits cannot restore control's omission sentinel and FutureWarning behavior.
It loses Skpro574 by probing the concrete pdf/shape while missing the pmf default;
only a scratch file survives its timeout, versus control's shared scalar coercion.
It loses ARMI2102 by testing already-normalized files rather than original key.value
and returning lists for scalar settings. Eight identical malformed old_string
calls precede its shell fallback, despite the one-error instruction. All these
losses and original evaluation outputs remain in the primary count.

292 gains the same Cyclopts633 and PyPSA1653 with minimal syntax-checked shell
replacements. It also gains Mahjong62 by clearing the restored isolated-tile bit,
CFN4368 by respecting configured context.functions, Xarray10185 by reading coordinate
metadata through data.coords and Canvas716 by checking declared object_types before
attribute access. Their controls respectively make no source repair, exempt every
Fn:: property, miss coordinate membership, and accept unrelated attribute-bearing
objects. Some successful candidates first use an invented API/import or wrong file;
success is the resulting functional repair, not absence of intermediate errors.

292 loses Dulwich1568 after adding a valid parity helper while both caller replacements
silently fail to match. The unused helper imports successfully but two functional
tests fail; control connects LF/CRLF/parity handling in both parser branches. It
loses Pyomo3541 by catching OverflowError only in a generic visitor, leaving squared
arithmetic in the caller unguarded. Control follows the concrete traceback, fixes
both expression evaluation and squared residuals, and obtains a successful custom
reproducer and required tests. These are call-site/semantic repair defects.

Across all tasks, heuristic tool-schema error counts are17/23/0 for290/291/292.
The missing edit-tool surfaces mechanically eliminate that error class in292;
syntax error counts instead rise3/2/7. Total verification-category counts are95/95/66,
with commands also classified as edits when they write source or scratch files.
These categories are descriptive and cannot prove an isolated causal workflow gain.
They also count scratch commands, recovered failures and Pyserde's existing
generated-code bug; seven syntax events do not mean seven invalid final patches.
OpenHands-ACI and SQLacodegen commands collide with nested triple quotes; Flexget
rejects malformed regex/line replacements, while Toqito recovers its quoting failure
and passes. These mechanisms need a separate minimal literal/replacement contract
if the unchanged shell policy survives its repeat.
A syntax check still accepts disconnected, wrong-type or wrong-level repairs.
291 has substantially more post-submission actions and compaction output. Its
Flexget4441 final compaction emits27375 tokens and the task costs1079 fitted seconds;
that complete overshoot is retained. No unsupported serving clamp is introduced.

Reject291. Retain292 only for an unchanged contemporaneous repeat of the same forty
failure/retention tasks. The repeated study uses exactly290/292 package hashes;
no task-specific instructions or patched solutions enter either solver. A stable
complete-cost repeat is required before advancing the unchanged package to exact317.


## Shell edit repeat293–294

The unchanged290/292 packages completed all80 registered observations on the same
40 adaptive failure/retention tasks. This is a second unseeded rollout per arm,
not80 distinct tasks. No outcome is excluded or converted to an infrastructure
failure. The SDK,32k context,360-second allocation and complete-cost protocol stay
unchanged. Research ran03:39:55–03:51:12UTC with12 workers on each permitted GPU.

| Run | PASS/all40 | Gains/losses against293 | Mean fitted stage1 s | Complete usage | Fitted120 +2h reserve s | Decision |
|---|---:|---:|---:|---|---:|---|
|293 baseline |10/40 |— |262.5 |no |38777.7, incomplete |reference; cost unqualified |
|294 shell edits |9/40 |2/3 |285.6 |yes |41554.8 |gain not reproduced; no promotion |

294's paired repository-cluster95% rate interval is[-0.1628,0.1026]. Its time
estimate fits the cohort reserve, while293's rejected DVC context request lacks
complete usage and cannot qualify cost. Preserve that agent_error in the40-task
score. Combined with290/292, baseline has20/80 and shell23/80 rollout solves on
these same40 tasks. The small aggregate count does not establish a stable gain:
the second contemporaneous comparison regresses and both intervals include zero.
No full317 or real L4 qualification is established.

All80 traces were audited; all five changed pairs and their ten sides were manually
reviewed. Technical evidence remains in
.runtime/diagnostics/alpha-search/20261010/shell-edits-repeat-{final-analysis,final-audit,changed-case-review,mechanism-review}.json.
Complete patches, outputs and actions remain on the node. Model RNG is independent;
these observed mechanisms do not isolate tool-route causality.

294 repeats the Xarray coordinate-membership repair:517 pass,8 skip,1 xfail and
1 xpass. Control follows axis-update functions until timeout without a source edit.
It gains Skpro by changing both default zeros to0.0 as well as extracting a numpy
scalar; all three tests pass. Control changes only scalar extraction, leaving the
pmf default as np.int64 and losing one test. Candidate's369.2 fitted seconds include
its complete overshoot.

294 loses Cyclopts609 through further help-panel exploration after locating the
correct pre-delimiter branch; no source patch is produced before434.4 fitted
seconds. Control bounds help/version lookup/removal in both token lists and passes
81 tests. It loses Dulwich1568 through parser/import/helper-design exploration
before any source edit; control connects the parity/newline helper to both branches
and passes83 tests with2 skips. This differs from292's silently disconnected helper.
Dulwich1699 loses explicit override precedence: candidate nests system override
under NOSYSTEM absence, while control checks the explicit path first. Candidate
has1 fail/102 pass/2 skip versus control103 pass/2 skip. All three losses stay counted.

Seven shared solves retain negative-flag deduplication, connected dynamic/static
Loguru formatting, an exported Graphistry binder and lowering hook, URL content in
Pyinaturalist BytesIO, requested PyPSA grouping levels, ARMI declared scalar/list
settings, and exported real/complex full-rank Toqito generation. The graph task's
seven passing tests cover its requested skeleton hook, not general graph reasoning.
Shell editing alone does not preserve these outcomes across arbitrary future tasks.

The shell has15 timeouts versus11 for the baseline. Eleven shell timeouts have no
observed source edit, versus six control timeouts. Schema errors fall from22 to0,
but this does not imply useful repair progress. Three shell syntax signals include
SQLacodegen replacement-delimiter collision, a recovered Toqito docstring collision,
and Pyserde's pre-existing generated-code bug. They are not three invalid final
patches. Literal/count guidance can address only the first two classes and292's
partial replacement defect; it cannot cure all exploration or semantic failures.
Other retained failures miss warning/default contracts, guard priority, callers,
generated output or neighboring behavior. Import and ast.parse alone cannot verify
them. Both methods retain full setup/tool/overshooting model cost; shell's largest
stage1 tail is483.6 seconds on Jsonargparse717.

Keep the unchanged shell only as a diagnostic control, without advancing it to
full317. The next comparison tests generic literal/count guidance and, separately,
baseline max_output_tokens6144 with thinking4096 retained. The latter targets293's
DVC reservation failure, rather than repeating269's bundled output/thinking cut.
Neither variant changes official compactor settings or adds a serving clamp.
Both need contemporaneous controls, all registered outcomes, prior-solve retention,
complete usage and the existing reserve rule before unchanged full317 advancement.

## Literal and context headroom295298

Experiments295–298 completed all160 registered observations on the same40 adaptive
failure/retention IDs. Baseline295 repeats293, shell296 repeats294, literal297
prepends generic delimiter/count/parse/call-site guidance to294, and298 changes only
baseline root output8192 to6144 while retaining thinking4096. All four use the same
official SDK,32k context,360-second allocation and complete-cost protocol. Research
ran04:00:39–04:21:48UTC with12 workers per permitted GPU4–7, about454 task observations
per hour across four H200 GPUs including task work and excluding preceding startup.
This is research throughput, not sequential L4 throughput.

| Run | PASS/all40 | Gains/losses versus295 | Mean fitted stage1 s | Complete usage | Fitted120 +2h reserve s | Decision |
|---|---:|---:|---:|---|---:|---|
|295 baseline |12/40 |— |237.9 |no |35821.1, incomplete |reference; cost unqualified |
|296 shell |10/40 |4/6 |277.1 |no |40528.6, incomplete |no stable gain; reject promotion |
|297 literal |13/40 |6/5 |265.0 |no |39069.6, incomplete |unstable gain; repeat unchanged |
|298 output6144 |11/40 |4/5 |257.6 |yes |38184.1 |quality regresses; diagnostic reference only |

Paired repository-cluster95% rate intervals for296/297/298 against295 are
[-0.2162,0.0976],[-0.1463,0.1842] and[-0.1944,0.1395]. Against296 shell,
297 has7 gains/4 losses, net+3, interval[-0.0789,0.2308]. None isolates a stable
quality gain. Across the three unchanged baseline/shell comparisons290/292,
293/294 and295/296, baseline has32/120 and shell33/120 rollout solves on the same40
tasks, not120 unique tasks. Neither shell nor this aggregate justifies full317.

295/296/297 reject DVC requests with8192 output and a prompt of at least24577.
Their rejected/unreturned requests leave usage incomplete.295 also has an unreturned
timeout request in Jsonargparse717 and Schemathesis3933. Keep these outcomes in every
40-task denominator; their reported cost sums are unqualified lower bounds.298
progresses through DVC edits with6144 and complete usage, but retains a timeout and
6 failed/77 passed tests. Removing a request rejection does not solve DVC.298's
120-task projection plus7200-second reserve fits this cohort, without qualifying
real L4 deployment. Full overshooting responses and official compaction are counted.

All160 traces were audited and all41 changed comparison pairs reviewed through
full patches, evaluator outputs and actions for59 distinct sides across18 IDs.
Technical evidence is retained under .runtime/diagnostics/alpha-search/20261010/
literal-headroom-{final-analysis,final-audit,changed-case-review,mechanism-review}.json.
Complete node artifacts remain authoritative. Independent model RNG and adaptively
chosen tasks prevent these mechanisms from isolating prompt/tool-route causality.

| Changed task | Observed successful mechanism and failure retained |
|---|---|
|Cyclopts609 |296/297 bound help/version lookup and removal before --;81 tests pass.295 times out exploring the same path without a source repair. |
|Dulwich1568 |297 connects parity/newline helpers to both branches;298 strips LF/optional CR before parity. Both83 pass2 skip.295 mishandles CRLF;296 adds a disconnected helper with the same ordering defect. |
|Param1073 |295/297 normalize omitted what=None and warn on non-None values;29 pass.296 times out without a repair. Passing tests do not establish explicit-None versus omitted-argument behavior. |
|Marshmallow2925 |296 includes the required attribute names in exception messages;224 pass.295 has two message-contract failures and297 produces no repair before timeout. |
|Pyinaturalist643 |296/297/298 buffer response.content in BytesIO;41 pass.295 confuses presence of seek with actual seek support;UnsupportedOperation remains. |
|Kedro4540 |295/297 update caller and helper together using get_ipython().set_next_input;52 pass1 skip.296/298 change only caller behavior;one failure remains. |
|PyPSA1653 |295 preserves grouping keys and aligned columns;26 pass.296/298 reset index levels and misalign grouping;one/twenty failures.297 explores pandas without a repair. |
|Skpro574 |295 fixes shared float-zero defaults and scalar extraction;3 pass.296/298 leave np.int64 default zeros;one failure.297 explores broadcasts until timeout. |
|Loguru1451 |295 guards formatting;297 inserts a parsed, connected helper across six branches;24 pass.296 writes broken indentation and times out.295/297 syntax events are recovered. |
|Pyomo3541 |295 guards evaluations and squared line-search arithmetic;7 pass5 skip.296/297/298 miss one site or squared arithmetic;one failure each. |
|Xarray10185 |295 directly indexes labels with fallback and296 checks coordinate/dimension membership;517 pass.297/298 use DataArray membership and miss coordinates;one failure. |
|Dulwich1699 |298 prioritizes explicit system path before NOSYSTEM;103 pass2 skip.295 nests the override under NOSYSTEM absence;one failure. |
|Canvas716 |297 validates declared types/attributes while retaining required AttributeError;62 pass.295 hides it under TypeError;296 permissively accepts wrong types. |
|SQLmetadata625 |297 overrides unsupported() at the existing preserving generator;10 pass.295/296 suppress the parser or warnings but miss generator behavior. |
|Graphistry1107 |295/296 export a concrete binder and invoke its lowering hook;7 pass.297 makes it abstract and its default hook optional;all seven fail. This task tests the requested skeleton, not general graph reasoning. |
|Jsonargparse839 |298 removes an overly strict class-spec key filter;54 pass1 skip12 subtests.295 exhausts40 exploration calls without a repair. |
|Spack51723 |297 extracts the leading numeric version and preserves a fallback;15 pass.295 breaks short version strings;296 accidentally includes windows.2 suffix digits. |
|SQLfluff7622 |296 registers default/config metadata;33 config tests pass, without proving complete SQLite fix behavior.297 changes RF06 but omits metadata/default wiring;7 failures.295 explores until timeout. |

297's guidance is not enforced. Dulwich and Loguru parse before writing but omit
replacement-count checks. SQLfluff checks counts and syntax per replacement, writes
the first change before validating the second, and still omits related config wiring.
Toqito first writes escaped triple-double docstrings, then recovers with a raw
triple-single delimiter. SQLacodegen297 produces no observed source edit. The
prompt cannot be reported as an atomic editing implementation or complete syntax fix.

No-source-edit timeout counts295/296/297/298 are8/7/7/5. Syntax signals are3/6/3/2;
they include recovered errors and the pre-existing Pyserde generated-code defect,
so they are not counts of invalid final patches. Shared successes across all four
retain Cyclopts633 negative-flag deduplication, Tabulate string wrapping, ARMI
declared scalar/list settings and exported real/complex Toqito generation. Other
prior solves are unstable. Guard syntax and import checks cannot validate default,
exception, precedence, alignment or caller/config contracts.

The next comparison repeats295 baseline and297 literal unchanged, retains298 only
as a diagnostic6144 reference, and changes only root output8192 to6144 in297.
The new package preserves thinking4096, prompt, tools, official compactor and all
time/tool/turn caps. Its solver digest is
79e77d31d49da81a4b19538efd6cec08f45997c0ddebf535e7b0b79f4ae44d5c.
CPU compilation passes for all four; fresh actual execution gates must pass before
research registration. Review all160 outcomes against contemporaneous controls,
including both literal and6144 component controls for the combined descendant.
No full317 promotion follows without stable repeated retention and complete cost.

Experiments299–302 passed fresh actual execution, HTTP sampling/context and scored
fixture gates, and began the160-observation comparison at04:37:08UTC. They are
299 unchanged baseline,300 unchanged literal,301 unchanged6144 diagnostic reference
and302 literal6144. Startup was78.5 H200 seconds; twelve workers per GPU4–7 share
the four model servers. All40 task IDs and order match295–298. No interim candidate
is selected. Compare302 to both300 and301 as explicit component controls, and
review against299 as the overall reference. The earlier control packages and all
frozen inputs remain unchanged.

## Literal and headroom repeat299302

Experiments299–302 completed all160 observations on the unchanged40 adaptive
failure/retention IDs.299 repeats295 baseline,300 repeats297 literal guidance,
301 repeats298 output6144 and302 changes only root output8192 to6144 in297.
Thinking4096, official compactor,32k context and360/40/60/60 caps remain unchanged.
Research ran04:37:08–04:59:29UTC with twelve workers per GPU4–7 and78.5 seconds
preceding server startup. About430 observations/hour on four H200 GPUs is measured
research throughput, not sequential L4 throughput.

| Run | PASS/all40 | Gains/losses versus299 | Mean fitted stage1 s | Complete usage | Fitted120 +2h reserve s | Decision |
|---|---:|---:|---:|---|---:|---|
|299 baseline |10/40 |— |242.1 |no |36331.1, incomplete |reference; cost unqualified |
|300 literal repeat |10/40 |4/4 |287.5 |yes |41774.7 |gain not reproduced; no promotion |
|301 output6144 repeat |8/40 |2/4 |264.2 |yes |38980.7 |second quality regression; reject promotion |
|302 literal6144 |11/40 |5/4 |297.1 |yes |42931.1 |unstable; diagnostic control only |

Rate intervals for300/301/302 against299 are[-0.1579,0.1500],[-0.1842,0.0682]
and[-0.1316,0.1591].302 versus300 has4 gains/3 losses, interval[-0.1143,0.1628].
302 versus301 has3 gains/no losses, interval[0.0000,0.1667], but301 itself
regresses against the baseline. These are conditional adaptive repository-cluster
intervals, not search-adjusted independent validation. No branch is promoted.
Across295/297 and299/300 on the same40 tasks, baseline has22/80 and literal23/80
rollout solves; the second paired improvement does not reproduce. Across295/298
and299/301, output6144 has19/80 versus baseline22/80. These are repeated-task
observations, not80 unique tasks or a complete external317 score.

299 retains the DVC8192 reservation rejection and incomplete usage.300 avoids
that request rejection but still produces no DVC repair;300/301/302 have complete
usage. Keep all outcomes in the40-task denominators.302 includes one25982-output-token
official compaction on Pyserde and one24204-token compaction on Dulwich, with fitted
phase1 costs954.8 and937.2 seconds. Dulwich's functional PASS remains counted,
including the full overshoot and fallback patch; it is not relabeled as timeout.
The output6144 root allowance does not cap the official summarizer.302's fitted
120-task cost plus two-hour reserve is only268.9 seconds below43200. This cohort
fit cannot qualify an actual Kaggle/L4 runtime, particularly after exp045's overrun.

All160 traces were audited and all33 changed comparison pairs manually reviewed
through full patches, evaluator results and relevant actions for45 distinct sides
across12 IDs. Evidence is in .runtime/diagnostics/alpha-search/20261010/
literal-headroom-repeat-{final-analysis,final-audit,changed-case-review,mechanism-review}.json.
Independent model draws do not isolate prompt or output-reservation causality.

| Changed task | Observed successful and failing mechanisms |
|---|---|
|Cyclopts609 |299/302 bound help/version handling before --;81 pass.300 reaches the responsible function at the end of an exploratory timeout, without a source edit. |
|Cyclopts633 |299 deduplicates union negatives and302 keeps unique negatives incrementally;92 pass.300 exhausts40 tools before a guessed help.py edit, submits an empty patch and retains2 failures. |
|Tabulate362 |302 stringifies every wrapped cell;11 pass3 skip.299/300 skip None wrapping and produce blank text;301 calls NoneType before string conversion. Each retains one failure. |
|Graphistry1107 |299 retains escaped docstrings and fails collection.301 exports a Protocol plus separate concrete binder, violating construction/hooks.300/302 export a concrete binder and connect lowering;7 pass. |
|Param1073 |299/300 use ParamFutureWarning with None normalization;29 pass.301 emits the wrong ParamDeprecationWarning despite an omission sentinel;one failure.302 explores a large docstring until timeout. Explicit-None behavior remains unproven by the passing tests. |
|Dulwich1568 |299 makes CRLF recognition unreachable;one failure.300/301/302 connect parity/newline helpers to both branches;83 pass2 skip.302's complete cost includes its large compaction. |
|Kedro4540 |300/302 remove the obsolete caller argument and helper signature and use set_next_input;52 pass1 skip.299 fixes the helper body but still passes is_jupyter=False, violating the exact caller contract;301 also retains the obsolete caller argument. |
|Jsonargparse839 |301/302 remove the excessive class-spec key restriction;54 pass1 skip12 subtests.299 produces no repair;300 changes the failure exception class and retains the underlying validation error. |
|Xarray10185 |299 checks coordinate membership and preserves string fallback;517 pass.300 unconditionally indexes strings and causes10 failures.301 produces no repair;302 loses units and retains one failure. |
|Pyomo3541 |300 guards body/line-search evaluations and squared arithmetic;7 pass5 skip.299/302 protect only one evaluation region and miss line-search overflow. |
|PyPSA1653 |299 preserves index alignment while excluding collisions from assign;26 pass.300/301 reset the index and misalign grouping, causing20 failures.302 produces no source repair. |
|Skpro574 |299/300 coerce scalar output to np.float64;3 pass.301 explores without a repair.302 uses x[()] and retains the np.int64 default zero. |

All four retain connected Loguru formatting, buffered Pyinaturalist response
content, ARMI declared scalar/list setting types and exported Toqito generation.
Other successful mechanisms fluctuate. No-source-edit timeout counts299/300/301/302
are5/5/8/7. Syntax case signals2/6/4/5 include recovered errors and the pre-existing
Pyserde defect; they are not invalid final-patch counts. Generic atomic-edit
instructions remain inconsistently followed. Semantic contract and exploration
failures persist even with valid syntax and imports.

The next registered hypothesis changes only root temperature0.2 to0 within
unchanged299 baseline and302 combined packages. Both policies receive exact0.2
contemporaneous controls. This tests whether lower sampling entropy can reduce
the observed drift between correct and incorrect semantic branches and long
exploration; the effect is unmeasured. Prompts, tools, top_p, output/thinking
allowances and all caps retain their bytes or source values. The official
compactor configuration stays intact and every resulting request remains counted.
Temperature0 requests greedy decoding without guaranteeing deterministic batched
outputs. Require actual sampling/context/fixture gates and all160 outcomes before
interpreting quality, successful-case retention or complete fitted reserve.

## Temperature comparison303306

After reviewing all33 changed comparison pairs in299–302, no descendant has a
stable improvement. Their policies alternate correct and incorrect semantic
contracts across independent draws, with retained exploratory timeouts. The next
registered hypothesis changes only root temperature0.2 to0 in two policies; it
contains no task-specific examples or repair logic.

| Run | Policy | Temperature | Root output allowance | Primary comparison |
|---|---|---|---|---|
|303|Exact299 baseline|0.2|8192|Control for304|
|304|Baseline greedy|0|8192|304 versus303|
|305|Exact302 literal/headroom|0.2|6144|Diagnostic control for306|
|306|Literal/headroom greedy|0|6144|306 versus305|

All use the same40 adaptive external_dev failure/retention IDs. Thinking4096,
top_p0.95, prompt/tools,32768 context and360/40/60/60 session/tool/turn/command
allocations retain their source settings. Lower root temperature does not change
the official compactor's sampling or uncapped output. Greedy decoding is not a
promise of deterministic batched responses.

All four passed CPU compilation and fresh actual end-to-end fixture, HTTP
sampling and context gates before registration. Requests show temperature0.2 or0,
max_completion_tokens8192 or6144, thinking4096 and the expected root prompt.
Fixture observations are PASS with complete usage and no sampling errors. Exact
submission hashes, archive bytes and identical ordered40 IDs were verified.
Technical evidence is in .runtime/diagnostics/alpha-search/20261010 and the frozen
registrations; fixture success is not a research solve count.

Research started2026-10-10T05:12:19.610751UTC with one controller and12 workers per
GPU4–7. The shared pool startup took81.717649817 seconds. All160 outcomes are
pending; no winner or partial-cohort validation score is claimed. Compare both
primary pairs, every gained/lost task and retained successes, plus descriptive
baseline comparisons. Count all context errors, no patches, timeouts, missing
usage and full compaction/overshooting cost. Reject regressions and repeat
unstable gains unchanged. Advance only stable complete-cost improvements to
unchanged full317 after the120-task projection plus2h reserve gate. H200 timing
cannot establish actual L4 deployment compliance.

### Completed temperature results

All160 observations completed2026-10-10T05:32:06.609628UTC,19 minutes47 seconds
after research started, about485 observations/hour across four H200. This is
research throughput on repeated40-task cohorts, not four-L4 competition speed.
Frozen execution inputs, SDK versions and sandbox uv were verified before
analysis. All context errors, no patches, failed tests and timeouts remain in the
registered40-task denominator.

|Run|PASS/40|Mean fitted task seconds|Complete usage|120 tasks plus2h reserve, seconds|
|---|---|---|---|---|
|303 baseline0.2|11|261.065|No|38609.500;unqualified|
|304 baseline0|13|245.164|Yes|36701.425|
|305 literal/headroom0.2|8|272.967|Yes|40037.763|
|306 literal/headroom0|10|275.310|No|40318.930;unqualified|

The primary304–303 pair gains Kedro4540, SQLMetadata625, Jsonargparse839 and
Spack51723, losing Tabulate362 and Xarray10185:net+2/40 with a repository-cluster
95% interval[-0.0732,0.1707]. The306–305 pair gains six and loses four:net+2/40,
interval[-0.1026,0.2051]. Relative to303,305 gains four/loses seven and306 gains
five/loses six. Intervals are conditional on adaptive development tasks and do
not account for the complete candidate search. Model draws are not paired RNG.
No candidate is promoted to complete317 from this single comparison.

304 has complete recorded usage and passes this cohort's fitted reserve rule;
303 and306 have unknown DVC context-rejection usage.304's largest compaction
generates12108 tokens on Jsonargparse717, costing354.125235 fitted model seconds
and414.358158 task seconds. The full request and overshoot remain counted.
306's SQLfluff7622 timeout-fallback patch is PASS at372.690027 fitted seconds;
that PASS is retained. Actual L4 deployment remains unqualified for every arm.

All160 traces were audited. All44 changed comparison pairs were reviewed through
patches, evaluator output and relevant actions:38 unique pairs,57 distinct sides
and19 IDs;the six baseline-temperature pairs also appear in the descriptive
baseline comparison.304's13 successful implementations were separately reviewed.

|Case|Observed successful and failed mechanism|
|---|---|
|BrianPugh__cyclopts-609|303 bounds help handling before the delimiter and passes81 tests.305/306 explore parser source without an implementation edit until timeout.304 retained81 passes with a connected delimiter-aware helper for help/version detection and removal.|
|BrianPugh__cyclopts-633|303 removes None/NoneType from negative-flag types and passes92 tests; those tests do not prove equivalence to union deduplication.305 explores through40 calls with no edit.306 deduplicates union negatives with dict.fromkeys and passes92.304 retains the solve by incremental unique negatives.|
|astanin__python-tabulate-362|303 directly stringifies wrapped cells and passes11 tests3 skips.304 changes only the type docstring; the behavioral edit omits mandatory old_string43 times, with42 repeats and turns-budget termination. Final patch still raises bool.splitlines;1 fail10 pass3 skip. Greedy decoding does not prevent malformed-call loops.|
|aws-cloudformation__cfn-python-lint-4368|303 explores function helpers without a source edit.305 adds broad is_function skips to keyword validators but misses find_additional_properties;2 fail7 pass.306 filters configured intrinsic keys at that utility and passes9 tests.|
|graphistry__pygraphistry-1107_interface|303/305 export a concrete binder and unconditionally call it from compilation;7 pass.306 adds ctx=None to many helpers and gates binding on ctx being supplied, so default public calls never reach the hook;4 fail3 pass. A larger patch and a skeleton class do not establish integration.304 retains the concrete connected skeleton.|
|holoviz__param-1073|303 uses an omission sentinel but emits ParamDeprecationWarning;305 uses None default with the same wrong warning category.Each1 fail28 pass.306 uses a sentinel and ParamFutureWarning plus explicit validation;29 pass.|
|jelmer__dulwich-1568|303 connects odd-backslash parity to both parser branches;83 pass2 skip.305 defines a continuation helper without using it;2 fail81 pass2 skip.306 connects a prefix helper but checks LF before CRLF and breaks escaped Windows newline;1 fail82 pass2 skip.304 retains a CRLF-first parity helper connected at both sites.|
|kedro-org__kedro-4540|303/305 consolidate caller cells but retain is_jupyter=False and the old helper;the caller-contract test fails,1 fail51 pass1 skip.304/306 remove the obsolete argument and helper branch together and call set_next_input;52 pass1 skip.|
|macbre__sql-metadata-625_interface|303 adds scratch reproducers in the repository but does not repair nested_resolver;timeout retains1 failure9 passes.304 scopes sqlglot logger suppression around generator execution with finally restoration;10 pass. The generated patch passes these tests but global logger mutation is not a proof of thread safety.|
|niconoe__pyinaturalist-643|303/306 test whether raw has a seek attribute, which exists but raises UnsupportedOperation;1 fail40 pass.305 attempts actual seeking and buffers response.content on failure;41 pass. Presence is not functional capability.|
|omni-us__jsonargparse-839|303 adds a few whitelisted metadata keys but still rejects nested Namespace payload;1 fail53 pass1 skip12 subtests.304 removes the excess-key gate;305 retains it only for dicts;both54 pass1 skip12 subtests.306 explores type adaptation and probes is_subclass_spec until timeout without a repair.|
|pydata__xarray-10185|303 labels through self.data[var] with KeyError/TypeError fallback;517 pass8 skip1 xfail1 xpass.304 performs38 localization/read actions before two failed edits and empty submissions at the40-tool boundary;no source repair and1 fail516 pass.305 membership in DataArray misses coordinate labels;same1 failure.306 explores plotting callers without a repair. Shell routing may help failed edits but cannot be presumed to fix exploration or semantics.|
|pyomo__pyomo-3541|303 guards only body evaluation and times out;1 fail6 pass5 skip.305 guards the linear shortcut, line-search evaluation and squared comparison;7 pass5 skip despite attempted scaffold deletion, restored by official filtering.306 guards some evaluations but misses squared arithmetic, retaining overflow and timeout;1 fail6 pass5 skip.|
|pypsa__pypsa-1653|303 resets index levels and misaligns grouping columns;20 fail6 pass8 warnings.305 preserves requested existing levels and filters assignment collisions;306 excludes existing index columns from assign while retaining group keys;both26 pass48 warnings.|
|sktime__skpro-574|303 changes scalar extraction and fallback zero to0.0, passing3 tests.305/306 use x[()] without repairing integer fallback zero;1 fail2 pass,305 also times out.304 retained3 passes by direct np.float64 scalar coercion.|
|spack__spack-51723|303 keeps all digit components of a Windows version suffix and produces2.34.1.2 instead of2.34.1;1 fail14 pass.304 extracts the dotted numeric version with regex and passes15 tests.|
|sqlfluff__sqlfluff-7622|303 adds an option and consuming rule logic without its config registry entry;7 fail26 pass and timeout.305 explores without a repair.306 adds the registry validation entry;33 pass. Its timeout-fallback PASS at372.690 fitted seconds remains a PASS with full cost;the tests do not establish every quoted-style requirement beyond their coverage.|
|terrapower__armi-2102|303/306 preserve scalar/list behavior from the declared setting underlyingType;28 pass.305 checks the temporary files container type instead and breaks list/scalar handling;4 fail24 pass.304 retains the declared-type repair.|
|ucfopen__canvasapi-716|303 implements string passthrough and allowed-object attribute conversion with correct error construction;62 pass.305 writes a large attempted replacement but times out without an applied edit.306 explores callers without editing.304 retains the same public string/object behavior;62 pass.|

No-source-edit timeout counts303/304/305/306 are9/7/9/9. Syntax signals2/4/3/5
include recovered transient faults and pre-existing failures;they are not counts
of invalid final patches. All four retain connected Loguru error reporting and
exported Toqito real/complex full-rank generation.304 retains nine baseline
solves. Common unresolved cases still expose missing defaults, public message
contracts, option interactions, generated-code conventions and exploration.
Failures with uncertain environment health are retained rather than censored.

Reject305's unstable combined branch from advancement.306 is inconclusive within
its weaker policy but has incomplete cost and no overall baseline advantage;
do not repeat it as a selected candidate. Repeat304 unchanged against303. The
observed43 malformed edit calls in304 motivate testing shell-edit temperature0
against its unchanged0.2 policy and greedy baseline. Shell0.2 itself previously
failed to reproduce a gain. Change only its root temperature, with no task-specific
examples, enforceable tool claims or compactor modifications. Require fresh
actual gates and all matched retention/cost evidence before selection.

The actual official-compactor HTTP records303/304/305/306 contain45/43/42/41
calls. All retain thinking4096 and omit temperature, top_p and both output-cap
fields. Roottemperature0 does not set greedy sampling or an output cap on the
official-compactor HTTP requests; serving defaults remain applicable. This common behavior is preserved, with full measured cost.

### Temperature repeat and shell interaction307310

After the complete303–306 review, experiments307–310 registered the same40
adaptive failure/retention tasks and160 planned observations.307/308 repeat the
exact303/304 packages;309 repeats the exact296 shell-edit policy at0.2;310 changes
only its root temperature to0. Every package compiled through the pinned official
SDK, passed an actual scoring fixture with complete usage and delivered the
effective prompt and expected tools in HTTP requests. Root sampling was verified
at0.2/0, output8192, thinking4096 and top_p0.95. Frozen packages and ordered IDs
match the preregistered specification and submission archives.

The shell policy retains run_command, read_file, get_status, submit_patch,
get_code_neighbors and search_similar_code; it removes edit_file/write_file and
uses short quoted heredocs for edits. This is an edit transport/prompt policy,
not a complete removal of structured tools. Primary comparisons are308 versus307
and310 versus309.310 versus308 is an explicitly declared policy/tools interaction;
it cannot isolate a temperature effect. Retain all failures and successful cases
and require complete usage, setup/startup cost, full official compactor overshoots
and the120-task projection plus two-hour fitted reserve before promotion.

Research started2026-10-10T05:44:41.963275Z with48 workers on GPUs4–7. The same
360-second/40-tool/60-turn/60-command-cap profile applies to all four arms. No
compactor or runtime sampling clamp was introduced. Greedy batched generation is
not a reproducibility guarantee. All160 outcomes completed2026-10-10T06:04:05.452437UTC,
19 minutes23 seconds after research started,about495 observations/hour on four H200.
Every frozen execution input was verified before analysis.

|Run|PASS/40|Mean fitted task seconds|Complete usage|120 tasks plus2h reserve,seconds|
|---|---|---|---|---|
|307 baseline0.2|12|268.897|Yes|39545.272|
|308 baseline0|12|253.113|Yes|37651.191|
|309 shell0.2|12|292.058|Yes|42324.572|
|310 shell0|10|270.276|No|39710.671;unqualified|

308 gains four and loses four against307:net0/40,repository-cluster95% interval
[-0.1351,0.1316].310 gains three and loses five against309:net-2/40,interval
[-0.2000,0.1026].310 versus308 gains two and loses four:net-2/40,interval
[-0.1667,0.0667].309 also gains four and loses four against307. None is promoted.
Across two unchanged baseline-temperature replicates,baseline solves23/80 and
greedy25/80 on40 unique IDs. This is repeated-task development evidence,not80
independent tasks or paired model RNG. The PASS advantage did not repeat;the
fitted mean is about15-16 seconds lower for greedy in each wave.

All160 traces were automatically audited. All46 changed comparison pairs were
manually reviewed:38 unique pairs,47 distinct sides and12 IDs. All46 successful
patches were reviewed,including24 sides on six common-success tasks. Common
unresolved evaluator summaries were inspected;this does not claim manual review
of every full trace.

|Case|Observed mechanism|
|---|---|

|BrianPugh__cyclopts-609|307 inserts invalid escaped Python and does not recover;308/309 connect delimiter-aware help/version lookup at all required sites,81 tests pass.310 explores parser/help without an edit.|
|aeye-lab__pymovements-1408|307/310 change filtering and both scatter legend labels,11 tests pass.308/309 leave the old saccades label in the measure=False branch,1 fails10 pass.|
|astanin__python-tabulate-362|307 recovers after13 mandatory-edit errors;307/309 preserve direct string cells,11 pass3 skip.308 spends36 actions on scattered reads and an optional-None probe without editing.310 adds a None bypass that changes formatting,1 fails10 pass3 skip.|
|graphistry__pygraphistry-1107_interface|307/308/309 connect concrete frontend binding to the query compiler,7 pass.310 connects a method whose body is ellipsis and returns None,2 fail5 pass;compilation does not verify behavior.|
|holoviz__param-1073|308/309/310 emit the deprecation warning before handling invalid values,29 pass.307 raises ValueError before the warning,1 fails28 pass.309/310 use None defaults;these tests do not prove explicit-None equivalence.|
|jelmer__dulwich-1568|308/309 preserve both LF/CRLF prefix lengths and escape parity in both parsers,83 pass2 skip.307 counts LF before CRLF incorrectly,1 fails82 pass2 skip.310 times out reading without a patch.309 recovers two heredoc faults and its overshooting timeout-fallback patch still passes.|
|jelmer__dulwich-1699|309 evaluates the explicit SYSTEM override before the NOSYSTEM fallback,103 pass2 skip.307/310 nest it under NOSYSTEM and lose the independent override,1 fails102 pass2 skip.|
|omni-us__jsonargparse-839|310 removes the excessive-key gate,54 pass1 skip12 subtests.308 converts Namespace in the wrong branch and retains that gate,1 fails53 pass.307/309 explore without editing.310 adds unnecessary post-submission scaffold cleanup calls.|
|pydata__xarray-10185|307 reads labels through DataArray indexing with narrow exceptions,517 pass8 skip1 xfail1 xpass.309 tests membership on the DataArray,1 fails516 pass.308/310 do not edit;310 repeats10 wrong-path/quoting calls and reaches the tool boundary.|
|pyomo__pyomo-3541|308/310 guard the affected solver comparisons and arithmetic,7 pass5 skip.310 observes an overflow in a public reproducer and corrects it.307 misses fkp1 arithmetic;309 catches visitor errors but leaves solver comparison overflow,1 fails6 pass5 skip.307 catches and prints the expected reproducer error with exit0.|
|sktime__skpro-574|307 checks the public scalar return and corrects fallback constants,3 pass.308 coerces through np.float64,3 pass.309/310 unwrap only non-default results and leave integer zero,1 fails2 pass.|
|ucfopen__canvasapi-716|307 validates allowed object types before getattr and preserves strings,62 pass.308/310 perform getattr before validation and accept invalid objects,1 fails61 pass.309 times out reading without an edit.|

Common successes retain connected Loguru formatting errors,Kedro combined cell
insertion,seekable Pyinaturalist image bytes,ARMI scalar/list handling and exported
Toqito matrix generation. Equal test results do not prove implementations equivalent:
308's Cyclopts633 patch removes negative-flag types rather than deduplicating choices;
309's ARMI patch uses the current value type rather than the declared setting type.
None of these observations supplies task-specific instructions to the solver.

No-edit timeout counts307/308/309/310 are9/6/10/8.310's DVC context reservation
rejects a request exceeding32768 with output8192;missing usage prevents timing
qualification. All failures,no patches,timeouts and context errors remain in40.
The fitted reserve passes307/308/309,with309 only875 seconds below its threshold;
310 is unqualified. Full official-compactor output and overshooting calls remain
counted. H200 fitting does not establish real L4 execution or calibration.

Reject shell-greedy advancement and do not select the unstable shell policy.
Greedy baseline is an inconclusive speed/quality candidate. The next narrow
hypothesis changes only baseline verification:one20-second public behavior or
existing-test check,at most one evidenced correction and rerun. Keep both exact
temperature controls. Earlier286 changed alpha boundary verification and regressed;
this new comparison isolates the route in the faster baseline rather than assuming
that result transfers. Require fresh actual gates,all outcomes,retention and full
cost before repeating or advancing any unchanged package.

### Baseline behavioral verification311314

After complete307–310 outcome review,311–314 registered the same40 adaptive
failure/retention tasks,160 observations and unchanged cv_v2 backend/SDK epoch.
311 repeats307 baseline0.2;312 changes only its import verification instructions.
313 repeats308 baseline0;314 applies the identical verification change at0.
Primary comparisons are312 versus311 and314 versus313. Controls retain their
exact package hashes;tools,localization/repair,root8192 output,thinking4096,
top_p0.95,official compactor and360s/40tool/60turn/60command caps are unchanged.

The descendant chooses one nearest existing test or direct public assertion of
the literal required result and a neighboring/default case,with timeout20s and
its true exit code. One evidenced source correction and same-check rerun is
allowed. Untouched fixture/dependency failure ends that route with one compile
fallback;no installs,mocks,test/config edits or additional test routes. Repeated
import-only/no-test instructions were removed coherently. This is prompt guidance,
not an enforced route or guaranteed correction. Previous286 behavioral alpha
regressed;this new baseline comparison is separately registered.

All four packages compiled and passed a fresh actual scoring fixture with complete
usage. Effective HTTP prompts,all eight stock tool declarations,temperature0.2/0,
output/thinking caps and32768 context were verified against the frozen packages
and archive bytes. Research started2026-10-10T06:27:25.329969UTC with48 workers,
12 per GPU on GPUs4–7,after81.722946 seconds of serving startup. No other owned
controller or predecessor server remained active when this controller launched.

Require every planned outcome,matched repair/evaluator/check-route review and
retention of prior successes. Measure chosen check route,exit-code handling,
evidenced correction,setup loops and full verification overhead rather than
assuming prompt compliance. Preserve context errors,no patches,timeouts and
missing usage. Repeat an unstable gain unchanged;reject regressions. A stable
complete-cost gain and120-task projection with two-hour reserve are required
before unchanged full317. This selected cohort is development evidence;H200
fitting does not certify real L4 deployment.All160 outcomes completed2026-10-10T06:48:49.276777UTC,
21 minutes24 seconds after research start,about449 observations/hour on four H200.
Frozen solver,execution,split,SDK and uv inputs were verified before analysis.

|Run|PASS/40|Mean fitted task seconds|Complete usage|120 tasks plus2h reserve,seconds|
|---|---|---|---|---|
|311 baseline0.2|10|251.312|Yes|37439.221|
|312 behavior0.2|13|302.273|No|43554.533;unqualified|
|313 baseline0|12|255.808|Yes|37978.647|
|314 behavior0|10|312.973|No|44838.478;unqualified|

312 gains five and loses two against311:net+3/40,repository-cluster95% interval
[-0.0488,0.2105].314 gains one and loses three against313:net-2/40,interval
[-0.1538,0.0488].The quality gain in312 is inconclusive and its runtime fails the
reserve;314 regresses and also fails it.Neither advances unchanged to full317.
313 versus311 gains three/loses one,interval[-0.0465,0.1538].Across three unchanged
temperature replicates,baseline solves33/120 and greedy37/120 on40 unique IDs.
These are repeated-task observations,not120 independent tasks or paired model RNG.
Greedy's mean is4.5 seconds higher in this wave;the previous speed advantage is unstable.

All160 traces were automatically audited.All28 changed comparison pairs were
manually reviewed:21 unique pairs,30 distinct sides and9 IDs.All45 successful
implementation patches and common unresolved summaries were inspected.This does
not claim manual reading of every full trace.

|Case|Observed mechanism|
|---|---|

|astanin__python-tabulate-362|311 never edits successfully after29 schema errors and exhausts60 turns;312/313/314 preserve string cells with direct str(cell),11 pass3 skip. Behavior312 probes multiple public cases;schema recovery is also a changed mechanism,not isolated verification causality.|
|graphistry__pygraphistry-1107_interface|311/313 use concrete instance binding to BoundIR with an instance compiler hook,7 pass.314 uses staticmethod binding;its own smoke check passes but the required instance binder spy fails,4 fail3 pass.312 also retains a concrete instance hook and passes.|
|holoviz__param-1073|311/313 warn with _ParamFutureWarning before the retained invalid-value assertion,29 pass.312 uses _ParamPendingDeprecationWarning and ValueError,1 fails28 pass,after four erroneous callback probes.314 only declares an unused sentinel and times out,1 fails28 pass. Explicit-None equivalence is unproved.|
|kedro-org__kedro-4540|311 combines cells but retains the old is_jupyter parameter/helper,1 fails51 pass1 skip.312/313/314 remove the flag and ipylab path and call set_next_input once,52 pass1 skip.312 mocks a public path with an assertion;write_file rejects its /tmp path,so it writes a repository test file instead.|
|pydata__xarray-10185|311 uses membership on a DataArray,1 fails516 pass.312 reads coordinate/data labels via indexing and narrow exceptions,517 pass8 skip1 xfail1 xpass.312 has no actual behavioral check;the source repair succeeds without evidence that verification caused the gain.|
|pyomo__pyomo-3541|311 leaves overflow in squared comparison arithmetic,1 fails6 pass5 skip.312 guards affected evaluation and arithmetic,7 pass5 skip. Its public repro exposes overflow and the later source correction solves it,but caught errors print with exit0 and four timeout20s runs exceed the intended route.314 changes an unrelated visitor and explores cleanup;it does not solve.|
|pypsa__pypsa-1653|311/314 avoid assigning columns already present as index levels,26 pass.313 drops needed levels and returns an empty result,1 fails25 pass.312 consumes its budget reading without a patch.314 creates several probes;the final print-only check reports success on an empty Series and is insufficient to establish the required result.|
|sktime__skpro-574|311 adds unconditional return res and bypasses DataFrame coercion,1 fails2 pass.312/313 unwrap zero-dimensional scalars and correct both integer-zero defaults,3 pass;314 uses np.float64 and passes. Direct scalar assertions support default corrections,but import-policy313 also performs them.|
|terrapower__armi-2102|311/313 preserve list-valued settings by declared underlyingType,28 pass.314 tests the runtime files container instead of the declared setting type and times out,4 fail24 pass.312 uses the declared type and passes but builds an elaborate mock repro that prints errors without necessarily failing.|

Six tasks pass in all four arms:Cyclopts609/633,Loguru1451,Dulwich1568,
Pyinaturalist643 and Toqito1484.Common success preserves connected formatting
errors,continuation parity,seekable bytes and exported vector generation.
Cyclopts633 baseline311 removes negative-flag types while the other arms deduplicate;
the same PASS does not establish semantic equivalence.25 tasks remain unresolved
in every arm;all environment errors,no patches,timeouts and failed tests remain
in the denominator.Healthy-only scores stay null.

Checks are often started before editing.Multiple probes,unbounded network tests,
mocks and scaffold cleanup consume the intended saving.Print-only probes catch
errors with exit0,or report success on an empty result.The write_file tool rejects
/tmp paths;Kedro312 then writes a forbidden repository test file.The official
protected-file filter/restoration remains intact;these signals do not invalidate
or remove a scorer outcome.Xarray312 succeeds without a behavioral check,while
Skpro313 corrects defaults under the import-policy control.Causal quality gain
cannot be assigned to every changed check.

Schemathesis3933 in312/314 has an unreturned official-compaction request,both with
thinking4096 and no explicit temperature/top_p/output cap.The three-times H200
hang guard ends phase1 near1091 seconds;measured partial virtual costs212.775 and
113.056 seconds omit that response.No missing tokens are imputed.Both usage and
reserve qualifications fail;full returned compactor/overshoot cost remains counted.

Reject314 and312 deployment advancement.The next narrow comparison retains exact
311 import and312 behavioral0.2 controls.First replace only the check route with
one inline assertion in the existing environment,without new files,fixtures or
network dependencies;unavailable checks use one compile fallback.Second add only
an edit-first precedence contract to that inline route.Review actual compliance,
true failures/corrections,retention and full cost;prompt limits are not enforcement.
Require fresh actual gates and complete matched evidence before any promotion.

### Baseline inline and edit-first315318

After complete311–314 review,315–318 register160 observations on the same40
adaptive failure/retention IDs.315 repeats exact311 import0.2;316 repeats exact312
behavior0.2.317 changes only the verification section to an inline assertion or
an already-known existing test node,no scratch files or new fixtures.318 adds
only an explicit edit-first precedence paragraph to the identical317 policy.
Primary comparisons are317 versus316 and318 versus317;both must retain solves
against315/316.312 remains a rejected runtime branch,not a promoted reference.

Inline assertions exercise the actual modified public function,its literal result
and one neighboring/default case with true failure exit and timeout20s.No new
files,mocks,network requests or route search are requested.Unavailable setup ends
with one compile fallback.A source correction permits only the same-command rerun;
erroneous probes stop rather than creating new routes.318 separately replaces the
SDK task's suggested pre-edit reproduction with source localization and editing.
All of these are prompt instructions,not enforced route or timing limits.

All tools,localization/repair,sampling0.2/top_p0.95,root8192/thinking4096,official
compactor and360s/40tool/60turn/60command caps remain unchanged.All four packages
compiled and passed fresh actual scoring fixtures with complete usage;effective
HTTP prompts,all eight stock tools,sampling,32768 context and archive bytes were
verified before research registration.Study startup took
84.632 seconds;research started
2026-10-10T07:15:45.898222+00:00 with48 workers on GPUs4–7.

Require all160 outcomes,all matched gains/losses,retained successful mechanisms
and actual compliance/cost review.Keep timeouts,agent errors,no patches and every
missing usage record.Repeat unstable cost-qualified gains unchanged;reject
regressions or reserve failures.Only stable retained-case gain with full usage and
120-task projection plus2h reserve advances unchanged to full317.Adaptive40-task
All160 outcomes completed2026-10-10T07:36:21.326276UTC,20 minutes35 seconds after
research start,about466 observations/hour on four H200.Frozen solver,execution,
split,SDK and uv inputs were verified before analysis.

|Run|PASS/40|Mean fitted task seconds|Complete usage|120 tasks plus2h reserve,seconds|
|---|---|---|---|---|
|315 import control|13|251.710|Yes|37489.872|
|316 behavior control|8|317.516|Yes|45386.524;fails reserve|
|317 inline|11|298.785|Yes|43138.830;61 seconds margin|
|318 inline+edit-first|15|306.344|Yes|44045.908;fails reserve|

317 gains six and loses three against316:net+3/40,repository-cluster95% interval
[-0.0732,0.225].318 gains six and loses two against317:net+4/40,interval[-0.025,0.25].
Against315,317 gains two/loses four and318 gains three/loses one;318's interval
[-0.0488,0.1579] includes zero.316's earlier13/40 gain does not repeat:it now scores
8/40 against13/40 control,2 gains7 losses.All cost observations have complete usage;
316 and318 still fail the reserve.318 exceeds the fitted acceptance total by845.908
seconds.No candidate advances unchanged to full317 or qualifies deployment.

All160 traces were automatically audited.All36 unique changed comparison pairs
were manually reviewed through49 distinct sides and14 IDs,with implementation
hunks,evaluator evidence and relevant actions.All47 successful implementation
patches and22 common unresolved summaries were inspected.This does not claim
manual reading of every full trace.

|Case|Observed mechanism|
|---|---|

|aeye-lab__pymovements-1408|315/317 filter event_name but retain saccade legend labels:1 fail10 pass.316/318 update both scatter labels:11 pass.318 checks several valid and invalid cases after editing;exit0 does not establish the measure=False legend branch.|
|astanin__python-tabulate-362|315 spends its budget after a documentation-only edit.317 converts str(cell) but bypasses None wrapping:1 fail10 pass3 skip.318 converts without that bypass:11 pass3 skip.It still probes multiple APIs,including nonexistent numparse routes;the intended single route is not followed.|
|delgan__loguru-1451|315/317 preserve canonical Invalid format key diagnostics across formatting branches:24 pass.318 instead constructs a different diagnostic:2 fail22 pass.Its inline assertions explicitly bless that new wording and pass;the probe is not independent of the implementation hypothesis.|
|graphistry__pygraphistry-1107_interface|315/317/318 provide concrete instance binding to BoundIR and invoke it from the default compiler path:7 pass.316 declares a non-instantiable Protocol,wrong argument order and optional-only hook:7 fail.Its custom injected binder check passes while the required default hook is absent.|
|holoviz__param-1073|315 uses Optional None and the correct future-warning category:29 pass;explicit None is unproved.316 uses the wrong pending-warning category:1 fail28 pass.317 puts the sentinel inside the class but references it as a global:NameError,1 fail28 pass;its unquoted heredoc also expands backticks.318 uses a module-global sentinel and correct category/order:29 pass,with direct warning assertions.|
|kedro-org__kedro-4540|315/316/318 combine cells,remove is_jupyter and the ipylab branch,and call set_next_input once:52 pass1 skip.317 only changes the caller branch,retaining the obsolete helper contract:1 fail51 pass1 skip.Its mock check hides the unsupported helper signature and reports success.|
|niconoe__pyinaturalist-643|315/317/318 wrap response.content in BytesIO:41 pass.316 tests hasattr(seek),which does not mean seek is supported:1 fail40 pass.An existing test passes before the evaluator adds the required case;its custom response mock also passes.317 adds raise_for_status and uses mocks/tempfiles despite the inline policy.|
|pydata__xarray-10185|315 preserves literal labels when only dimension strings can be indexed;318 uses narrow KeyError/TypeError fallback:517 pass8 skip1 xfail1 xpass.316 never edits.317 blindly indexes all labels:10 fail507 pass,while a print-only repro shows the desired units and misses the neighboring literal-label case.318 succeeds despite repeated malformed/unavailable plotting probes,not because a successful behavior check proved the repair.|
|pyomo__pyomo-3541|315/316 guard evaluation but omit overflow in squared comparison arithmetic:1 fail6 pass5 skip.317/318 guard both evaluation and arithmetic:7 pass5 skip.Traceback output identifies the missed arithmetic before correction.Caught errors nevertheless exit0 and repeated probes exceed the intended route;317 leaves scratch files.|
|pypsa__pypsa-1653|315/318 avoid assigning columns already represented by index levels:26 pass.316 resets necessary index levels:20 fail6 pass.317 drops grouping levels:1 fail25 pass.Print-only probes can report empty or wrong results as success.318 also builds a MockAccessor and multiple pandas simulations despite the policy;its implementation preserves the index contract.|
|sktime__skpro-574|315/317/318 explicitly produce np.float64 scalars:3 pass.316 unwraps x[()] and leaves integer-zero defaults as np.int64:1 fail2 pass.It later tests real-valued examples that miss this default.317 corrects a scalar assertion but then explores erroneous constructors and additional probes;check compliance is incomplete.|
|spack__spack-51723|315/317/318 extract a whitespace token and retain nonnumeric suffixes:2 fail13 pass.316 extracts the numeric dotted prefix:15 pass.317 repairs probe imports and then changes its expected Windows value to match its own implementation,without exercising the suffix semantics that fail the scorer.|
|ucfopen__canvasapi-716|315/316/318 return any object attribute before validating the allowed type:1 fail61 pass.317 validates string/allowed-object branches first:62 pass.Its probes are print-only and use a mock class;wrong-type checks lack an attribute and therefore miss the original bypass.Behavioral evidence does not independently explain this gain.|
|vprusso__toqito-1484_interface|315/317/318 implement exported seeded real/complex matrix generation with dimension guard and rank rejection:15 pass.316 explores without a patch.317 runs uncapped pytest twice,including after a failed/timeout-labelled response;318 also uses existing pytest instead of the requested bounded inline route.|

Four cases pass in all arms:Cyclopts609/633,Dulwich1568 andARMI2102.Successful
repairs respect the delimiter boundary,negative-flag uniqueness,odd continuation
parity and declared list-setting type.Cyclopts633 can pass by removing default
negative types or deduplicating their union;PASS does not establish semantic
equivalence or transfer beyond these tests.All22 common unresolved tasks remain
in the denominator,including Flexget setup/test errors and empty-patch timeouts.
Healthy-only scores remain null.No environment failure is retrospectively excluded.

The inline and edit-first contracts are not enforced.Solver traces still create
scratch scripts,mocks and fixture paths,repeat malformed probes and run uncapped
pytest.Several successful patches lack a successful behavioral check;several failed
ones have self-confirming assertions or caught errors with exit0.Different code
repairs,tool-schema failures and exploration also change between arms;the policy
comparison does not establish a causal check mechanism for every gained task.
Official protected-file filtering and restoration remain intact.

Reject316 quality/cost,317 advancement below baseline,and318 runtime advancement.
Next isolate the same edit-first precedence in the cheaper import-only baseline
against its exact control.Separately remove the existing-test alternative from318
inline verification and repeat the unchanged318 package as an unpromoted diagnostic
reference.Coherently forbid pytest/unittest in that descendant;keep tools,root0.2,
output8192,thinking4096,top_p0.95,official compactor and all six-minute caps unchanged.
Require fresh actual gates,complete retained-case comparison and full cost before
selection.Prompts are not enforcement and H200 does not certify real L4.

### Baseline check-route319322

After complete315–318 review,319–322 register160 observations on the same40
adaptive failure/retention IDs.319 repeats exact315 import0.2;320 repeats exact318
inline+edit-first0.2 as an unpromoted runtime-rejected diagnostic reference.
321 adds only the same edit-first precedence paragraph to319's import-only policy.
322 removes the existing-test alternative and its repeated permission from320,
coherently forbidding pytest/unittest while retaining the inline assertion and
compile fallback.Primary comparisons are321 versus319 and322 versus320.Secondary
322 versus321 and both against319 assess retained repairs and complete cost.

Repeated/uncapped tests,pre-edit repros and self-confirming fixture probes motivate
these distinct checks.The earlier behavior gain did not reproduce;318's15/40
has retained losses and fails the fitted reserve by845.908 seconds.Prompts are not
enforcement;measure actual route compliance and do not attribute every changed
repair to a successful check.No task-specific names,labels or example patches enter
the solver.Only the declared root instruction changes;all eight stock tools,
sampling0.2/top_p0.95,output8192/thinking4096,official compactor and
360s/40tools/60turns/60command caps preserve their bytes.

All four packages compiled and passed fresh actual scoring fixtures with complete
usage.Effective HTTP prompts/tools/sampling,32768 context,ordered IDs and archive
bytes were verified.Startup took76.671 seconds;
research started2026-10-10T08:00:48.855554+00:00 with48 workers
on GPUs4–7.Only one controller runs;predecessor processes and servers exited.

Require all160 outcomes,all matched gains/losses,retained successes and full cost.
Keep timeouts,agent errors,no patches and all unknown usage.Reject regressions and
reserve failures.Repeat unstable cost-qualified gains unchanged;only stable
retained-case improvement with complete usage and120-task projection plus2h reserve
advances unchanged to full317.Adaptive40-task H200 evidence does not certify real
L4 compliance or blind transfer.All160 observations completed2026-10-10T08:22:19.282710UTC,
21 minutes30 seconds after research start,about446 observations/hour on four H200.
Frozen package/execution/split inputs were verified before analysis.

|Run|PASS/40|Mean fitted seconds|Complete usage|120 tasks plus2h reserve,seconds|
|---|---|---|---|---|
|319 import control|10|277.746|Yes|40606.170|
|320 inline-direct control|12|297.579|No;one unreturned call|42986.148;unqualified|
|321 import-direct|10|272.868|Yes|40020.792|
|322 inline-only|13|299.210|Yes|43181.854;18.146 seconds margin|

321 gains three/loses three against319:no net gain,repository-cluster95% interval
[-0.125,0.1190].322 gains six/loses five against320:net+1,interval[-0.1579,0.2143].
Against319,322 gains seven/loses four:net+3,interval[-0.0811,0.2439].320 gains five/
loses three against319 but has unknown usage on Jsonargparse717.All intervals
include zero.No candidate advances to deployment or is claimed stronger overall.
322 technically fits the proxy rule but its18-second margin cannot qualify L4.

All160 traces were automatically audited;all36 changed comparison pairs were
reviewed through55 distinct sides and19 IDs,including implementation hunks,
evaluator evidence and relevant actions.All45 successful implementations and18
common unresolved summaries were inspected;not every full trace was manually read.

|Case|Observed mechanism|
|---|---|

|BrianPugh__cyclopts-609|319/320/322 preserve delimiter behavior:81 pass.321 renames the help-index function without fixing its callers,ending with11 failures and a timeout.This is an incomplete caller repair,not proof that edit-first guidance always harms.|
|aeye-lab__pymovements-1408|319/321 add filtering but omit legend-label changes:1 fail10 pass.320/322 change both labels:11 pass.322 nevertheless uses mock/probe setup twice;prompt-only check bounds are not enforced.|
|astanin__python-tabulate-362|319 uses str(cell) without a None bypass:11 pass3 skip.320/321/322 bypass None conversion/wrapping:1 fail10 pass3 skip.Print probes and their expected values do not preserve neighboring optional-bool-string output.|
|delgan__loguru-1451|319/321 preserve canonical Invalid format key diagnostics:24 pass.320 repeatedly reads formatting code and times out without a patch.322 invents different wording:2 fail22 pass.Independent source/issue review is a hypothesis for preventing this mismatch,not an established recovery.|
|graphistry__pygraphistry-1107_interface|319 passes an extra params argument and constructs BoundIR with an unsupported keyword:6 fail1 pass.320/321/322 use the concrete two-argument binder/default compiler hook:7 pass.Import-only checks cannot establish the binder contract.|
|holoviz__param-1073|319 uses the wrong warning category:1 fail28 pass.320 leaves kwargs migration unfinished;321 only adds a sentinel.322 uses a module sentinel and ParamFutureWarning:29 pass,despite three failing fixture probes.|
|jelmer__dulwich-1568|319/321/322 handle continuation parity and CRLF:83 pass2 skip.320 checks LF before CRLF and strips the wrong byte span:1 fail82 pass2 skip;repeated malformed heredocs exhaust its budget.322 passes current tests but its zero-length suffix slice remains a transfer concern.|
|jelmer__dulwich-1699|319/320/321 place the explicit system override inside the NOSYSTEM guard:1 fail102 pass2 skip.322 gives the explicit path precedence:103 pass2 skip.It leaves scratch configuration files;passing this verifier does not endorse those artifacts.|
|kedro-org__kedro-4540|319 removes the helper expected by callers/tests:3 fail49 pass1 skip.320/322 only collapse the caller branch and leave the obsolete helper signature:1 fail51 pass1 skip.321 keeps the helper and removes its obsolete flag/ipylab path:52 pass1 skip.Mock checks can miss the remaining helper contract.|
|macbre__sql-metadata-625_interface|319 only creates a reproducer;321 suppresses Python warnings although the message is a logger event.320 handles nested generator logging and restores logger state:10 pass.322 repeatedly probes channels without editing.320s PASS does not establish that its broad logging suppression is safe beyond this case.|
|omni-us__jsonargparse-717|319/320 exhaust exploration with no source patch;320 has one unreturned model request,so usage is unknown.321 returns no patch after failed edit calls.322 preserves linked targets through validation in both dump/save,then strips them:57 pass22 subtests pass.It still performs five verification probes.|
|omni-us__jsonargparse-839|319/320 do not edit.321 spends its allocation writing a179-line reproducer and leaves the actual predicate unchanged.322 removes the extra-key rejection in the existing subclass predicate:54 pass1 skip12 subtests pass;its remaining unittest scratch script and failed imports show incomplete policy compliance.|
|pydata__xarray-10185|319/320/321 resolve string coordinates while preserving literal labels:517 pass8 skip1 xfail1 xpass.322 only stores x/y fields and times out before changing label conversion:1 fail516 pass.Quality loss is an incomplete implementation.|
|pyomo__pyomo-3541|319 writes only a reproducer.321 guards one evaluation but omits line-search arithmetic.322 guards evaluation yet leaves fkp1**2 overflow.320 guards both evaluation and comparison:7 pass5 skip.320 still creates/repeats fixtures;the added check route is not an isolated causal explanation.|
|pypsa__pypsa-1653|319/320 drop index levels;321 resets index alignment and fails20 of26 tests.322 avoids assigning columns already represented in the index:26 pass.A print-only pandas simulation cannot independently certify the repository accessor.|
|sktime__skpro-574|319/322 explicitly return np.float64:3 pass.320 unwraps scalars and changes integer-zero defaults to floats:3 pass.321 unwraps x[()] while preserving integer-zero defaults:1 fail2 pass.The neighboring default matters even when the reported nonzero example works.|
|sqlfluff__sqlfluff-7622|319 has no implementation.320 adds the option metadata/type declaration and dialect-specific quoted-segment fixes:33 pass.321 adds a config keyword without a loaded default:2 fail31 pass.322 additionally omits metadata/uses RawSegment:7 fail26 pass.Configuration declaration and consuming code must agree.|
|ucfopen__canvasapi-716|319/320/322 return an arbitrary object attribute before validating allowed types:1 fail61 pass.321 validates allowed object branches before extracting the attribute:62 pass.Mock probes that omit attributes on invalid types miss the bypass.|
|vprusso__toqito-1484_interface|319/320/321 implement and export seeded real/complex rank-checked generation:15 pass.322 tests a scratch function without creating the implementation and times out with no patch.320 unnecessarily attempts to delete protected scaffold after a successful check.|

Three common successes remain:Cyclopts633 removes duplicate negative flags or
excludes None variants,Pyinaturalist643 uses seekable BytesIO of response content,
andARMI2102 follows the declared list-setting type.Case PASS does not establish
semantic equivalence of alternative implementations beyond this verifier.All18
common unresolved IDs retain timeout,functional/environment failure and no-patch
outcomes;there is no healthy-only exclusion.

The user explicitly challenged the40-task assessment size.Next evaluate complete
systems on all317 exact external_dev IDs in source order,with contemporaneous
baseline and diagnostic inline-only controls.Small cohorts remain for targeted
bug checks;they cannot choose a final winner.Independent read-only Gemma source
review is a new structural hypothesis drawn from incomplete caller/default/error
repairs and misleading self-confirming probes.The root retains its import route,
stock tools and sampling;the reviewer has a fresh issue context,read_file/get_status
only and2048-output/512-thinking allowance in the same360-second session.
Compare required versus conditional review,including actual invocation/correction,
retained losses and complete nested costs.No bootstrap or mandatory localization
stage is reintroduced.No labels or task-specific examples enter the package.

### Baseline full systems331338

All2536 observations completed on the unchanged317 cv_v2 external_dev IDs.
Frozen solver, worker, SDK, environment, split and evaluator bindings were verified
before completed analysis.331 repeats exact319;332 repeats exact322.333/334 use
required/conditional implement-review-finalize stages;335/336 use medium/deep
source analysis before final repair;337/338 use medium/deep source implementation
before final repair. These are bundled ADK system ports, not native reproductions.
Only the initial SDK user message or later stage system contains the complete issue,
once per request. Each stage shares the360s/40tools/60turns/60command allocation.
The role/report and complete effective-issue gates preceded registration.

|Run|PASS/317|Timeouts|Gains/losses vs331|Recorded mean L4 seconds|Unknown usage tasks|120 tasks plus2h reserve, seconds|
|---|---:|---:|---:|---:|---:|---:|
|331|106|65|0/0|234.803|1|35456.110|
|332|102|115|12/16|278.389|2|40686.409|
|333|79|203|7/34|359.240|3|50388.518|
|334|77|202|4/33|356.186|3|50022.046|
|335|70|193|6/42|353.602|4|49712.027|
|336|55|211|4/55|351.915|5|49509.569|
|337|95|178|10/21|353.181|2|49661.471|
|338|86|197|11/31|355.899|2|49987.648|

331 remains the strongest measured solver in this contemporaneous full comparison:
106/317,33.44%. No descendant improves it.332 is net-4 with repository-cluster95%
interval[-0.0462,0.0220];337 is net-11 with interval[-0.0685,0].333–336 and338 have
negative intervals excluding zero. All intervals are conditional on adaptively used
development repositories, without multiple-search correction or paired model RNG.
Reject333–338 as current packages; retain332 as an unpromoted diagnostic. The127/317
objective is unmet. Scores from earlier SDK/budget epochs cannot isolate a policy gain.

The cost columns preserve known portions of incomplete tasks and are lower bounds,
not qualified complete means. Every arm has missing usage. All22 incomplete cases have an unreturned official
compaction request with no output-token cap; cancellation at the3x H200 hang guard
leaves its model usage unknown. This is an observed accounting/compaction failure,
not a recovered zero-cost response. All fitted reserve gates
remain false, including331/332 whose recorded lower bounds fit.333–338 already exceed
43200 seconds including startup and7200-second reserve on recorded cost alone.
Overshooting calls are retained. H200 execution does not certify actual L4 runtime.
Complete quality denominators include every timeout, no patch and agent error;
healthy-only rates remain null. A scorer PASS can coexist with incomplete agent usage,
as for338/Pint2203; preserve both facts. Resolve accounting before any promotion.

All2536 cases were audited automatically. The completed changed-case review covers
554 matched gain/loss pairs across both controls,519 distinct run/ID sides and93 IDs.
Implementation hunks and evaluator evidence were inspected for the93 changed IDs,
including all non-timeout functional losses; action/HTTP summaries establish stage
arrival, first source edit, malformed actions and cost for every case. This is not
manual reading of every full trace.187 IDs remain unresolved in every arm; they stay
in the denominator and their exact root causes are not all established.

The dominant stage loss is exhaustion before final repair: timeout cases with no
finalize model request are174/203,174/202,120/193,137/211,131/178 and138/197 for333–338.
This does not imply no useful edit:38,31,9,5,33 and30 of their respective PASS cases
have no finalize request. Expert patches can survive timeout and score successfully.
Read-only source analysis delays the first source edit: median generated output
before it is7935/7568 tokens for335/336, versus4397 for331 and2853/3493 for337/338.
Ordinary model generation dominates the fitted expense; compaction output accounts
for about7–12%, and recorded tool wall totals are763–2495 seconds per arm. Stated
stage bounds are guidance, not enforcement, so these outcomes reject these complete
packages rather than all possible delegation or review architectures.

Functional losses expose concrete contracts. Stravalib709 fixes must preserve medium
priority's half-quota branch while respecting both rate windows;332/335 omit it and
333 broadens it incorrectly. Fromager1106 requires mutating lists inside a frozen
node, not rebinding its children field. Pelita863 requires the exact blue/red display,
not the team name. Skpro574 requires np.float64 for default zero as well as nonzero
results. Sparse870 needs correct signed complex zero equality, not a loose flag that
leaves -0j rejected. Pint2203 needs registry validation of serialized units;335 also
removes the function signature and introduces an indentation failure. Dynaconf1293
misses the list command's error exit; Meson14611 leaves option precedence unchanged.
Missing source_report/patch_review_report causes several agent errors; an optional
report repair has CPU rendering coverage but no demonstrated model or quality gain,
and cannot explain or repair the much larger timeout regression alone.

Successful changed patches connect both sides of a contract: FontTools lexer/parser
and numeric serialization, IPython stream aggregation and notebook consumers,
NetworkX graph constructors, Nilearn option declaration and consumer, SCIM schema
hooks for both Path and Reference, Dulwich continuation parity and CRLF handling,
Conan conversion and serialization, and Meson configuration precedence. Small precise
changes handle PSD UTF-16 code-unit length, NumPy scalar/default types and warning or
exception categories. Successful verification does not endorse unrelated scratch
artifacts or prove arbitrary alternative patches equivalent beyond this verifier.

Stock edit mismatch/schema/syntax errors and missed caller/default/fallback sites
support a cheaper structural search. Next compare six single-loop packages on the
frozen159 search_half_v1 IDs: exact331-compatible control, a coherent loop control,
compact AST/source context, unique syntax-checked edits, identical real base/current
import assertions, and the three components combined. Components compare to the
coherent loop; bundled policy compares to the exact baseline. Lexical uses do not
establish a resolved call graph and generated assertions are not independent gold
verification. Each actual packaged feature must execute in the technical fixture,
with correct full issue, sampling, usage and public-behavior retention, before any
research registration. No quality score is inferred from CPU probes. Promising
unchanged packages require complete matched317 confirmation and unstable gains repeat.

A separate conditional signature/caller audit is packaged and CPU-dispatched through
the actual official skill executor. It flags literal imported calls that bind to the
base signature but not the changed signature, then requires caller repair and a
second clean audit. Dynamic calls, methods and reexports remain coverage limitations.
It is not inserted into the frozen six-arm study, and still requires an actual Gemma
mechanism gate and matched quality comparison before any improvement claim.

Raw analysis, verification, paired reviews and timing evidence remain in
.runtime/diagnostics/alpha-search/20261010; frozen run inputs remain in each experiment.

### Contract components339344

The completed331–338 comparison retained331 as the strongest quality reference
without runtime qualification. The subsequent six-arm search uses exactly the
frozen159 search_half_v1 IDs in source order, one unseeded replicate, shared
360s/40tools/60turns/60command caps and unchanged root sampling.339 repeats331's
solver bytes;340 is the coherent single-loop control.341/342/343 add bounded
source context, guarded edits or paired base/current import assertions respectively;
344 combines all three. Compare components to340 and the bundled loop to339.
These are permitted Kaggle skill packages, not native agent reproductions.

Generic v3 fixtures passed behavior but bypassed all scripts; v4 early loading
enabled edit and combined execution while separate context/probe still bypassed
their routes. Both technical campaigns stopped before research registration.
Their immutable inputs and observations remain in diagnostics. New v5 technical
fixtures explicitly request available script dispatch on the same public default
and explicit-input behavior. All six actual model/scorer gates passed, including
full unique issue delivery, sampling and complete usage, before339–344 registration.
All candidate bytes are identical to v4; external159 issues remain unchanged.
Explicit technical dispatch establishes capability, not natural use or quality.
Audit actual scripts, shell bypasses, malformed edits and assertions on real tasks.

Research started2026-10-10T15:46:20.259208UTC with48 independent workers on GPUs4–7.
Startup took78.871 seconds. All954 outcomes are required; frozen run inputs and
ordered cohort bindings were verified after registration. A read-only completed
analyzer waits for the entire controller and servers to exit, then records both
control comparisons, all changed pairs, successful/failed implementations and
actual feature adoption. No second inference controller runs.

The user stopped the series on2026-10-10 to release GPUs4–7 for a GLM teacher
trajectory pipeline. The controller, four servers and waiting completed analyzer
were stopped; all inputs and completed traces remain intact. Final observed counts
are106,106,105,104,106,105 for339–344, out of159 planned per arm. Observed passes
are36,32,32,29,31,29. These are incomplete, completion-selected counts, not final
quality estimates or evidence for candidate selection. No promotion is made.

Keep every timeout, no patch, agent error and
unknown usage. Reject net regressions and runtime failures; repeat unstable gains
and advance promising unchanged packages to complete matched317 confirmation.
Half-set scores are adaptive development feedback. Missing usage and H200 timing
cannot qualify a deployment; require complete cost and the documented reserve rule.

A separate thought-history descendant of331 is prepared without changing the
stopped arms. It changes only include_thoughts to false, retaining4096 internal
thinking and8192 output tokens. The pinned SDK CPU mock-provider check compiles
both unchanged control and descendant, observes all four root/compaction requests,
retains reasoning mode and returned usage, and confirms thought parts disappear
from history and summarizer input. This corrects the evaluator's prior assumption
that thought visibility determines reasoning mode. Current registered configurations
have identical visibility/mode, so their descriptors and frozen inputs stay intact.
The full repository check passes1013 tests. No actual Gemma gate or quality gain
is established for the new descendant. Official compaction still has no output
cap; shorter history may reduce its occurrence but cannot guarantee bounded cost.
After the complete339–344 review and cleanup, consider this independent mechanism
with contemporaneous controls and actual issue/behavior/usage compatibility.
The prepared v2 declaration adds that mandatory gate without changing the solver
hash. It requires generated reasoning before a later request, preserved tool
results, omitted assistant reasoning and SDK thought events, and full completion
usage matching HTTP, clock and observation. CPU tests reject disabled reasoning,
exposed thoughts, a final-call-only reasoning fixture, lost tool results and
missing or reduced cost. The active339–344 controller and evaluator stay unchanged.
This prepares future compatibility; it does not establish a real Gemma gate or gain.
