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

The new w5 prefixes are incomplete. Their changes include complete rather than
minimal fixes, visible requirement/site notes, one bounded regression test and
extra analyst/finisher stages. Only the generic complete-fix and verification
ideas are advanced here. Extra stages require evidence of their own; no worked
examples or root-restart strategy are adopted.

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
