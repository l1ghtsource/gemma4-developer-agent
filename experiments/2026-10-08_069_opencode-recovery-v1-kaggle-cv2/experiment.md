# 2026-10-08_069_opencode-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_045_opencode-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_061_opencode-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 79 PASS (24.92%), repository macro 23.63%. The previous completed method run 2026-10-08_045_opencode-kaggle-cv2 recorded 88 PASS; the raw difference is -9. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 10 exclusive PASS and misses 22 baseline PASS.

Outcome counts: {'timeout': 202, 'pass': 79, 'fail': 27, 'agent_error': 9}. Provider-usage accounting is incomplete for 3 observations. The recorded 120-task virtual-L4 projection is 8.69 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 1 | 0 |
| edit_contract | 139 | 32 |
| incomplete_cost | 3 | 0 |
| initial_context | 1 | 0 |
| invalid_source | 13 | 6 |
| no_edit_before_timeout | 37 | 0 |
| post_submission_actions | 27 | 44 |
| test_modification | 37 | 4 |
| verification_patch_conflict | 8 | 0 |
| verification_setup_loop | 4 | 1 |

| Evaluator observation | Cases |
|---|---:|
| one_failed_with_other_passes | 77 |
| multiple_failed_tests | 86 |
| no_non_scaffold_patch | 48 |
| pass | 79 |
| syntax | 4 |
| other_test_failure | 5 |
| collection | 4 |
| patch_application | 8 |
| one_failed_without_other_passes | 5 |
| model_context | 1 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 69 | 18 |
| command_error | 148 | 39 |
| edit_mismatch | 112 | 24 |
| edit_or_skill_error | 248 | 38 |
| fixture | 1 | 0 |
| missing_dependency | 29 | 8 |
| search_miss | 154 | 33 |
| skill_dispatch | 48 | 1 |
| syntax | 13 | 9 |
| timeout | 57 | 6 |
| wrong_path | 40 | 12 |

### Budget and termination

Provider-usage accounting is complete in 314/317 cases. Automatic compaction consumed 14.6% of observed output tokens. Successful cases contain 153 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 19/79 |
| 20 | 44/79 |
| 25 | 65/79 |
| 30 | 71/79 |
| 35 | 75/79 |
| 40 | 77/79 |
| 45 | 79/79 |

Only 43/79 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 263/317 cases. Their median observed output before that action was 2300 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

Repository conventions are valuable for deprecations, sentinels, public imports and annotation behavior. The method has three exclusive successes in this replicate, but its raw score fell relative to exp045 and the user reports that exp045 is still running on Kaggle after 13 hours.

Failure examples reviewed:

- `x_QuantEcon__QuantEcon.py-769`: The patch repaired ratio_min bookkeeping but also changed the tolerance comparison from <= ratio_min + tolerance to < ratio_min - tolerance. The extra mathematical change broke the Kostreva ray-termination case: one failure and six passes. Smaller is not equivalent to causally narrower.
- `x_aeye-lab__pymovements-1408`: The added feature passed ten cases but regressed the old unlabeled-line default when fit_measure=False. The sibling/default behavior must be part of the proof obligation.
- `x_AbsaOSS__generate-release-notes-207`: Test changes conflicted with the verifier patch before scoring; this run has the most verifier-patch conflicts among the eight methods.

Success examples reviewed:

- `x_holoviz__param-1073`: The watcher/deprecation repair followed the repository's sentinel and warning conventions; 29 evaluator tests passed. A generic replacement of the public default would miss this convention.
- `x_deepset-ai__haystack-10547`: The string-annotation repair eventually used the actual repository API after an initial invented import failed. Recovery from that error is useful; repeatedly guessing imports would waste the same budget.

### Proposed changes and retention checks

Retain: Sibling conventions, actual public imports, sentinel/default handling and recovery grounded in an observed definition.

Test: Remove unnecessary planning and duplicate context, test the nearest old behavior, constrain output and commands, and examine actual deployment timing. Exp045's 8192-token output cap can overrun a nominal task cap; its incomplete 8.65-hour local fit is not evidence of Kaggle compliance.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
