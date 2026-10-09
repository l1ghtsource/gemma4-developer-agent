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
