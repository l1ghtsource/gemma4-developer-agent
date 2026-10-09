# 2026-10-08_066_swe-agent-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_042_swe-agent-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_058_swe-agent-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 84 PASS (26.50%), repository macro 26.55%. The previous completed method run 2026-10-08_042_swe-agent-kaggle-cv2 recorded 73 PASS; the raw difference is +11. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 13 exclusive PASS and misses 20 baseline PASS.

Outcome counts: {'timeout': 191, 'fail': 34, 'pass': 84, 'agent_error': 7, 'invalid_patch': 1}. Provider-usage accounting is incomplete for 3 observations. The recorded 120-task virtual-L4 projection is 8.74 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 1 | 0 |
| edit_contract | 99 | 28 |
| incomplete_cost | 3 | 0 |
| initial_context | 1 | 0 |
| invalid_source | 17 | 5 |
| no_edit_before_timeout | 38 | 0 |
| post_submission_actions | 41 | 59 |
| test_modification | 26 | 7 |
| verification_patch_conflict | 6 | 0 |
| verification_setup_loop | 2 | 1 |

| Evaluator observation | Cases |
|---|---:|
| multiple_failed_tests | 91 |
| one_failed_with_other_passes | 77 |
| no_non_scaffold_patch | 42 |
| syntax | 6 |
| pass | 84 |
| one_failed_without_other_passes | 4 |
| patch_application | 7 |
| model_context | 1 |
| collection | 2 |
| other_test_failure | 3 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 29 | 25 |
| command_error | 157 | 42 |
| edit_mismatch | 100 | 44 |
| edit_or_skill_error | 134 | 30 |
| fixture | 1 | 0 |
| missing_dependency | 30 | 6 |
| search_miss | 133 | 26 |
| skill_dispatch | 44 | 3 |
| syntax | 16 | 6 |
| timeout | 60 | 8 |
| wrong_path | 39 | 13 |

### Budget and termination

Provider-usage accounting is complete in 314/317 cases. Automatic compaction consumed 14.9% of observed output tokens. Successful cases contain 223 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 18/84 |
| 20 | 47/84 |
| 25 | 64/84 |
| 30 | 74/84 |
| 35 | 81/84 |
| 40 | 84/84 |
| 45 | 84/84 |

Only 45/84 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 267/317 cases. Their median observed output before that action was 2402 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

Precise function navigation can solve a nontrivial API change across related source paths. The xarray task is its unique success in this replicate. Repository context helps when it is tied to an explicit caller or public convention.

Failure examples reviewed:

- `x_Kozea__Radicale-1766`: A one-line response-status change used item existence to choose NO_CONTENT versus CREATED. It broke the neighboring whole-calendar PUT behavior: one test failed while 99 passed. The wrong branch abstraction survived an apparently minimal edit.
- `x_All-Hands-AI__openhands-aci-157`: The editor boundary repair remained incomplete. A precise edit is not enough when the required invariant spans both start and end validation.

Success examples reviewed:

- `x_pydata__xarray-10185`: The FacetGrid units change passed 517 evaluator tests with eight skips. The actual source patch is retained separately from the temporary reproducer and injected scaffold; the raw patch prefix alone is not enough to attribute the fix.
- `x_pvlib__pvlib-python-2400`: The patch changed the two spectral coefficient keys to the required fs4-2 and fs4-1 without changing their numerical values. All 47 evaluator tests passed. The important repair is the public identifier contract, not another coefficient approximation.

### Proposed changes and retention checks

Retain: Fresh exact source blocks, responsible-function and caller inspection, public error/signature conventions.

Test: Use actionable edit failures, syntax-check edits before mutation, verify the adjacent branch and stop after successful submission. Do not turn a full-file reread into the default recovery action.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
