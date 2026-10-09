# 2026-10-08_065_live-swe-agent-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_041_live-swe-agent-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_057_live-swe-agent-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 81 PASS (25.55%), repository macro 25.26%. The previous completed method run 2026-10-08_041_live-swe-agent-kaggle-cv2 recorded 78 PASS; the raw difference is +3. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 11 exclusive PASS and misses 21 baseline PASS.

Outcome counts: {'timeout': 198, 'fail': 33, 'pass': 81, 'agent_error': 5}. Provider-usage accounting is incomplete for 2 observations. The recorded 120-task virtual-L4 projection is 8.69 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 2 | 0 |
| edit_contract | 126 | 54 |
| incomplete_cost | 2 | 0 |
| initial_context | 1 | 0 |
| invalid_source | 16 | 6 |
| no_edit_before_timeout | 40 | 0 |
| post_submission_actions | 32 | 56 |
| test_modification | 15 | 3 |
| verification_patch_conflict | 3 | 0 |
| verification_setup_loop | 5 | 1 |

| Evaluator observation | Cases |
|---|---:|
| no_non_scaffold_patch | 72 |
| multiple_failed_tests | 74 |
| one_failed_with_other_passes | 74 |
| pass | 81 |
| syntax | 2 |
| one_failed_without_other_passes | 4 |
| other_test_failure | 3 |
| patch_application | 3 |
| model_context | 1 |
| collection | 3 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 35 | 10 |
| collection | 2 | 0 |
| command_error | 234 | 45 |
| edit_mismatch | 47 | 22 |
| edit_or_skill_error | 144 | 64 |
| fixture | 1 | 0 |
| missing_dependency | 32 | 8 |
| search_miss | 183 | 28 |
| skill_dispatch | 14 | 0 |
| syntax | 15 | 8 |
| timeout | 31 | 5 |
| wrong_path | 48 | 14 |

### Budget and termination

Provider-usage accounting is complete in 315/317 cases. Automatic compaction consumed 16.0% of observed output tokens. Successful cases contain 177 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 29/81 |
| 20 | 45/81 |
| 25 | 62/81 |
| 30 | 71/81 |
| 35 | 77/81 |
| 40 | 79/81 |
| 45 | 81/81 |

Only 45/81 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 243/317 cases. Their median observed output before that action was 2509 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

This replicate uniquely solved two interface tasks. It can adapt an implementation across a new module and hook points, and reason about an abstract-base contract while preserving concrete subclasses.

Failure examples reviewed:

- `x_Flexget__Flexget-4518`: The implementation changed hybrid-hdr to hybridhdr, but accompanying test changes obstructed the verifier's test patch. A plausible source fix was lost at patch application, before its behavior could be accepted.
- `x_agronholm__sqlacodegen-391`: Adding CLI flags and initialization behavior did not preserve the complete public CLI contract. The trace's broad implementation claim did not substitute for checking the existing parsing/error path.

Success examples reviewed:

- `x_graphistry__pygraphistry-1107_interface`: The successful patch introduced a typed FrontendBinder skeleton, minimal associated types and a compile hook; seven evaluator tests passed. New-file creation and import verification must remain available. Other agents generated escaped triple quotes or ran out of time navigating unrelated code.
- `x_marshmallow-code__marshmallow-2925_interface`: The patch guarded both Number and Mapping using their required type hooks, while the visible checks exercised concrete Integer and Dict. The evaluator passed 224 tests. This is useful generalization from one named base class to its structurally equivalent sibling.

### Proposed changes and retention checks

Retain: Adaptive hypotheses, behavior-preserving interface scaffolding and explicit concrete-subclass checks.

Test: Keep adaptation focused on a demonstrated obstacle; use bounded source windows, safe new-module creation, protected tests/configuration and a brief final stage. Do not require a custom helper before the cause is visible.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
