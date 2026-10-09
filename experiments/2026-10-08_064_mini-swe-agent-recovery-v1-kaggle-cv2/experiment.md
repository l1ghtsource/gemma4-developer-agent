# 2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_040_mini-swe-agent-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_056_mini-swe-agent-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 84 PASS (26.50%), repository macro 26.72%. The previous completed method run 2026-10-08_040_mini-swe-agent-kaggle-cv2 recorded 77 PASS; the raw difference is +7. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 15 exclusive PASS and misses 22 baseline PASS.

Outcome counts: {'timeout': 194, 'fail': 33, 'pass': 84, 'agent_error': 6}. Provider-usage accounting is incomplete for 1 observations. The recorded 120-task virtual-L4 projection is 8.69 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 2 | 1 |
| edit_contract | 93 | 36 |
| incomplete_cost | 1 | 0 |
| initial_context | 1 | 0 |
| invalid_source | 15 | 8 |
| no_edit_before_timeout | 36 | 0 |
| post_submission_actions | 37 | 56 |
| test_modification | 24 | 7 |
| verification_patch_conflict | 5 | 0 |
| verification_setup_loop | 5 | 1 |

| Evaluator observation | Cases |
|---|---:|
| no_non_scaffold_patch | 42 |
| one_failed_with_other_passes | 81 |
| multiple_failed_tests | 86 |
| pass | 84 |
| syntax | 6 |
| one_failed_without_other_passes | 4 |
| other_test_failure | 4 |
| patch_application | 5 |
| collection | 4 |
| model_context | 1 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 65 | 12 |
| collection | 1 | 0 |
| command_error | 185 | 60 |
| edit_mismatch | 107 | 22 |
| edit_or_skill_error | 110 | 35 |
| fixture | 1 | 0 |
| missing_dependency | 29 | 9 |
| search_miss | 171 | 28 |
| skill_dispatch | 15 | 2 |
| syntax | 14 | 8 |
| timeout | 42 | 13 |
| wrong_path | 40 | 11 |

### Budget and termination

Provider-usage accounting is complete in 316/317 cases. Automatic compaction consumed 16.0% of observed output tokens. Successful cases contain 192 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 24/84 |
| 20 | 44/84 |
| 25 | 63/84 |
| 30 | 74/84 |
| 35 | 79/84 |
| 40 | 84/84 |
| 45 | 84/84 |

Only 40/84 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 271/317 cases. Their median observed output before that action was 2124 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

The thin loop can solve a small repository-specific defect without architectural scaffolding. It has three exclusive successes in this eight-run comparison: cibuildwheel-2541, pypsa-1653 and canvasapi-716. Exclusive successes describe this replicate, not intrinsic ownership of a capability.

Failure examples reviewed:

- `x_agronholm__sqlacodegen-419`: The trace initially checked generated text for nullable=False instead of executing the generated model. It then discovered that Field(nullable=False, sa_column=...) violates SQLModel's contract, spent additional calls repairing a mock model without a primary key, and created test files that conflicted with the verifier patch. This combines an invalid proof obligation, fixture work and protected-file contamination.
- `x_All-Hands-AI__openhands-aci-157`: Changing end-line clipping alone left an invalid start/end-range boundary wrong. The evaluator reported one failed and four passed tests. Inspecting the caller and invalid-range convention is more useful than another broad successful test.

Success examples reviewed:

- `x_pypa__cibuildwheel-2541`: The repair reused the repository's existing empty-environment handling convention for CIBW_ARCHS. The evaluator passed 51 tests. A temporary reproduce file was still included in the patch: successful execution does not imply a clean production diff.
- `x_pypsa__pypsa-1653`: The statistics repair distinguished grouping columns already present as index levels from ordinary columns, avoiding ambiguous pandas grouping while preserving both categories. The evaluator passed 26 tests. This is an exclusive success retained as a regression control.

### Proposed changes and retention checks

Retain: Direct implementation localization, small exact repairs, use of existing option conventions and a narrow executable check.

Test: Bound observations, keep reproductions in scratch, verify generated code rather than its text, protect acceptance-test paths, and make terminal submission a distinct stage if the small study confirms a benefit.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
