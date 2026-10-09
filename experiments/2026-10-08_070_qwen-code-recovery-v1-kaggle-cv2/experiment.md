# 2026-10-08_070_qwen-code-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_046_qwen-code-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_062_qwen-code-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 87 PASS (27.44%), repository macro 27.15%. The previous completed method run 2026-10-08_046_qwen-code-kaggle-cv2 recorded 58 PASS; the raw difference is +29. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 13 exclusive PASS and misses 17 baseline PASS.

Outcome counts: {'timeout': 189, 'pass': 87, 'fail': 35, 'agent_error': 6}. Provider-usage accounting is incomplete for 1 observations. The recorded 120-task virtual-L4 projection is 8.56 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 2 | 0 |
| edit_contract | 70 | 29 |
| incomplete_cost | 1 | 0 |
| initial_context | 1 | 0 |
| invalid_source | 9 | 5 |
| no_edit_before_timeout | 43 | 0 |
| post_submission_actions | 38 | 56 |
| test_modification | 23 | 6 |
| verification_patch_conflict | 5 | 0 |
| verification_setup_loop | 5 | 0 |

| Evaluator observation | Cases |
|---|---:|
| no_non_scaffold_patch | 52 |
| one_failed_with_other_passes | 83 |
| multiple_failed_tests | 77 |
| pass | 87 |
| syntax | 4 |
| one_failed_without_other_passes | 2 |
| other_test_failure | 4 |
| patch_application | 5 |
| model_context | 1 |
| collection | 2 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 54 | 17 |
| collection | 1 | 0 |
| command_error | 172 | 50 |
| edit_mismatch | 138 | 28 |
| edit_or_skill_error | 82 | 29 |
| fixture | 1 | 0 |
| missing_dependency | 27 | 6 |
| search_miss | 204 | 44 |
| skill_dispatch | 7 | 1 |
| syntax | 7 | 5 |
| timeout | 34 | 6 |
| wrong_path | 36 | 17 |

### Budget and termination

Provider-usage accounting is complete in 316/317 cases. Automatic compaction consumed 15.1% of observed output tokens. Successful cases contain 171 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 24/87 |
| 20 | 50/87 |
| 25 | 70/87 |
| 30 | 79/87 |
| 35 | 84/87 |
| 40 | 87/87 |
| 45 | 87/87 |

Only 47/87 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 263/317 cases. Their median observed output before that action was 2202 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

A compact locate/implement/verify plan can cover subtle lexical edge cases and multiple relevant paths. It has the second-lowest successful-call mean after the thin-loop method in the initial audit, with one exclusive success in this replicate.

Failure examples reviewed:

- `x_Unidata__MetPy-3796`: Adding 'not el_pressure.size or' prevented a reduction exception but sent the no-equilibrium-level case to the wrong NaN result. The evaluator expected a finite LFC near 92303.546; one case failed while 224 passed. Checking only disappearance of the exception proved the wrong behavior.
- `x_All-Hands-AI__openhands-aci-157`: Test-path modification caused acceptance-patch conflict. An otherwise plausible repair is not accepted if it contaminates the test patch.
- `x_AbsaOSS__generate-release-notes-207`: The certificate verification repair was not sufficient to pass the complete request/mock contract. Inspect the actual request signature instead of inventing argument behavior.

Success examples reviewed:

- `x_jelmer__dulwich-1568`: The line-continuation repair handled trailing backslashes, LF/CRLF and relevant parity cases; 83 evaluator tests passed with two skips. This is a concrete example where the neighboring case matters more than a generic sanity test.

### Proposed changes and retention checks

Retain: A short three-step plan, grounded schemas and explicit lexical/parity boundaries.

Test: A reproduction must assert the required value, not just no exception. Preserve existing API behavior, bound source views and put reproductions in scratch; compare safe tools with stock tools before retaining the more expensive interface.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
