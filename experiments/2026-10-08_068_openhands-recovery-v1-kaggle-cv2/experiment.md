# 2026-10-08_068_openhands-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_044_openhands-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_060_openhands-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 88 PASS (27.76%), repository macro 27.66%. The previous completed method run 2026-10-08_044_openhands-kaggle-cv2 recorded 52 PASS; the raw difference is +36. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 13 exclusive PASS and misses 16 baseline PASS.

Outcome counts: {'timeout': 187, 'pass': 88, 'fail': 38, 'agent_error': 4}. Provider-usage accounting is incomplete for 2 observations. The recorded 120-task virtual-L4 projection is 8.65 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 2 | 0 |
| edit_contract | 126 | 51 |
| incomplete_cost | 2 | 0 |
| initial_context | 1 | 0 |
| invalid_source | 15 | 7 |
| no_edit_before_timeout | 33 | 0 |
| post_submission_actions | 44 | 56 |
| test_modification | 25 | 3 |
| verification_patch_conflict | 3 | 0 |
| verification_setup_loop | 3 | 3 |

| Evaluator observation | Cases |
|---|---:|
| no_non_scaffold_patch | 43 |
| multiple_failed_tests | 88 |
| one_failed_with_other_passes | 78 |
| pass | 88 |
| syntax | 5 |
| one_failed_without_other_passes | 4 |
| other_test_failure | 5 |
| patch_application | 3 |
| model_context | 1 |
| collection | 2 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 78 | 18 |
| command_error | 156 | 48 |
| edit_mismatch | 140 | 24 |
| edit_or_skill_error | 204 | 64 |
| fixture | 2 | 0 |
| missing_dependency | 26 | 13 |
| search_miss | 173 | 37 |
| skill_dispatch | 24 | 1 |
| syntax | 17 | 10 |
| timeout | 42 | 15 |
| wrong_path | 47 | 19 |

### Budget and termination

Provider-usage accounting is complete in 315/317 cases. Automatic compaction consumed 14.7% of observed output tokens. Successful cases contain 233 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 18/88 |
| 20 | 46/88 |
| 25 | 67/88 |
| 30 | 74/88 |
| 35 | 83/88 |
| 40 | 86/88 |
| 45 | 88/88 |

Only 44/88 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 269/317 cases. Their median observed output before that action was 2391 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

CodeAct's observation-driven implementation can preserve a broader API default while adding the requested behavior. This method is second by raw PASS in the completed cohort, although a single unseeded run does not establish its superiority over close alternatives.

Failure examples reviewed:

- `x_AbsaOSS__generate-release-notes-207`: The certificate-verification patch still failed 14 of 24 evaluator tests involving request/mock expectations. These candidate-dependent failures cannot simply be removed as environment noise.
- `x_All-Hands-AI__openhands-aci-157`: The agent's constructor/reproducer setup and end-range repair did not establish the actual start/end invariant. One boundary remained wrong despite four passing tests.
- `x_Flexget__Flexget-4518`: Test-path edits caused acceptance-patch conflict. Keeping CodeAct shell access requires restoring protected files after execution, not only forbidding direct edit_file calls.

Success examples reviewed:

- `x_aeye-lab__pymovements-1408`: The event_name/default/filtering change preserved unlabeled-line behavior as well as the new event behavior; all 11 evaluator tests passed. OpenCode's patch passed ten but failed the fit_measure=False unlabeled-line case, making this a useful neighboring-behavior comparison.
- `x_more-itertools__more-itertools-1028`: The last() repair distinguished a present but None-valued __reversed__ hook from a callable reversal hook. It retained the deque fallback and passed 544 evaluator tests. This shows why checking attribute presence alone can violate the actual protocol.

### Proposed changes and retention checks

Retain: One causal hypothesis per action, executable observations and default/neighbor preservation.

Test: Reduce elaborate fixture work, use scratch and short verification tails, enforce protected-file restoration through the actual execution path, and terminate after the finished patch.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
