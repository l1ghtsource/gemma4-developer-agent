# 2026-10-08_067_agentless-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_043_agentless-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_059_agentless-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 70 PASS (22.08%), repository macro 20.79%. The previous completed method run 2026-10-08_043_agentless-kaggle-cv2 recorded 16 PASS; the raw difference is +54. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 10 exclusive PASS and misses 31 baseline PASS.

Outcome counts: {'timeout': 226, 'fail': 17, 'pass': 70, 'agent_error': 4}. Provider-usage accounting is incomplete for 3 observations. The recorded 120-task virtual-L4 projection is 8.97 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.

## Development trace audit

All 317 observations were audited against the original result, tool trace, HTTP requests/responses, model clock and extracted patch. The [audit artifact](artifacts/trace_audit.json) records per-case signals, source hashes and reviewed examples. Signals overlap and describe observations; they are not independent causal failure labels. Original results and denominators are unchanged.

### Error census

| Observed signal | Non-PASS cases | PASS cases |
|---|---:|---:|
| config_truncation | 1 | 0 |
| edit_contract | 101 | 28 |
| incomplete_cost | 1 | 2 |
| invalid_source | 15 | 7 |
| no_edit_before_timeout | 47 | 0 |
| post_submission_actions | 23 | 36 |
| test_modification | 36 | 8 |
| verification_patch_conflict | 4 | 0 |
| verification_setup_loop | 5 | 0 |

| Evaluator observation | Cases |
|---|---:|
| no_non_scaffold_patch | 53 |
| multiple_failed_tests | 86 |
| one_failed_with_other_passes | 92 |
| pass | 70 |
| syntax | 5 |
| other_test_failure | 3 |
| patch_application | 4 |
| one_failed_without_other_passes | 2 |
| collection | 2 |

Evaluator groups use patch/application/collection precedence and include every observation. One failed test with other passes does not establish near completion: the failed test may cover a broad required behavior. Detailed failed nodes are diagnostic evidence, never solver input.

A test/config path in a raw diff can be pre-existing verifier scaffold. Test modifications and destructive project-configuration changes were checked against actions before being interpreted. Search misses are recorded separately from tool failures. Fixture/import errors are not automatically missing dependencies: invented APIs and candidate configuration changes can cause them.

| Tool-error observation | Non-PASS events | PASS events |
|---|---:|---:|
| assertion | 28 | 8 |
| collection | 1 | 0 |
| command_error | 223 | 50 |
| edit_mismatch | 46 | 16 |
| edit_or_skill_error | 170 | 38 |
| fixture | 1 | 0 |
| missing_dependency | 24 | 4 |
| search_miss | 155 | 36 |
| skill_dispatch | 23 | 1 |
| syntax | 18 | 9 |
| timeout | 63 | 5 |
| wrong_path | 42 | 8 |

### Budget and termination

Provider-usage accounting is complete in 314/317 cases. Automatic compaction consumed 11.7% of observed output tokens. Successful cases contain 142 actions after the first submit_patch. get_status and submit_patch may be exempt from counted-tool limits, but their repeated model calls still consume time.

| Counted-tool cutoff | Existing PASS at or below cutoff |
|---|---:|
| 15 | 17/70 |
| 20 | 36/70 |
| 25 | 53/70 |
| 30 | 58/70 |
| 35 | 65/70 |
| 40 | 67/70 |
| 45 | 70/70 |

Only 29/70 successful observations recorded agent completion within 240 virtual seconds. This is not a counterfactual score at 240 seconds: an earlier correct diff can survive timeout, while a delayed required edit may be lost. Therefore the 240-second control is actually rerun rather than inferred by truncating old completion times.

A source-edit action could be attributed to an actual patched filename in 263/317 cases. Their median observed output before that action was 2040 tokens. Scratch edits and indirect shell writes make this a partial navigation diagnostic, not an exact responsible-code latency measurement.

### Functional failures and successful repairs

The repaired staged agent improved substantially over its older infrastructure-affected run, but remains the weakest of this completed eight-method cohort. Its useful capability is explicit localization plus coherent changes to a configuration API and its consuming implementation.

Failure examples reviewed:

- `x_All-Hands-AI__openhands-aci-157`: The stage-local repair did not preserve the full editor range contract. Planning a file/function did not ensure a correct neighboring-case assertion.
- `x_agronholm__sqlacodegen-391`: The new CLI behavior and initialization options were not checked against the existing public parsing/default contract; two CLI tests failed. A separate localization report can consume budget without resolving that contract.
- `x_AbsaOSS__generate-release-notes-207`: Changes to test/mocking paths prevented acceptance-patch application. Test cleanup must be enforced independently of the model's repair stage.

Success examples reviewed:

- `x_sqlfluff__sqlfluff-7622`: The quote-configuration repair covered configuration metadata, rule behavior and the associated style handling; 33 evaluator tests passed. This is its exclusive success in the comparison and a multi-file retention control.
- `x_delgan__loguru-1451`: The evaluator accepted the source diff, but an official-compaction request was unreturned when the H200 guard canceled the session. Preserve the raw PASS while marking cost incomplete; it cannot qualify a deployment budget.

### Proposed changes and retention checks

Retain: Explicit file:function:cause localization and coherent multi-file edits when the contract requires them.

Test: Compare fused localization/repair against the exact staged control under 240 seconds. Avoid separate issue paraphrasing, keep the verification obligation concrete, and separate submission from repair only after its own compatibility and retention tests.

The first matched development study compares control240, a compact policy with stock tools, and a guarded skill implementation. All use 240-second/40-tool/60-turn budgets; new policies cap agent output at 2048 tokens and thinking at 512. Guarded commands are capped at 30 seconds inside the package. The cohort has 40 explicitly registered development tasks: observed error mechanisms plus method-specific success controls. These scores are adaptive diagnostic evidence, not complete external317 scores. No task IDs, evaluator failures or reference fixes are inserted into solver prompts. A separate repair/finisher architecture requires its own synthetic execution gate and newly registered study.

Keep a revision only after it improves its targeted error behavior without unexplained loss of successful controls, then compare the exact frozen package on external317. A weak revision is retained as rejected evidence and its predecessor remains available. The all-method union of 123 successful IDs is an oracle diagnostic, not an achieved alpha-agent score. Real L4 timing, production parser parity and the private eval_config loader remain separate deployment qualifications; fitted timing alone cannot certify a 12-hour submission.
