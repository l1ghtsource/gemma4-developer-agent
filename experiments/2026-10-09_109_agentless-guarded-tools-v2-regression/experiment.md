# 2026-10-09_109_agentless-guarded-tools-v2-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_067_agentless-recovery-v1-kaggle-cv2. One unseeded replicate on 20 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 20 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 20 selected development cases: **3/20 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_108_agentless-control240-regression, 3 tasks gained PASS and 0 lost PASS; net +3. Mean fitted phase1 cost was 251.7 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **inconclusive**. Positive diagnostic difference without control-success losses; pending full external317 and runtime qualification.

## Tool and execution review

Across the complete 20-case diagnostic cohort, 8 traces contain a detected source edit, 17 contain a malformed skill/script dispatch, 4 contain an exact-edit mismatch and 13 contain the stock skill executor message Execution time budget exceeded. These heuristic signals overlap and do not change scored outcomes. See [trace_audit.json](artifacts/trace_audit.json).

Skill deadline refusals are distinct from malformed dispatch and applied semantic regressions. The stock execution behavior was retained; see [the executor clock inspection](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection).
