# 2026-10-09_265_qwen-code-complete-import360-regression

Hypothesis: The complete-repair policy with its measured useful verification route retains successes on the expanded forty-task cohort under a matched 360-second allocation.

Parent: 2026-10-09_237_qwen-code-complete-import-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Completed comparison

All 40 planned outcomes completed: **12/40 PASS**. Against 2026-10-09_264_qwen-code-control360-regression: 5 gains and 3 losses. Decision: inconclusive. Small unseeded positive count with retained-case losses; repeat unchanged package, not promoted.

Mean fitted phase1 cost: 264.0 seconds; complete usage: no. Unknown costs remain unqualified. H200 estimates do not certify L4 deployment. The [retention review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#retention-screening-254267) owns the shared failure/success analysis and next comparisons.
