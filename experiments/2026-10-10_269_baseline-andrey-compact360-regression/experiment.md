# 2026-10-10_269_baseline-andrey-compact360-regression

Hypothesis: Smaller root output and thinking allowances leave more prompt room and reduce overshooting-call cost without changing the repair workflow.

Parent: 2026-10-09_242_baseline-andrey-w4-nvg240-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Completed comparison

All 40 planned outcomes completed: **12/40 PASS**. Compared with 2026-10-10_268_baseline-control360-regression: 1 gains and 3 losses. Decision: reject. Quality regression with three retained-case losses; not promoted.

Complete usage; mean fitted phase1 cost 237.4 seconds. The cohort fits the proxy reserve rule; full317 and real L4 runtime remain unverified. The [boundary/generation review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#boundary-and-generation-comparison-268271) owns shared analysis, the compaction tail risk and follow-up.
