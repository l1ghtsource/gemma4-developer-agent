# 2026-10-10_331_baseline-control360-cv2

Hypothesis: Contemporary unchanged-sampling Andrey reference at the matched360-second allocation; compare complete single-loop and explicit-stage systems.

Parent: 2026-10-10_319_baseline-control360-regression. One unseeded replicate on 317 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: full_comparison, 317 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. All317 exact external_dev tasks are compared in source order; this is adaptive development, not an independent holdout.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Completed comparison: 106/317 PASS; decision baseline. Contemporary complete quality reference; missing usage prevents runtime/deployment qualification.

The [completed systems review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-full-systems331338) owns matched changes, mechanisms, cost and subsequent hypotheses.
