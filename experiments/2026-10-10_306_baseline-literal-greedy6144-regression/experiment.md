# 2026-10-10_306_baseline-literal-greedy6144-regression

Hypothesis: Lower root sampling temperature may reduce observed unstable semantic and edit trajectories without changing the repair policy or allocation.

Parent: 2026-10-10_302_baseline-literal-headroom6144-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: completed; all40 planned outcomes retained.

Result: 10/40 PASS (25.0%) on the adaptive failure/retention cohort. Decision: inconclusive; 10/40;within-policy net+2;below baseline;incomplete usage.

The [joint temperature review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#temperature-comparison303306) owns all44 changed comparison pairs,57 distinct sides, successful retention and complete-cost qualifications. This is not a complete external317 score or actual L4 deployment certification.
