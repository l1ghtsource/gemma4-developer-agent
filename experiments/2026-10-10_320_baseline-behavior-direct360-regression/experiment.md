# 2026-10-10_320_baseline-behavior-direct360-regression

Hypothesis: Inline true-result verification without new scratch files or fixtures may retain behavioral corrections while reducing probe setup, misleading success and cleanup loops; a separate matched inline arm isolates explicit edit-before-reproduction precedence.

Parent: 2026-10-10_318_baseline-behavior-direct360-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: completed;all40 planned outcomes retained.

Result: 12/40 PASS (30.0%) on the adaptive failure/retention cohort.Decision: reject_cost_unknown;12/40;5 gains3 losses;one unknown model usage;no promotion.

The [joint review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-check-route319322) owns repairs,retention and cost.This is not a complete external317 score or real L4 qualification.
