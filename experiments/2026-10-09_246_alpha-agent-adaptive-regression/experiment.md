# 2026-10-09_246_alpha-agent-adaptive-regression

Hypothesis: A compact complete-repair loop combining observed useful behavior can retain successful fixes and reduce time spent on schema/setup/termination errors.

Parent: 2026-10-08_071_baseline-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Result: 12/40 PASS with every registered outcome retained. Against common control 249 (11/40), gained 4 and lost 3. Mean fitted phase1 cost: 290.1 seconds; complete usage: true. Decision: inconclusive. This selected development cohort is not an external317 score. See the [cross-method review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#first-alpha-comparison-243253) for matched cases, component comparisons, unknown usage and next hypotheses.
