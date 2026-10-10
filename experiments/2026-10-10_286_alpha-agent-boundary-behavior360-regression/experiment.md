# 2026-10-10_286_alpha-agent-boundary-behavior360-regression

Hypothesis: One bounded behavioral check can catch contract/default/neighbor regressions that survive import-only verification without adding a separate stage.

Parent: 2026-10-10_280_alpha-agent-boundaries360-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Completed comparison

Completed all40 selected external development observations. The [comparison review](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#boundary-behavior-comparison-284286) owns the paired outcomes, source/action review, full usage and decision. This cohort is not the complete external317 score. Frozen solver inputs are unchanged; complete raw evidence remains on stage-h200-node2.
