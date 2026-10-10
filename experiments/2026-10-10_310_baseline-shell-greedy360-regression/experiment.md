# 2026-10-10_310_baseline-shell-greedy360-regression

Hypothesis: Lower root sampling temperature may reduce observed unstable semantic and edit trajectories without changing the repair policy or allocation.

Parent: 2026-10-10_296_baseline-shell-edits360-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: running; research started2026-10-10T05:44:41.963275Z after actual compatibility gates.

The [joint comparison](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#temperature-repeat-and-shell-interaction307310) owns primary pairs, declared cross-policy interaction and retention/cost decision rules. Full results are pending.
