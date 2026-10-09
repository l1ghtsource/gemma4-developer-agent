# 2026-10-09_219_mini-swe-agent-complete-import-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 20 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 20 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Completed complete-repair study review

Completed all 20 declared adaptive external_dev observations: 7/20 PASS. Matched control: 2026-10-09_218_mini-swe-agent-control240-regression; gained 3, lost 1, net +2. All timeouts, errors and failed patches remain in the denominator. This is not a complete external317 score.

Repository-cluster bootstrap 95% interval for task-rate difference: [-0.100, 0.273], conditional on the adaptive cohort and unpaired model RNG. It does not correct candidate selection or establish unseen-repository generalization.

Mean fitted setup-plus-agent cost: 228.8 seconds; complete usage: true. Full overshooting calls are retained. Fitted H200 timing does not certify four-L4 deployment or the global reserve.

Decision: inconclusive. Positive adaptive diagnostic count; repeated or expanded matched screening is required, including all retained-case losses; not promoted.

Mechanism review: [cross-method results](../2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#complete-repair-comparison-218242). Full execution evidence remains in this experiment on stage-h200-node2; technical case audits are in .runtime/diagnostics/alpha-search/20261010.
