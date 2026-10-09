# 2026-10-09_196_mini-swe-agent-builtin-action-fast-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: planned.

## Completed stock-tool study review

Completed all 40 declared adaptive development observations: 9/40 PASS. Matched control: 2026-10-09_194_mini-swe-agent-control240-regression; gained 3, lost 1, net +2. All original failures/timeouts remain. This is not the full external317 score.

Mean fitted setup-plus-agent cost: 240.8 seconds; complete usage: true. The fitted latency model does not certify four-L4 deployment.

Decision: inconclusive. Complete adaptive cohort positive net count, with retained-case losses and independent model variation; carry to matched 360-second follow-up, not promoted
