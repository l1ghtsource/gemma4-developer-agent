# 2026-10-09_202_swe-agent-builtin-action-fast-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_066_swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: planned.

## Completed stock-tool study review

Completed all 40 declared adaptive development observations: 8/40 PASS. Matched control: 2026-10-09_200_swe-agent-control240-regression; gained 4, lost 3, net +1. All original failures/timeouts remain. This is not the full external317 score.

Mean fitted setup-plus-agent cost: 246.3 seconds; complete usage: true. The fitted latency model does not certify four-L4 deployment.

Decision: reject. Builder removed the original SWE-agent workflow paragraph while removing unavailable skill instructions; preserve the measured generic-policy outcomes but reject this method-preserving interpretation. Corrected workflow is in the subsequent complete-repair packages.
