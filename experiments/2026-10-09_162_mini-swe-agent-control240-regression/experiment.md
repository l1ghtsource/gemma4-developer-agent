# 2026-10-09_162_mini-swe-agent-control240-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-09_072_mini-swe-agent-control240-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: baseline.

## Matched development result

All 40 registered observations completed. Raw PASS: 6/40; unchanged matched control: 2026-10-09_162_mini-swe-agent-control240-regression. Gained 0, lost 0, net +0. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **baseline**. Contemporaneous unchanged 240-second control. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| config_truncation | 1 |
| edit_contract | 16 |
| incomplete_cost | 1 |
| initial_context | 1 |
| invalid_source | 7 |
| no_edit_before_timeout | 4 |
| post_submission_actions | 6 |
| test_modification | 7 |
| verification_patch_conflict | 2 |
| verification_setup_loop | 2 |

Observed failed tool actions include 1 skill dispatch errors, 14 schema errors and 10 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 241.50 seconds. Complete token accounting for every observation: False. The 120-task fit is 8.07 hours; with the declared reserve it is 10.07 hours. This estimate does not certify the production 12-hour limit.
