# 2026-10-09_165_live-swe-agent-guarded-tools-v2-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-09_101_live-swe-agent-guarded-tools-v2-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: inconclusive.

## Matched development result

All 40 registered observations completed. Raw PASS: 5/40; unchanged matched control: 2026-10-09_164_live-swe-agent-control240-regression. Gained 3, lost 3, net +0. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **inconclusive**. Diagnostic comparison does not establish retained improvement or full external317 gains. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| edit_contract | 31 |
| invalid_source | 5 |
| no_edit_before_timeout | 17 |
| verification_setup_loop | 1 |

Observed failed tool actions include 116 skill dispatch errors, 83 schema errors and 73 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 248.89 seconds. Complete token accounting for every observation: True. The 120-task fit is 8.32 hours; with the declared reserve it is 10.32 hours. This estimate does not certify the production 12-hour limit.

## Lost-success review

- x_BrianPugh__cyclopts-633: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'edit_or_skill_error': 1, 'skill_dispatch': 3, 'tool_schema': 1}.

- x_graphistry__pygraphistry-1107_interface: Only the binder Protocol/type alias is added. Its call sites and compilation hooks are absent, and all seven required checks fail. A public interface declaration alone is insufficient. Observed outcome: timeout; failed action counts: {'skill_dispatch': 7}.

- x_jelmer__dulwich-1699: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'edit_mismatch': 6, 'skill_dispatch': 2, 'syntax': 1}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_astanin__python-tabulate-362: The wrapping path uses str(cell) rather than reconstructing the inferred Python type. Repairing the actual consumer handles the reported mixed/boolean cell case.

- x_kedro-org__kedro-4540: Cell assembly and its insertion helper are changed together. The accepted patch changes both the caller and implementation instead of merely broadening the environment condition.

- x_vprusso__toqito-1484_interface: A public seeded real/complex vector generator is created and exported, with the requested shape/rank and dimension error. New-file creation, defaults and exports are useful capabilities to retain.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
