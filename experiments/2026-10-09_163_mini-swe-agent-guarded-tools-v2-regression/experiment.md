# 2026-10-09_163_mini-swe-agent-guarded-tools-v2-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-09_097_mini-swe-agent-guarded-tools-v2-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: reject.

## Matched development result

All 40 registered observations completed. Raw PASS: 1/40; unchanged matched control: 2026-10-09_162_mini-swe-agent-control240-regression. Gained 1, lost 6, net -5. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **reject**. Regression on matched diagnostic tasks; no promotion. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| edit_contract | 31 |
| invalid_source | 5 |
| no_edit_before_timeout | 19 |
| verification_setup_loop | 1 |

Observed failed tool actions include 166 skill dispatch errors, 95 schema errors and 69 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 249.69 seconds. Complete token accounting for every observation: True. The 120-task fit is 8.35 hours; with the declared reserve it is 10.35 hours. This estimate does not certify the production 12-hour limit.

## Lost-success review

- x_astanin__python-tabulate-362: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'tool_schema': 1, 'edit_or_skill_error': 1, 'skill_dispatch': 1}.

- x_delgan__loguru-1451: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'tool_schema': 1, 'syntax': 1, 'edit_mismatch': 4}.

- x_holoviz__param-1073: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'skill_dispatch': 4, 'assertion': 1}.

- x_kedro-org__kedro-4540: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'skill_dispatch': 2, 'edit_mismatch': 7}.

- x_macbre__sql-metadata-625_interface: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'skill_dispatch': 14, 'wrong_path': 1}.

- x_ucfopen__canvasapi-716: String acceptance is added, but an object with the requested attribute bypasses the allowed-type check. The changed spelling of an unrelated error does not repair that neighboring case. Observed outcome: timeout; failed action counts: {'edit_mismatch': 2, 'skill_dispatch': 2}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_niconoe__pyinaturalist-643: The file consumer receives a seekable byte buffer rather than an unsupported HTTP stream. Inspect the returned protocol and downstream seek/read operations; most accepted repairs are small conversions at that boundary.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
