# 2026-10-09_171_openhands-guarded-tools-v2-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-09_113_openhands-guarded-tools-v2-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: reject.

## Matched development result

All 40 registered observations completed. Raw PASS: 4/40; unchanged matched control: 2026-10-09_170_openhands-control240-regression. Gained 3, lost 5, net -2. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **reject**. Regression on matched diagnostic tasks; no promotion. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| edit_contract | 30 |
| invalid_source | 8 |
| no_edit_before_timeout | 21 |
| post_submission_actions | 1 |

Observed failed tool actions include 116 skill dispatch errors, 25 schema errors and 49 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 246.41 seconds. Complete token accounting for every observation: True. The 120-task fit is 8.24 hours; with the declared reserve it is 10.24 hours. This estimate does not certify the production 12-hour limit.

## Lost-success review

- x_BrianPugh__cyclopts-633: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'tool_schema': 1, 'edit_or_skill_error': 2}.

- x_pydata__xarray-10185: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'edit_or_skill_error': 1, 'skill_dispatch': 3, 'tool_schema': 1}.

- x_pyomo__pyomo-3541: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'tool_schema': 4, 'skill_dispatch': 1, 'edit_or_skill_error': 1}.

- x_sktime__skpro-574: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'tool_schema': 1, 'assertion': 1, 'edit_mismatch': 10}.

- x_ucfopen__canvasapi-716: The string fast path is present, but objects with the attribute still bypass allowed-type validation. The invalid-object case fails while 61 checks pass. Observed outcome: timeout; failed action counts: {'edit_or_skill_error': 1, 'edit_mismatch': 2}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_jelmer__dulwich-1568: Continuation parsing is updated consistently for the first and subsequent lines, including newline length. The input-format boundary is checked across its consuming branches.

- x_niconoe__pyinaturalist-643: The file consumer receives a seekable byte buffer rather than an unsupported HTTP stream. Inspect the returned protocol and downstream seek/read operations; most accepted repairs are small conversions at that boundary.

- x_vprusso__toqito-1484_interface: A public seeded real/complex vector generator is created and exported, with the requested shape/rank and dimension error. New-file creation, defaults and exports are useful capabilities to retain.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
