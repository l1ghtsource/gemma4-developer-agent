# 2026-10-09_173_opencode-guarded-tools-v2-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-09_117_opencode-guarded-tools-v2-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: reject.

## Matched development result

All 40 registered observations completed. Raw PASS: 4/40; unchanged matched control: 2026-10-09_172_opencode-control240-regression. Gained 2, lost 3, net -1. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **reject**. Regression on matched diagnostic tasks; no promotion. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| edit_contract | 29 |
| invalid_source | 9 |
| no_edit_before_timeout | 20 |

Observed failed tool actions include 152 skill dispatch errors, 47 schema errors and 56 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 246.68 seconds. Complete token accounting for every observation: True. The 120-task fit is 8.25 hours; with the declared reserve it is 10.25 hours. This estimate does not certify the production 12-hour limit.

## Lost-success review

- x_aeye-lab__pymovements-1408: Documentation lines are inserted into the function signature, leaving SyntaxError in the submitted source. Arbitrary shell execution bypassed the exact-edit helper's syntax protection; a guarded edit tool does not make all workspace actions safe. Observed outcome: timeout; failed action counts: {'edit_mismatch': 9, 'skill_dispatch': 7, 'syntax': 2}.

- x_kedro-org__kedro-4540: The combined-cell change unconditionally uses is_jupyter=False. The notebook case fails while other checks pass; the caller convention must be retained. Observed outcome: fail; failed action counts: {'tool_schema': 1}.

- x_terrapower__armi-2102: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'skill_dispatch': 5, 'assertion': 2}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_MahjongRepository__mahjong-62: The removal transition clears the bit instead of setting it. Inspecting the inverse state transition produces a small causal fix.

- x_vprusso__toqito-1484_interface: A public seeded real/complex vector generator is created and exported, with the requested shape/rank and dimension error. New-file creation, defaults and exports are useful capabilities to retain.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
