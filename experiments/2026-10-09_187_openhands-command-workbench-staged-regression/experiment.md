# 2026-10-09_187_openhands-command-workbench-staged-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_068_openhands-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: reject.

## Matched development result

All 40 registered observations completed. Raw PASS: 2/40; unchanged matched control: 2026-10-09_186_openhands-control240-regression. Gained 2, lost 5, net -3. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **reject**. The staged initialization does not reliably terminate on actual task inputs; no promotion. Preserve raw observations and matched losses. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| config_truncation | 1 |
| edit_contract | 2 |
| invalid_source | 1 |
| no_edit_before_timeout | 10 |

Observed failed tool actions include 828 skill dispatch errors, 0 schema errors and 0 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 212.92 seconds. Complete token accounting for every observation: True. The 120-task fit is 7.12 hours; with the declared reserve it is 9.12 hours. This estimate does not certify the production 12-hour limit.

## Initialization-stage failure

Initialization exceeded four model calls on 21/40 tasks; a workspace-capable repair request never appeared on 18/40. The full issue is still delivered to initialization by the SDK even with include_contents: none. The initializer repeatedly invokes nonexistent scripts or passes reproduction commands to the installation script instead of emitting READY. Its tool responses invite subsequent shell work, which conflicts with the stage's intended terminal role. Tiny fixture PASS did not establish termination on actual task inputs. This is a defect of this descendant, not evidence against the upstream method.

The next comparison removes initialization entirely and checks the actual six stock workspace schemas. A future bootstrap variant must also pass the new bounded initialization-action gate and a realistic context probe before research evaluation.

## Lost-success review

- x_BrianPugh__cyclopts-609: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: timeout; failed action counts: {}.

- x_astanin__python-tabulate-362: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'command_error': 5}.

- x_delgan__loguru-1451: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

- x_graphistry__pygraphistry-1107_interface: The binder module and imports exist, but four compilation-entry integration checks fail. Implementing the new class without wiring its users does not satisfy the public API path. Observed outcome: timeout; failed action counts: {'wrong_path': 1, 'command_error': 1}.

- x_sktime__skpro-574: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_jelmer__dulwich-1699: The explicit system override is checked before the no-system fallback guard. Combined-option precedence passes, but the issue does not establish that precedence by itself; this example must not become a task-specific prompt rule.

- x_niconoe__pyinaturalist-643: The file consumer receives a seekable byte buffer rather than an unsupported HTTP stream. Inspect the returned protocol and downstream seek/read operations; most accepted repairs are small conversions at that boundary.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
