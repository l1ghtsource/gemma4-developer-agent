# 2026-10-09_191_qwen-code-command-workbench-staged-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_070_qwen-code-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: reject.

## Matched development result

All 40 registered observations completed. Raw PASS: 1/40; unchanged matched control: 2026-10-09_190_qwen-code-control240-regression. Gained 1, lost 6, net -5. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **reject**. The staged initialization does not reliably terminate on actual task inputs; no promotion. Preserve raw observations and matched losses. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| config_truncation | 1 |
| invalid_source | 2 |
| no_edit_before_timeout | 8 |
| test_modification | 1 |
| verification_setup_loop | 1 |

Observed failed tool actions include 918 skill dispatch errors, 0 schema errors and 0 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 211.82 seconds. Complete token accounting for every observation: True. The 120-task fit is 7.08 hours; with the declared reserve it is 9.08 hours. This estimate does not certify the production 12-hour limit.

## Initialization-stage failure

Initialization exceeded four model calls on 21/40 tasks; a workspace-capable repair request never appeared on 18/40. The full issue is still delivered to initialization by the SDK even with include_contents: none. The initializer repeatedly invokes nonexistent scripts or passes reproduction commands to the installation script instead of emitting READY. Its tool responses invite subsequent shell work, which conflicts with the stage's intended terminal role. Tiny fixture PASS did not establish termination on actual task inputs. This is a defect of this descendant, not evidence against the upstream method.

The next comparison removes initialization entirely and checks the actual six stock workspace schemas. A future bootstrap variant must also pass the new bounded initialization-action gate and a realistic context probe before research evaluation.

## Lost-success review

- x_BrianPugh__cyclopts-609: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'wrong_path': 1, 'command_error': 3}.

- x_BrianPugh__cyclopts-633: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

- x_delgan__loguru-1451: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 56}.

- x_kedro-org__kedro-4540: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

- x_sktime__skpro-574: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

- x_terrapower__armi-2102: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_niconoe__pyinaturalist-643: The file consumer receives a seekable byte buffer rather than an unsupported HTTP stream. Inspect the returned protocol and downstream seek/read operations; most accepted repairs are small conversions at that boundary.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
