# 2026-10-09_179_mini-swe-agent-command-workbench-staged-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Decision: reject.

## Matched development result

All 40 registered observations completed. Raw PASS: 1/40; unchanged matched control: 2026-10-09_178_mini-swe-agent-control240-regression. Gained 1, lost 4, net -3. The tool/runtime/turn budget, ordered task IDs and common virtual skill-executor clock match. Model RNG is unseeded and not paired.

Decision: **reject**. The staged initialization does not reliably terminate on actual task inputs; no promotion. Preserve raw observations and matched losses. These adaptive diagnostic tasks do not give an external317 score or an unbiased estimate of generalization.

| Trace signal | Cases |
|---|---:|
| config_truncation | 1 |
| invalid_source | 2 |
| no_edit_before_timeout | 9 |

Observed failed tool actions include 966 skill dispatch errors, 0 schema errors and 0 edit mismatches. These action counts are not separate task failures. Source/scratch syntax signals are observational; inspect surviving patches before attributing them to invalid final source.

Fitted mean setup-inclusive phase-one cost: 211.55 seconds. Complete token accounting for every observation: True. The 120-task fit is 7.08 hours; with the declared reserve it is 9.08 hours. This estimate does not certify the production 12-hour limit.

## Initialization-stage failure

Initialization exceeded four model calls on 21/40 tasks; a workspace-capable repair request never appeared on 20/40. The full issue is still delivered to initialization by the SDK even with include_contents: none. The initializer repeatedly invokes nonexistent scripts or passes reproduction commands to the installation script instead of emitting READY. Its tool responses invite subsequent shell work, which conflicts with the stage's intended terminal role. Tiny fixture PASS did not establish termination on actual task inputs. This is a defect of this descendant, not evidence against the upstream method.

The next comparison removes initialization entirely and checks the actual six stock workspace schemas. A future bootstrap variant must also pass the new bounded initialization-action gate and a realistic context probe before research evaluation.

## Lost-success review

- x_astanin__python-tabulate-362: No implementation patch survives. The trace spends the available budget on source exploration, reproducer construction or correction of failed skill/schema calls. Observed outcome: timeout; failed action counts: {'command_error': 3}.

- x_jelmer__dulwich-1699: The individual configuration overrides work, but GIT_CONFIG_SYSTEM is placed inside the GIT_CONFIG_NOSYSTEM guard. The acceptance check requires the explicit override to take precedence. The issue does not specify this combined-variable precedence, so the loss is not evidence of tool failure and must not be encoded as a task-specific solver rule. Observed outcome: fail; failed action counts: {'command_error': 2}.

- x_spack__spack-51723: The initializer never hands off to repair. It repeats installation or attempts task work through nonexistent scripts, and no implementation patch survives. Observed outcome: fail; failed action counts: {'skill_dispatch': 58}.

- x_ucfopen__canvasapi-716: The string branch and exception construction are repaired, but allowed object types are still checked only after attribute lookup fails. The neighboring invalid-type case remains wrong. Observed outcome: fail; failed action counts: {'command_error': 1, 'wrong_path': 1, 'syntax': 1}.

These reviews distinguish observed mechanism failures from inferred causes. The evaluator outcomes remain unchanged; an independent rollout may differ. Raw patches, action sequences and trace/result SHA values are retained in artifacts/retention_review.json on the research host.

## Gained-success review

- x_niconoe__pyinaturalist-643: The file consumer receives a seekable byte buffer rather than an unsupported HTTP stream. Inspect the returned protocol and downstream seek/read operations; most accepted repairs are small conversions at that boundary. This particular repair catches an unsupported seek and converts the stream at the file-size consumer.

Single-task successes reveal useful behavior, not an intrinsic ranking of architectures. Lost successes and complete matched outcomes control promotion; no oracle selection of successful patches is claimed.
