# 2026-10-09_147_live-swe-agent-command-only-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_065_live-swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **5/40 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_146_live-swe-agent-control240-regression, 3 tasks gained PASS and 4 lost PASS; net -1. Mean fitted phase1 cost was 244.0 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **reject**. No positive matched diagnostic net improvement.

## Execution review

Observed context errors: 0; verifier test-patch conflicts: 2. These outcomes stay in the denominator. See [the trace audit](artifacts/trace_audit.json). Removing duplicated root issue context prevented the initial DVC overflow in command-only descendants; an unresolved DVC timeout remains an unresolved task.

The stock skill executor retained H200 wall-clock timing while the agent session used fitted L4 time. Earlier guarded-policy comparisons were therefore affected by two clock treatments during batched research serving. These raw outcomes are preserved; new controls and descendants use a registered common clock correction before policy selection. See [the clock evidence](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection) and the [active validation protocol](../../skills/gemma4-developer-agent/validation.md). No real L4 qualification is claimed.

## Lost-success review

All lost PASS cases were manually reviewed in the [retention artifact](artifacts/retention_review.json), with both trace hashes. These observations motivate general behavior changes; they do not establish their causal benefit.

- x_delgan__loguru-1451: An unquoted heredoc expands backticked logger.bind and extra references as shell commands. The source is mutated with missing diagnostic text; retrying the quoted old block then finds no match. The final patch lacks the required logger.bind guidance. Follow-up: Use a quoted source heredoc and an atomic syntax-checked edit; inspect and correct the already changed block rather than retrying an obsolete old block.

- x_jelmer__dulwich-1568: The agent spends its session repairing byte-string/heredoc escaping and rereading continuation logic. No implementation diff remains; acceptance still fails the trailing-backslash inputs. Follow-up: Keep source/byte content in a quoted heredoc and apply the established continuation fix before elaborate reproducer variations.

- x_jelmer__dulwich-1699: Both override options are added but the custom system path remains inside the NOSYSTEM guard. Separate mock checks pass, while acceptance fails the simultaneous-option precedence case. The agent also submits twice after noticing scaffold files. Follow-up: Check the combined configuration branch and terminate after a successful submission. The issue does not spell out this precedence.

- x_terrapower__armi-2102: The agent locates the list-versus-string assignment but explores settings exports and repeats the same source reads while preparing a mock. No implementation change survives. Follow-up: Inspect the setting definition and consuming assignment, then fix it before building a complete mocked case.

## Gained-success review

The [success artifact](artifacts/gained_success_review.json) records every gained PASS with its trace hash and fitted cost. These are mechanisms to retain in a new matched comparison, not a claim of general superiority.

- x_holoviz__param-1073: The patch uses an omitted-value marker to distinguish an explicitly supplied deprecated keyword from its default, emits the repository warning and retains the old value behavior. Default and explicit-argument cases are distinct.

- x_niconoe__pyinaturalist-643: The change materializes the HTTP payload in an in-memory file object rather than exposing the raw response stream. The accepted patch is small and follows the consuming file protocol.

- x_ucfopen__canvasapi-716: The patch accepts strings directly, checks the allowed object type before attribute access and retains the exception path. This covers both the new input and an old invalid-object boundary.
