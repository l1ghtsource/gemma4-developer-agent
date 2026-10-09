# 2026-10-09_160_agentless-retained-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_067_agentless-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **3/40 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_150_agentless-control240-regression, 3 tasks gained PASS and 1 lost PASS; net +2. Mean fitted phase1 cost was 249.2 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **inconclusive**. Positive diagnostic net difference with successful-case losses; retention review required.

## Execution review

Observed context errors: 0; verifier test-patch conflicts: 1. These outcomes stay in the denominator. See [the trace audit](artifacts/trace_audit.json). Removing duplicated root issue context prevented the initial DVC overflow in command-only descendants; an unresolved DVC timeout remains an unresolved task.

The stock skill executor retained H200 wall-clock timing while the agent session used fitted L4 time. Earlier guarded-policy comparisons were therefore affected by two clock treatments during batched research serving. These raw outcomes are preserved; new controls and descendants use a registered common clock correction before policy selection. See [the clock evidence](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection) and the [active validation protocol](../../skills/gemma4-developer-agent/validation.md). No real L4 qualification is claimed.

## Lost-success review

All lost PASS cases were manually reviewed in the [retention artifact](artifacts/retention_review.json), with both trace hashes. These observations motivate general behavior changes; they do not establish their causal benefit.

- x_delgan__loguru-1451: The agent repeats failing Python try/except one-liners and explores error-interceptor ownership after the format_map cause is visible. No implementation fix survives. Follow-up: Use the located implementation block and one short public catch-mode check; do not spend the whole repair stage on generic Python experiments.

## Gained-success review

The [success artifact](artifacts/gained_success_review.json) records every gained PASS with its trace hash and fitted cost. These are mechanisms to retain in a new matched comparison, not a claim of general superiority.

- x_jelmer__dulwich-1699: The accepted override implementation handles both new paths and puts the explicit system override before the NOSYSTEM fallback branch. It covers the simultaneous-variable acceptance case omitted by several failed descendants.

- x_niconoe__pyinaturalist-643: The change materializes the HTTP payload in an in-memory file object rather than exposing the raw response stream. The accepted patch is small and follows the consuming file protocol.

- x_terrapower__armi-2102: The patch preserves a list-valued setting when only one file is present rather than inferring its type from file count. The setting definition/current value is used as evidence for the return type.
