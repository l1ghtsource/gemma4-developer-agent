# 2026-10-09_155_opencode-command-only-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_069_opencode-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **2/40 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_154_opencode-control240-regression, 2 tasks gained PASS and 2 lost PASS; net +0. Mean fitted phase1 cost was 249.3 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **reject**. No positive matched diagnostic net improvement.

## Execution review

Observed context errors: 0; verifier test-patch conflicts: 1. These outcomes stay in the denominator. See [the trace audit](artifacts/trace_audit.json). Removing duplicated root issue context prevented the initial DVC overflow in command-only descendants; an unresolved DVC timeout remains an unresolved task.

The stock skill executor retained H200 wall-clock timing while the agent session used fitted L4 time. Earlier guarded-policy comparisons were therefore affected by two clock treatments during batched research serving. These raw outcomes are preserved; new controls and descendants use a registered common clock correction before policy selection. See [the clock evidence](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection) and the [active validation protocol](../../skills/gemma4-developer-agent/validation.md). No real L4 qualification is claimed.

## Lost-success review

All lost PASS cases were manually reviewed in the [retention artifact](artifacts/retention_review.json), with both trace hashes. These observations motivate general behavior changes; they do not establish their causal benefit.

- x_kedro-org__kedro-4540: The multiline-cell join is written with literal newlines inside a quoted string. Acceptance fails during import with unterminated string literal. A previously generated AST transform does not become the actual applied safe edit. Follow-up: Perform syntax validation on the exact bytes that will be written, using a quoted source heredoc.

- x_terrapower__armi-2102: The agent finds the assignment defect but spends the rest of the session correcting ARMI configuration, imports and a read-only inputDirectory setter in its mock. No implementation change survives. Follow-up: Read the real setting declaration and fix the assignment before constructing a complete reactor fixture.

## Gained-success review

The [success artifact](artifacts/gained_success_review.json) records every gained PASS with its trace hash and fitted cost. These are mechanisms to retain in a new matched comparison, not a claim of general superiority.

- x_sqlfluff__sqlfluff-7622: Only a quote-style configuration metadata entry is added in this accepted patch. The measured PASS does not by itself establish that this agent implemented an entire multi-file quote-generation feature; inspect which behavior already exists and what the evaluator covers.

- x_ucfopen__canvasapi-716: The patch accepts strings directly, checks the allowed object type before attribute access and retains the exception path. This covers both the new input and an old invalid-object boundary.
