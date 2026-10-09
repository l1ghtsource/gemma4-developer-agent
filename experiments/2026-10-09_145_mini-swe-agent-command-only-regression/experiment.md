# 2026-10-09_145_mini-swe-agent-command-only-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **4/40 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_144_mini-swe-agent-control240-regression, 3 tasks gained PASS and 7 lost PASS; net -4. Mean fitted phase1 cost was 254.9 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **reject**. No positive matched diagnostic net improvement.

## Execution review

Observed context errors: 0; verifier test-patch conflicts: 2. These outcomes stay in the denominator. See [the trace audit](artifacts/trace_audit.json). Removing duplicated root issue context prevented the initial DVC overflow in command-only descendants; an unresolved DVC timeout remains an unresolved task.

The stock skill executor retained H200 wall-clock timing while the agent session used fitted L4 time. Earlier guarded-policy comparisons were therefore affected by two clock treatments during batched research serving. These raw outcomes are preserved; new controls and descendants use a registered common clock correction before policy selection. See [the clock evidence](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection) and the [active validation protocol](../../skills/gemma4-developer-agent/validation.md). No real L4 qualification is claimed.

## Lost-success review

All lost PASS cases were manually reviewed in the [retention artifact](artifacts/retention_review.json), with both trace hashes. These observations motivate general behavior changes; they do not establish their causal benefit.

- x_BrianPugh__cyclopts-609: The trace identifies the delimiter/help interception path and a causal fix, then spends the remaining session on alternative App reproducers, including an overridden __call__. No implementation diff survives. Follow-up: Inspect the real public entry point, apply the evidenced fix before alternate mocks, and assert the original argument sequence.

- x_BrianPugh__cyclopts-633: The union duplication is reproduced and get_negatives is located. The agent repeatedly rereads the same block and creates prefix/None examples; no implementation change survives before timeout. Follow-up: Apply the established local fix before exploring unrelated formatting behavior.

- x_graphistry__pygraphistry-1107_interface: The required binder and hook are written, but the binder docstring contains literal escaped triple quotes. Acceptance fails during import with SyntaxError. Full-file reads and inline-edit escaping consume the remaining session. Follow-up: Parse new-module content before writing and use bounded source windows and plain quoted-heredoc edits.

- x_jelmer__dulwich-1699: The patch adds both overrides but leaves GIT_CONFIG_SYSTEM inside the NOSYSTEM guard. Acceptance rejects their simultaneous use. The agent also spends calls guessing the test directory and repairing a mock-return assumption. Follow-up: Check option interactions explicitly through the actual consuming API; one separate successful override does not prove combined-variable behavior. The issue does not spell out this precedence.

- x_kedro-org__kedro-4540: The Python replacement exits zero without asserting an exact match. Only the docstring changes; the working Jupyter branch stays unchanged, so the original visible tests pass without demonstrating the required behavior. Follow-up: Require an observed-SHA or unique exact edit and inspect the resulting implementation diff before accepting test success.

- x_pyomo__pyomo-3541: The patch catches overflow during expression evaluation but leaves residual squaring in the acceptance comparison unprotected. The original task still raises OverflowError at fkp1**2. A wrong scratch filename then consumes another action. Follow-up: Rerun the original numerical input after the change and inspect the complete operation that remains unsafe, rather than proving only a generic try/except example.

- x_ucfopen__canvasapi-716: The agent accepts raw strings but still returns an attribute from an object of the wrong allowed type. Its wrong-object check uses an object without that attribute, so it misses the actual old-behavior boundary. Follow-up: Use the named sibling utility as the type-validation contract and check an invalid type that nevertheless has the requested attribute.

## Gained-success review

The [success artifact](artifacts/gained_success_review.json) records every gained PASS with its trace hash and fitted cost. These are mechanisms to retain in a new matched comparison, not a claim of general superiority.

- x_aeye-lab__pymovements-1408: The patch threads the requested event name through selection, error text and plotting labels while keeping the saccade default. This illustrates consistent option propagation rather than changing only one hard-coded selection.

- x_delgan__loguru-1451: The accepted implementation wraps the actual formatting operation and routes the relevant formatting branches through it. The diagnostic names the missing key, available keys and logger.bind/extra guidance while preserving catch-mode handling.

- x_vprusso__toqito-1484_interface: The patch adds the requested public function and package export with the required seeded real/complex generation, output shape and dimension error. New-file creation and export checks are necessary retention capabilities.
