# 2026-10-09_082_agentless-efficient-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_067_agentless-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **5/40 PASS**. This is a diagnostic cohort, not the external317 score. Against `2026-10-09_081_agentless-control240-regression`, 5 tasks gained PASS and 3 lost PASS; net +2. Mean fitted phase1 cost was 240.9 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves task IDs, all failures, repository macro difference and the descriptive cluster-bootstrap interval. Model RNG is not paired and this cohort is adaptively selected.

Decision: **inconclusive**. Positive net diagnostic difference, but success losses and unseeded variation require trace review and retention checks before full comparison.

## Behavior retention review

The paired artifact includes all 8 gain/loss trace reviews. The observed losses include unresolved repairs, semantic regressions or test-patch conflicts; a positive net difference alone does not qualify the package. Preserve the previous solver and test the separately registered retained-workflow, protected-tool and command-only descendants.

- x_BrianPugh__cyclopts-609 (gained): The candidate applies an implementation patch and passes the fixed verifier; the control has no applied implementation fix. This observation does not isolate policy changes from unseeded model variation.
- x_BrianPugh__cyclopts-633 (gained): The candidate applies an implementation patch and passes the fixed verifier; the control has no applied implementation fix. This observation does not isolate policy changes from unseeded model variation.
- x_delgan__loguru-1451 (gained): The candidate applies an implementation patch and passes the fixed verifier; the control has a non-passing patch. This observation does not isolate policy changes from unseeded model variation.
- x_graphistry__pygraphistry-1107_interface (gained): The candidate applies an implementation patch and passes the fixed verifier; the control has a non-passing patch. This observation does not isolate policy changes from unseeded model variation.
- x_holoviz__param-1073 (gained): The candidate applies an implementation patch and passes the fixed verifier; the control has a non-passing patch. This observation does not isolate policy changes from unseeded model variation.
- x_jelmer__dulwich-1568 (lost): The candidate exhausts its budget without an implementation patch; temporary reproduction files are not counted as a repaired implementation.
- x_kedro-org__kedro-4540 (lost): The candidate changes a repository test, and verification cannot apply test_patch. The original failure stays in the denominator; no counterfactual PASS is assumed for the implementation patch.
- x_niconoe__pyinaturalist-643 (lost): The candidate changes a repository test, and verification cannot apply test_patch. The original failure stays in the denominator; no counterfactual PASS is assumed for the implementation patch.
