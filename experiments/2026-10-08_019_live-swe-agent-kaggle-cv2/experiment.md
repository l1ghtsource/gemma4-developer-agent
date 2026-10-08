# 2026-10-08_019_live-swe-agent-kaggle-cv2

Hypothesis: Measure the declared Kaggle port of live-swe-agent on exact external317 with shared batched Gemma inference.

Parent: 2026-10-07_009_live-swe-agent-context-v1-native. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets are explicitly null. Official command/output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped, so null-budget handling there requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: aborted/inconclusive. The seven-method campaign started at 2026-10-08T08:33:24Z. Progress is reported in metrics.json; full quality metrics require all 317 tasks.

Stopped on 2026-10-08 after real tasks exposed an unavailable search name in the routing instruction, missing Agentless stage reports and the SDK's implicit 500-call fallback. Preserve these partial results; corrected inputs require new experiments.
