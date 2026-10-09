# 2026-10-08_066_swe-agent-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_042_swe-agent-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Serving condition: gemma4-parser-progress-v1. The solver package is byte-identical to 2026-10-08_058_swe-agent-recovery-v1-kaggle-cv2; common sampling, budgets, task order and validation data are unchanged. This is a fresh registration under a hash-pinned serving parser repair, frozen in config/serving-overlay and run.json. The previous series was aborted after API parsing stalls and is not a fair paired reference. All eight packages passed new synthetic compatibility probes before external317 execution. Installed serving wheel bytes are unchanged; the patch is child-only. Competition parser parity and real L4 compliance remain unverified.

Completed external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.

## Completed comparison

Completed 317/317 external development observations: 84 PASS (26.50%), repository macro 26.55%. The previous completed method run 2026-10-08_042_swe-agent-kaggle-cv2 recorded 73 PASS; the raw difference is +11. The serving parser condition changed and both runs are unseeded single replicates, so this difference does not isolate individual policy effects. The contemporaneous baseline exp071 recorded 91/317 PASS. On matched task IDs this run has 13 exclusive PASS and misses 20 baseline PASS.

Outcome counts: {'timeout': 191, 'fail': 34, 'pass': 84, 'agent_error': 7, 'invalid_patch': 1}. Provider-usage accounting is incomplete for 3 observations. The recorded 120-task virtual-L4 projection is 8.74 hours; missing usage prevents L4 budget qualification. Every observation is retained, including timeouts and failed tests. No healthy-only mask or post-hoc exclusions are introduced.

The shared eight-method campaign completed 2536 observations in 4.63 hours on H200 GPUs 4-7 (547.4 observations/hour), excluding the compatibility/startup period. This is research-pool throughput, not four-L4 submission throughput. Scored solver directories and frozen run inputs were unchanged.
