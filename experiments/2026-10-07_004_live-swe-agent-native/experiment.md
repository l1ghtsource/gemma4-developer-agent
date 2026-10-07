# 2026-10-07_004_live-swe-agent-native — native live-swe-agent

Complete original live-SWE configuration on native mini v1.17.2, including tool creation and observation reminders. Source: [https://github.com/OpenAutoCoder/live-swe-agent](https://github.com/OpenAutoCoder/live-swe-agent), commit `8d7dd8634580d1e09320b4c27d70380bc9ae74a8`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. No ADK prompt, tool loop, compaction or continuation is injected. The official local task setup and verifier remain unchanged.

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

Completed all dev75 observations. Execution outcomes and native token/tool/time costs are in metrics.json and per_task.jsonl. This full-system comparison is descriptive; differing recipes and unseeded sampling do not establish a component gain.

## Development diagnosis

The baseline resolved 38/75 tasks, compared with 30/75 here. On matching task IDs,
live-SWE lost 10 baseline successes and gained two other successes. All 11 agent-error
exits were context overflow; three baseline successes were lost to this failure.
One trace contains a 26083-token response that filled the 32768-token window before
the next request. These are observed failure mechanisms, not a causal explanation
of every verification failure.

A separate context-v1 comparison bounds API history and reserves output/thinking
space while preserving original prompts, parser, tools and full trajectories.
There is no measured improved score until all registered dev75 outcomes complete.
