# 2026-10-07_003_mini-swe-agent-native — native mini-swe-agent

Unmodified upstream DefaultAgent, LitellmModel, bash tool, parser and history. Source: [https://github.com/SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), commit `04d809ceab9df28f9adaed044884180159172930`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. No ADK prompt, tool loop, compaction or continuation is injected. The official local task setup and verifier remain unchanged.

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

Completed all dev75 observations. Execution outcomes and native token/tool/time costs are in metrics.json and per_task.jsonl. This full-system comparison is descriptive; differing recipes and unseeded sampling do not establish a component gain.

## Development diagnosis

The baseline resolved 38/75 tasks, compared with 31/75 here. On matching task IDs,
mini-SWE lost 10 baseline successes and gained three other successes. Ten runs exited
on context overflow and five on repeated-format errors; four baseline successes were
lost to context overflow. These counts do not attribute the entire score gap to one
component. The format-error traces include responses cut off before a tool call.

A separate context-v1 comparison bounds API history and reserves output/thinking
space while preserving the original prompts, parser, tools and complete trajectory.
Verification failures remain, so removing overflow alone does not establish a gain.
