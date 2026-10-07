# 2026-10-07_010_mini-swe-agent-context-v1-native — native mini-swe-agent

Unmodified upstream DefaultAgent, LitellmModel, bash tool, parser and history. Source: [https://github.com/SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), commit `04d809ceab9df28f9adaed044884180159172930`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared context-v1 API view bounds observations and evicts complete old action groups; original prompts, tools, parser and full native traces remain. The official local task setup and verifier remain unchanged.

Declared substitutions:

- Gemma model and local OpenAI-compatible endpoint replace the example model/provider
- Native Docker execution attaches to the official prepared task container instead of creating a SWE-bench image
- /testbed is a symlink to /workspace; upstream prompt text is unchanged
- Missing local Gemma dollar prices ignored using the upstream supported cost_tracking option
- Only the issue problem_statement reaches the solver, matching native SWE-bench task input
- 32k server context and 12-hour batch phase-one cap; original native step/command limits retained
- Declared context-v1 improvement: exact server chat-template token counting, bounded API observations, and oldest complete action-group eviction; full native traces retained
- Explicit 8192 output tokens and 4096 thinking tokens reserve space within 32768; original temperature/top_p and parser are retained

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

Stopped at the user's request after slow native loops persisted in the context-v1 bundle. Preserve immutable inputs and all recorded outcomes; no complete comparison or component gain is claimed.
