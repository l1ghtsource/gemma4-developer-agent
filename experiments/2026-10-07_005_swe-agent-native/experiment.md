# 2026-10-07_005_swe-agent-native — native swe-agent

Unmodified upstream DefaultAgent, SWEEnv, SWE-ReX, editor, file map, registry and review-on-submit. Source: [https://github.com/SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent), commit `3ea751c087f32b16e039a2233dd6eefecef325d5`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. No ADK prompt, tool loop, compaction or continuation is injected. The official local task setup and verifier remain unchanged.

Declared substitutions:

- Gemma and its local OpenAI endpoint replace the provider/model; original temperature=0 and top_p=1 are retained
- Original SWE-ReX server/client use a Unix-socket connector to the official prepared network-disabled task container
- Original registry, editor/file map and review-on-submit tool bundles are installed unchanged
- Native supported preexisting repository configuration points to /workspace; original prompts are unchanged
- Native missing-price dollar caps are disabled through supported cost-limit configuration fields
- Native custom-tokenizer factory loads the frozen local Gemma tokenizer instead of fetching it from Hugging Face
- Tool install commands use transferred pinned tree-sitter wheels with PIP_NO_INDEX; task Python packages are isolated from the ReX server dependencies
- RemoteDeployment.is_alive forwards the timeout argument required by SWE-agent to the original runtime
- Only issue problem_statement reaches the solver; official hidden tests remain evaluator-only
- 32k context and 12-hour batch phase-one cap; original command/execution/requery policies retained

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

Invalid comparison: ReX startup failed before the first model request on all 20 completed observations. The FastAPI docs_src/websockets package shadowed the server dependency because its working directory was the task repository. No solver quality score is claimed. Original inputs and failure evidence are retained; the corrected connector requires a new compatibility check and registration.
