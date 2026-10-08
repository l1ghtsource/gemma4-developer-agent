# 2026-10-07_013_swe-agent-swe-context-v1-native — native swe-agent

Unmodified upstream DefaultAgent, SWEEnv, SWE-ReX, editor, file map, registry and review-on-submit. Source: [https://github.com/SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent), commit `3ea751c087f32b16e039a2233dd6eefecef325d5`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared swe-context-v1 bundle retains the heredoc repair, bounds the API history, reserves output/thinking tokens and restores Gemma reasoning history. Original prompts, tools, parser and full native traces remain. The official local task setup and verifier remain unchanged.

Declared substitutions:

- Gemma and its local OpenAI endpoint replace the provider/model; original temperature=0 and top_p=1 are retained
- Original SWE-ReX server/client use a Unix-socket connector to the official prepared network-disabled task container
- Original registry, editor/file map and review-on-submit tool bundles are installed unchanged
- Native supported preexisting repository configuration points to /workspace; original prompts are unchanged
- Native missing-price dollar caps are disabled through supported cost-limit configuration fields
- Native custom-tokenizer factory loads the frozen local Gemma tokenizer instead of fetching it from Hugging Face
- Tool install commands use transferred pinned tree-sitter wheels with PIP_NO_INDEX; task Python packages are isolated from the ReX server dependencies
- RemoteDeployment.is_alive forwards the timeout argument required by SWE-agent to the original runtime
- The ReX server runs from its isolated dependency directory to prevent task modules shadowing server packages
- Only issue problem_statement reaches the solver; official hidden tests remain evaluator-only
- 32k context and 12-hour batch phase-one cap; original command/execution/requery policies retained
- Declared context-v1 improvement: exact server chat-template token counting, bounded API observations, and oldest complete action-group eviction; full native traces retained
- Explicit 8192 output tokens and 4096 thinking tokens reserve space within 32768; original temperature/top_p and parser are retained
- Gemma's reasoning_content populates the original SWE-agent thought field; outgoing API history restores the original final content and a reasoning alias accepted by the pinned vLLM parser. Raw provider responses are retained before adaptation. This declared provider-memory change is bundled with context management, not a component gain.
- A transparent completion observer records actual response token usage, including reasoning and tool arguments; original native estimates are retained separately
- Declared heredoc-v1 repair: heredoc syntax selects ReX's existing raw-command/unique-terminator fallback instead of AST splitting that discards heredoc bodies; original commands and persistent shell semantics are preserved

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## Result and disposition

The run was stopped on 2026-10-08 at 03:16 UTC after 42 of 75 planned observations: 25 PASS and 17 fail. The current task had not produced a completed observation. The run is aborted and inconclusive; these partial counts are not a complete solve rate or an improvement claim. The original registration, source/config snapshots and raw task traces remain unchanged.

On requests_6629, a native persistent-shell action replaced PYTHONPATH with /workspace/src. Subsequent imports of urllib3 and the original tool registry failed. The retained diagnostic counted 305 registry import errors in the observed worker-log prefix, including editor and submit failures. The driver received SIGTERM and its owned worker/server exited. This measured solver environment-recovery failure does not modify the frozen task-health mask. A repair must use a new registered variant.

Diagnostic evidence remains under .runtime/diagnostics/native-failure-analysis/2026-10-08_031154068742_swe-shell-environment/ and .runtime/diagnostics/native-stops/2026-10-08_031617089099_swe-shell-environment/. H200 timing, incomplete task coverage and unseeded sampling prevent a complete comparison with the baseline; L4 replay and competition deployability remain pending.
