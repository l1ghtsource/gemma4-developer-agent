# 2026-10-07_011_swe-agent-heredoc-v1-native — native swe-agent

Unmodified upstream DefaultAgent, SWEEnv, SWE-ReX, editor, file map, registry and review-on-submit. Source: [https://github.com/SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent), commit `3ea751c087f32b16e039a2233dd6eefecef325d5`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared heredoc-v1 repair preserves complete command bytes through the original ReX raw-command fallback; its before/after source hashes are frozen. The official local task setup and verifier remain unchanged.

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
- Declared heredoc-v1 repair: heredoc syntax selects ReX's existing raw-command/unique-terminator fallback instead of AST splitting that discards heredoc bodies; original commands and persistent shell semantics are preserved

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

Stopped after confirmed repeated native context exits; the heredoc-only repair does not preserve Gemma reasoning or bound history. A separately registered swe-context-v1 bundle must pass its own real Gemma compatibility gate. Existing inputs and observations remain unchanged.
