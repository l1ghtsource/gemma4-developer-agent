# 2026-10-07_007_swe-agent-native — native swe-agent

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
- The ReX server runs from its isolated dependency directory to prevent task modules shadowing server packages
- Only issue problem_statement reaches the solver; official hidden tests remain evaluator-only
- 32k context and 12-hour batch phase-one cap; original command/execution/requery policies retained

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## Development execution diagnosis

A model-written unquoted heredoc reproducer completed directly in the prepared Docker container, but ReX 1.4 discarded its body during AST command splitting and waited for input until the native command timeout. The declared heredoc-v1 repair selects the existing raw-command/unique-terminator fallback. A CPU before/after comparison reproduced the original timeout and confirmed matching successful Docker/ReX output after repair. This original registered system remains unchanged; repaired execution is a separate comparison. Logs and source hashes are in .runtime/diagnostics/native-swe-shell/. No original rows are rescored.

## Stopped development run

Stopped at the user's request at 2026-10-07T21:23:42Z after 66 of 75 observations. Outcomes: 14 pass, 25 fail, 16 timeout and 11 agent_error. Nine tasks remain unmeasured; derived complete-run scores are null and the decision is inconclusive. Partial successes cannot establish a gain against the 75-task baseline. Existing inputs, observations and unfinished-attempt diagnostics are retained.

Of the 11 native agent errors, eight report exit_context and three report exit_format. The heredoc-v1 repair addresses command transport only; it does not change native context handling or parsing. It runs as a separate frozen comparison after compatibility verification.
