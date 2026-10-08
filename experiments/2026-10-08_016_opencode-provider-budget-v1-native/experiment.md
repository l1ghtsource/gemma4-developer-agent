# 2026-10-08_016_opencode-provider-budget-v1-native — native opencode

Complete authors' release CLI, native build agent, prompts, tools, child agents, history, compaction and session export. Source: [https://github.com/anomalyco/opencode](https://github.com/anomalyco/opencode), commit `53d1eabb61e21162157817bf677da0a4ad3332e3`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared provider-budget-v1 adaptation counts actual chat-template tokens and clamps only output allowance. Original prompts, tools, sampling, reasoning and native context processing remain; original and forwarded requests are audited separately. The official local task setup and verifier remain unchanged.

Declared substitutions:

- The complete original Linux x64 release binary is pinned by its GitHub release digest and the release tag's source commit
- A supported local OpenAI-compatible provider uses Gemma for main, small and inherited child-agent requests; sampling and thinking overrides are omitted
- Model context metadata is 32768; output metadata is 16384, matching the NVIDIA Gemma 4 31B entry in the pinned authors' model-catalog fixture; native clamping and compaction remain
- The original CLI runs in the official prepared task container with a byte-preserving model-only Unix/TCP relay and no external networking
- Fresh native home and XDG directories isolate task state; original repository instructions, tools, agents, built-in plugins and context processing remain
- The original --auto option approves native permission requests inside the isolated container; no task, turn or tool-call limit is added
- The authors' ripgrep 15.1.0 binary is preloaded in its original cache location; update, catalog refresh, sharing and LSP downloads are disabled for offline execution
- Only the sanitized issue enters the run command; original JSON events, native main-session export and task-tool child-session exports are retained
- Successful original CLI completion and a completed native session precede prepared-base diff export through a disposable Git index; no failed-run patch fallback is added
- 32k server context and a 12-hour phase-one batch cap apply; original native tools, retries and compaction policies remain
- Declared provider-budget-v1 adaptation: count the exact native chat template through the serving tokenizer before every model request; decrease only requested completion allowance to remaining context with 128 framing tokens reserved
- Original messages, tools, sampling, reasoning, pruning and compaction remain; an input exceeding available context fails explicitly without issue/history truncation
- A separate provider bridge preserves original request payloads and hashes beside output-change events; the byte-preserving research auditor records actual forwarded model requests

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## Migration to packaged external317 comparisons

Stopped at the user's request. Partial outcomes remain inconclusive. New comparisons use separately registered Kaggle packages on cv_v2; their scores cannot be directly paired with these historical cv_v1 observations.
