# 2026-10-08_017_qwen-code-qwen-context-v1-native — native qwen-code

Complete original headless CLI, system prompts, native tools, subagents, history and compaction in the authors' standalone Linux package. Source: [https://github.com/QwenLM/qwen-code](https://github.com/QwenLM/qwen-code), commit `1aba19c87889e8bd55f5249b81e21d8de3f056dd`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared qwen-context-v1 adaptation replaces the native estimate padding with exact provider request validation. One numeric bundle initializer changes; original window clamp, compaction, output ceiling, prompts, tools and sampling remain. Original and forwarded requests and bundle hashes are retained. The official local task setup and verifier remain unchanged.

Declared substitutions:

- The original CLI is built with the pinned project pnpm version and the authors' build, bundle, prepare-package and standalone-package scripts; Linux Node and native modules are transferred from verified upstream archives
- Gemma replaces the provider/model through the original OpenAI adapter; one local model provider handles main, compaction and inherited side-model requests
- Native generationConfig.contextWindowSize=32768 selects the original token clamping and compaction policy; no custom sampling, thinking or output limits are added
- The complete CLI runs inside the official prepared task container; a byte-preserving TCP/Unix relay exposes only the audited local model endpoint without external networking
- Fresh QWEN_HOME settings avoid cross-task memory and operator configuration; original repository context loading, tools, prompts and built-in skills remain
- Original headless --approval-mode yolo permits native actions in the isolated task container; no additional task, turn or tool-call cap is added
- Only the sanitized issue is passed as --prompt; original CLI stream-json messages and terminal envelope are retained
- After native successful completion, a disposable Git index exports tracked, committed and untracked nonignored edits against the prepared base; native errors produce no patch fallback
- The original standalone packager has no Linux audio-capture prebuild in this source; headless coding does not use streaming voice
- 32k server context and a 12-hour phase-one batch cap apply; original tool, retry and generation policies remain
- The provider-budget-v1 bridge counts the exact native chat template through the serving tokenizer before every model request; it decreases only requested completion allowance to remaining context with 128 framing tokens reserved
- Original messages, tools, sampling, reasoning, pruning and compaction remain; an input exceeding available context fails explicitly without issue/history truncation
- A separate provider bridge preserves original request payloads and hashes beside output-change events and unchanged raw response bytes with completion/status metadata; the byte-preserving research auditor records actual forwarded model requests
- Declared qwen-context-v1 adaptation: only the pinned bundle's ESTIMATE_CLAMP_OVERHEAD_PAD initializer changes from 20000 to zero because the exact provider tokenizer validates the complete request. Native output ceiling, 10000-token window-clamp margin, 4000-token room floor, compaction thresholds, recovery, prompts, tools and sampling remain; source/bundle bytes and the one substitution are hashed

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## User-requested stop and diagnosis

Stopped at the user's request to repair premature one-shot completion and investigate remaining context/provider failures before a separately registered rerun. Partial outcomes are retained; no complete solve-rate claim.

## Migration to packaged external317 comparisons

Stopped at the user's request. Partial outcomes remain inconclusive. New comparisons use separately registered Kaggle packages on cv_v2; their scores cannot be directly paired with these historical cv_v1 observations.
