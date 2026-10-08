# 2026-10-08_014_openhands-native — native openhands

Complete original SWE-bench main(), SDK agent, native tools, public skills, critic, retries, fake-user continuation, condenser and patch aggregation. Source: [https://github.com/OpenHands/benchmarks](https://github.com/OpenHands/benchmarks), commit `405bae7140d7e961a75f4910a0b2e7069731db96`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. No ADK prompt, tool loop, compaction or continuation is injected. The official local task setup and verifier remain unchanged.

Declared substitutions:

- Gemma and its local OpenAI endpoint replace the provider/model; upstream LLM defaults remain with a 32768 input ceiling
- The complete authors' SWE-bench main() runs with the exact Git-pinned SDK 1.27.0 submodule and runtime dependency versions
- A sanitized issue/repository adapter replaces dataset downloads; the prepared SDK synthetic baseline SHA replaces historical base_commit inside the original repository setup
- Fresh network-disabled clones of the official prepared task replace authors' Docker image builds; original agent-server API, HTTP/SSE/WebSocket clients and tools remain
- Only frozen native runtime packages, original public skills, local tokenizer and private transport sockets are mounted; the native site is read-only and task test Python dependencies are retained
- Prepared bind-mounted site-packages are snapshotted into the private image and restored per native attempt; PYTHONPATH and generated editable-install metadata point to the active repository copy
- Original benchmark environment setup commands run against each fresh native workspace
- Local tokenizer JSON supplies the original LiteLLM token counter without fetching tokenizer data from the Hub; no Transformers chat-template counting claim
- Immutable Git bundles supply original version lookup and public skill loading offline; EXTENSIONS_REF pins the declared public extension revision with the original selection behavior
- Other benchmark-domain and development packages excluded by the declared runtime export are not used by the selected original SWE-bench inference entry point
- The default upstream instruction mentions a Conda environment absent from the official prepared task; the original prompt is retained
- Only issue problem_statement, repo and prepared baseline metadata enter the solver; official hidden tests remain evaluator-only
- 32k server context and 12-hour batch phase-one cap; original iterations, critic/retry, fake-user and timeout policies are retained without added per-task caps
- One original benchmark worker operates on each task recipe; cross-task original benchmark concurrency is not reproduced

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## Migration to packaged external317 comparisons

Stopped at the user's request. Partial outcomes remain inconclusive. New comparisons use separately registered Kaggle packages on cv_v2; their scores cannot be directly paired with these historical cv_v1 observations.
