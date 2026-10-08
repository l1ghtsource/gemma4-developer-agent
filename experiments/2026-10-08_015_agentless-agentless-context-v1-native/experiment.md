# 2026-10-08_015_agentless-agentless-context-v1-native — native agentless

Original localization/repair/test-generation/selection/rerank scripts; complete 40-patch and 40-reproducer recipe with declared BM25 and local execution substitutions. Source: [https://github.com/OpenAutoCoder/Agentless](https://github.com/OpenAutoCoder/Agentless), commit `5ce5888b9f149beaace393957a55ea8ee46c9f71`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared Agentless bundle increases repair/reproducer output and bounds oversized localization views with exact request token counting. Original prompts, native stages, 40-patch/40-reproducer sampling and reranking remain. The official local task setup and verifier remain unchanged.

Declared substitutions:

- Gemma and its local OpenAI endpoint replace the model/provider; original stage prompts and sampling are retained
- Native argparse defaults/README commands are used; the parsed model field is replaced with the local Gemma model ID
- A sanitized local row/column dataset adapter replaces SWE-bench downloads; original AST structure is built from the prepared base repository
- OpenAI text-embedding-3-small retrieval is replaced by deterministic BM25 over the same filtered Python files; original file-combination policy is retained
- Local Gemma token counting and 32768 replace GPT token counting and the original 128000 context constant
- Visible base regression tests and generated reproducers execute in isolated copies of the prepared SDK task container instead of SWE-bench-specific images
- Visible pytest JUnit results supply regression statuses; unchanged upstream stdout criteria supply reproduction statuses
- Original 4 location samples, 40 repair samples, 40 reproduction samples, normalization and final voting are retained
- The flake8 dependency called by the original patch checks is pinned; its native console entry point is installed with the Linux worker interpreter
- Only the issue and base repository metadata reach the solver; official hidden tests never enter candidate selection
- Tasks execute complete recipes sequentially rather than batching stages over the dataset; upstream cross-task test worker concurrency is not reproduced
- 32k context and 12-hour batch phase-one cap; original 1200-second regression and 600-second reproduction timeouts retained
- Only visible-test subprocesses receive isolated optional dependencies pinned in runtime/native/visible-tests/uv.lock; the task interpreter, core dependencies and official verifier remain unchanged
- Visible baseline must complete collection and contain passing test cases; empty or broken regression execution is a compatibility failure
- Native file localization and regression selection reserve their original completion allowance plus chat framing inside the 32768-token context ceiling
- Original regression-selection main() is invoked directly so runpy does not reset the adapted module context constant
- Declared Agentless output repair: original 40-patch/40-reproducer recipe, prompts, temperature and reranker remain; repair output grows from 1024 to 4096 tokens and reproducer output from 1024 to 2048
- Exact server tokenization includes the native system/user messages and reserves each actual stage output plus 128 framing tokens inside 32768; the issue and editable repair context are never silently truncated
- Oversized localization skeletons compact long literal payloads, then annotations/default values if necessary; class, method, function, argument and assigned variable identifiers remain
- Oversized fine-localization code views shorten long string literals while preserving original source line numbers; executable repository files and repair SEARCH context remain unchanged
- No additional thinking, tool, turn or per-task limit is introduced; native stage sampling and all recorded raw provider responses remain

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## User-requested stop and diagnosis

Stopped at the user's request to repair the Agentless async symbol index, missing localization evidence and remaining oversized localization views before a separately registered rerun. Partial outcomes are retained; no complete solve-rate claim.

## Migration to packaged external317 comparisons

Stopped at the user's request. Partial outcomes remain inconclusive. New comparisons use separately registered Kaggle packages on cv_v2; their scores cannot be directly paired with these historical cv_v1 observations.
