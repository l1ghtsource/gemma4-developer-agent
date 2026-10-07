# 2026-10-07_012_agentless-native — native agentless

Original localization/repair/test-generation/selection/rerank scripts; complete 40-patch and 40-reproducer recipe with declared BM25 and local execution substitutions. Source: [https://github.com/OpenAutoCoder/Agentless](https://github.com/OpenAutoCoder/Agentless), commit `5ce5888b9f149beaace393957a55ea8ee46c9f71`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. No ADK prompt, tool loop, compaction or continuation is injected. The official local task setup and verifier remain unchanged.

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

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## Partial native-recipe diagnosis

A development-only trace audit on 2026-10-07 found valid, nonempty visible-test
baselines in completed normal tasks. Low early solve results are not attributed
to the earlier missing-dependency or vacuous-test defects. In the first seven
observations, two tasks had all 40 repair completions stop at the upstream
1024-token output ceiling, including truncated SEARCH/REPLACE blocks; one
of them produced no final patch. Another empty patch followed localization
that identified no editable locations. One task failed in the upstream
compressed-file localization reducer because its last remaining skeleton
exceeded the declared 32k prompt allowance. These are native recipe/model
limitations under this connector, not evidence of a complete score. The
registration and frozen solver inputs remain unchanged. Changes to generation
or file reduction require a separately registered variant.

Stopped at the user's request to prepare a separate generation/context repair. Immutable solver inputs and partial outcomes are retained; no complete comparison is claimed.
