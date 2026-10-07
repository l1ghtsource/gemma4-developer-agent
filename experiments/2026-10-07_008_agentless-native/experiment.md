# 2026-10-07_008_agentless-native — native agentless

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

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

## Invalid visible-regression execution

The run was stopped after 16/75 observations. All 15 available visible-baseline audits exited with pytest collection errors and zero passing tests, chiefly missing pydantic_settings and orjson. The empty base-passing list made regression candidate filtering vacuous. Original observations are retained, but this is not a complete native Agentless quality score. Repair requires isolated visible-test dependencies, a nonempty/collection-success baseline gate and probes across development repository families. The official verifier and its frozen health mask remain unchanged.
