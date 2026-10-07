# 2026-10-06_001_no-lora-sample — no-lora-sample baseline

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Validation: [validation.md](../../skills/gemma4-developer-agent/validation.md), `cv_v1`.

## Registered before run

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | 2026-10-06_001_no-lora-sample; 2026-10-06; A; evaluation |
| parent_exp / candidate_hash | None; 82b470cc119307a5cb98b050256bf1fa4f9980f783293620b7ce099ed27e4dde |
| hypothesis | Measure execution resolution and cost of the no-lora-sample baseline |
| intentional change; bundled component changes | Establish the user-selected baseline; retain the declared candidate's prompts, YAML, sampling and adapter policy |
| split_id / eval_protocol / manifest + ID hashes | cv_v1 / dev; 655fa91f964819152ac5641e1ed93d0bbb41489db2fe9717f109eb234e087e7c; ae11c920205f8ccdf17d8ece2e59127fc950db9e860b6625711af0378a7c5927 |
| dataset + frozen health manifest hashes | e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6; 4b8fa5aeaad9805fb06b8c64ee467d3bb1c970454aa0cd496e6372973aa72312 |
| model revision / adapter / tool schema | google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2; adapters=[]; candidate-declared ADK tools |
| research_context paths/hashes and purpose | run.json research_context; consulted, solver-excluded |
| solver_artifacts source/snapshot/submission paths and hashes | run.json solver_artifacts; byte-identical declared candidate snapshot |
| exact wheels / Docker / hardware / effective sampling+budgets | v28 / frozen health digest / H200 GPU 7 TP=1; 32768 context; candidate YAML: {'timeout_seconds': 300, 'max_tool_calls': 45, 'max_time_minutes': 5, 'max_turns': 80}; sampling: {'temperature': 0.2, 'top_p': 0.95, 'top_k': 40, 'max_output_tokens': 8192, 'thinking_config': {'include_thoughts': True, 'thinking_budget': 4096}}; scoring compaction interval=5. Full versions and exceptions in run.json |
| seeds / search budget / expected task × seed count | No seed injected; one unseeded replicate; no search; 75 observations |
| paired selection rule / runtime reserve / stop conditions | Baseline only; all 75 rows required; L4/reserve gate pending; stop on source, environment or HTTP drift and retain completed rows |

`run.json` is the full snapshot. List artifacts in `config/` and `splits/`.

The candidate package is [config/submission/agent.yaml](config/submission/agent.yaml).
[Source provenance](config/candidate_source.json) pins the four files borrowed from
Andrey's `gemma_kaggle` agent. Evaluation limits, sampling and the system prompt
remain in that package. Our frozen Python 3.12 Docker environment differs from his
patched Python 3.13 subprocess sandbox and sharded runner; this is our evaluation
of his candidate, with no imported source-run scores.

## Validity

- [x] A concrete research hypothesis and intended change are stated; this is not a technical check.
- [x] Appropriate protocol: dev is tuning, selection is adaptive choice; smoke/gold_all use `.runtime/`.
- [x] Final candidate/model feedback stays closed until the final audit; authorized gold_all environment access is separately logged.
- [x] Solver cannot access gold patch/test_patch/evaluator-only labels.
- Not applicable: initial unseeded baseline, without a paired candidate or gain claim.
- [x] Versions and effective settings measured, changes documented.
- [x] Selected prompts/skills are explicitly included and effective runtime loading checked.
- [x] Research sources, split files and evaluator-only artifacts are excluded from solver context.
- [x] Full planned observations available: 75 of 75, with matching registered inputs.
- [x] Env errors shown in all-task denominator and separately in healthy diagnostic.
- [x] No independent-gain claim from reused selection feedback or public benchmark contamination.

## Results from artifacts

| Metric | Parent | Candidate | Paired delta / uncertainty |
|---|---:|---:|---|
| solved / n_tasks / n_eval | — | 38 / 75 / 75 | Initial baseline; no paired comparison |
| resolve_rate_all (primary) | — | 50.67% | One unseeded replicate |
| resolve_rate_healthy / env errors | — | 33/59 = 55.93% / 0 | Frozen pre-run mask; 16 excluded from healthy diagnostic |
| per-repo / macro (HTTPX diagnostic) | — | rich 14/28; fastapi 20/39; requests 3/7; httpx 1/1; macro 48.05% | HTTPX excluded from macro |
| mean / p95 / max agent seconds | — | 163.80 / 300.02 / 300.05 | H200 GPU 7, TP=1 |
| sum setup+agent / stage1 replay / reserve | — | 12696.69 s / unmeasured / unmeasured | Full driver wall time 4 h 0 min 29 s includes other overhead |
| no_patch / invalid / timeout / context overflow | — | 4 / 0 / 10 / not classified | 21 ordinary failures and 2 agent errors |
| mean tool calls / loops / recovery success | — | 26.37 / unmeasured / unmeasured | No recovery-effect claim |

Aggregates in [metrics.json](metrics.json) were reproduced from all 75 rows in
[per_task.jsonl](per_task.jsonl), matching the per-task observation artifacts and
frozen health mask. Registered input hashes and candidate file sets passed verification.
[runtime_loading.json](runtime_loading.json) records 2443 agent HTTP requests, zero
sampling audit errors and only the base model, with no LoRA adapter.

## Failure analysis and decision

Decision: **baseline**. This complete dev evaluation establishes the reference for
later harness and prompt comparisons. Both agent errors report the 80-turn budget
being exceeded. Ten tasks are classified as timeouts; neither count alone establishes
that increasing a budget would solve them. Failure traces and patch survival need
development analysis before choosing the next registered comparison.

The candidate has no fixed HTTP seed. This is one descriptive replicate, with no
paired improvement or transfer claim. Selection and final model feedback remain
closed. H200 timing does not establish the L4 replay, runtime reserve or external
repository gates.

Status at registration: no research observations or quality metrics. Primary denominator is all 75 tasks; frozen strict healthy-only denominator is 59. Keep official PASS even outside that mask. Unchanged SDK verifier; local offline sandbox and serving metadata exceptions are explicit in run.json. Hidden-entrypoint, Kaggle hardware, L4/runtime and external repository parity remain unverified. Final and selection stay closed.

Before inference, effective HTTP top_k was populated from the completed compatibility evidence. The original registration is retained in config/registration_original.json with its hash and correction timestamp in run.json; solver inputs are unchanged.

The experiment was administratively renamed from 2026-10-06_002_no-lora-sample to 2026-10-06_001_no-lora-sample at 2026-10-07T06:19:31.054Z. Original registration bytes are retained in artifacts/administrative_rename/run_before_rename.json with their hash in run.json. Solver inputs, observations and scores are unchanged. Historical logs and raw evaluator trace paths retain the execution-time ID; resolve those paths under the renamed experiment directory.
