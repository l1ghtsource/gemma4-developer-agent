# 2026-10-14_360_compact-lora-v2-train — LoRA on compact traces with the reply mask fixed

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Design: [training README](../../src/gemma4_agent/training/README.md). Parent:
[355](../2026-10-12_355_compact-lora-train/experiment.md). Evaluation:
[361](../2026-10-14_361_compact-lora-v2-heldout/experiment.md).

## Registered before run

Registered after training started (2026-10-14T11:10Z); the change was approved in chat and
fixed in commit `1b75ccd` before execution.

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | 2026-10-14_360_compact-lora-v2-train / 2026-10-14 / D / training |
| hypothesis | Training text-only replies with the thought the model generated keeps Gemma reasoning before them; 361 measures the effect on resolved tasks |
| intentional change | A text-only reply that ends its row (final answer or summary) is trained as `<|channel>thought\n` + stored reasoning + `<channel|>` + text, exactly as the model generates it; assistant turns without stored reasoning are not trained. In 355 these replies were trained from their first visible token, which taught the adapter to skip thinking |
| bundled schedule fixes | Warmup starts at a quarter of the peak rate instead of 0; a short last accumulation window is scaled by its own size |
| unchanged | pilot-v2 data, LoRA rank 16 / alpha 32 / dropout 0.05 on the seven language-model projections, 3 epochs, lr 1e-4 cosine, 8 rows per step, seed 20261012, dequantized QAT base, GPUs 6 and 7 |
| adapter name | `compact-v2` |

## Pre-training checks

| Check | Result |
|---|---|
| Raw generation format | Base vLLM generates a text-only reply as `<|channel>thought\n` + reasoning + `<channel|>` + text; the stored reasoning equals the text between the markers |
| Examples | 211 of 217 rows (6 rows had no reasoning on any trained turn); 475,141 trained tokens (355: 455,858) |
| Spans with the real tokenizer | 1,842 trained spans, all starting with the thought channel: 1,714 tool-call turns as in 355 plus 128 restored text replies (79 final answers, 49 summaries); 43 turns without reasoning untrained; no other span changed |

## Results from artifacts

| Metric | Value |
|---|---|
| Steps / wall time | 81 optimizer steps (27 per epoch), 3 × 88 min, 90 trained tokens/s |
| Mean step loss by epoch | 0.176, 0.130, 0.114 (355: 0.230, 0.156, 0.125); first step 0.170 at learning rate 2.5e-5 |
| Adapter | epoch 3, 489,840,816 bytes, rank 16, 410 modules, SHA-256 `82c50469…`; competition checks pass |
| Zero adapter | The zeroed copy, served as `compact-v2`, gives greedy completions identical to the base model on 8 of 8 prompts |
| vLLM KV cache per H100 with LoRA | 54,144 tokens, as in 355 |
| Reply check on 8 dataset prompts (not registered) | Reasoning before 4 of 4 summaries and 4 of 4 final replies ([reply-check.json](../../src/gemma4_agent/training/compact-v2/reply-check.json)) |

Log: [train_log.jsonl](../../src/gemma4_agent/training/compact-v2/train_log.jsonl). Loss is
not evidence of a solve-rate gain.

## Failure analysis and decision

Decision `inconclusive`, together with experiment 361: the fixed mask restored reasoning
before text replies, but the adapter has no detectable effect on resolved tasks.
