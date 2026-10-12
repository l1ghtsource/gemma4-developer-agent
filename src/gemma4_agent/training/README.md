# LoRA signal check on compact traces

Status: design approved on 2026-10-12; not implemented.

This module fine-tunes a LoRA adapter for the scored Gemma model on the compact-trace
dataset from [traces](../traces/README.md) and measures it against the untuned model
on cv_v2 under the competition harness. It answers one question: do the pilot-v2
trajectories change what Gemma solves under the 360-second budget? It is a development
signal check, not a submission candidate.

The [research plan](../../../about_task/gpt_research/deep-research-report.md) puts
training after harness, prompt and teacher work ("No early SFT"). This run is early by
that order and is reported as development evidence only.

## Scope

| In scope | Out of scope |
|---|---|
| One LoRA adapter trained on the pilot-v2 dataset | Hyperparameter search, several adapters, RL |
| Dequantized QAT weights as the training base, with a parity check | Training on float or NF4 checkpoints, except the fallback below |
| Adapter export in the competition format and vLLM loading checks | Measuring LoRA latency or KV cache on L4 hardware |
| One paired comparison on cv_v2 `search_half_v1` (159 tasks) | Full 317-task confirmation and repeats; they follow only a positive signal |

## Data

The pilot-v2 export on the server, `~/gemma4-traces/pilot-v1/dataset.jsonl`, SHA-256
`613157000a77688741f08100fc30f920a53241627cf92bca045cc545dce6b2ae`: 217 rows (163
`agent`, 54 `summary`) from 109 accepted trajectories in 83 repositories. Every row is
one context the model saw, with `messages`, `tools` and `loss_from` as described in
[Export and storage](../traces/README.md#export-and-storage). Task selection excluded
every cv_v2 repository by name, so no evaluation repository contributes training data.
The longest row has a peak prompt of 17,548 tokens.

## Training base

The scored model is `gemma-4-31b-it-qat-w4a16-ct` (compressed-tensors, pack-quantized
W4A16). Training uses its weights dequantized to bfloat16, so the adapter learns on the
exact values vLLM serves. Parity check before training: on 8 prompts built from dataset
rows, the dequantized model in transformers and the QAT model in vLLM must agree on the
greedy next token at every one of the last 64 positions of each prompt, and their
log-probabilities of those tokens must differ by at most 0.05 on average. If
dequantization fails or the check does not pass, the fallback is the official
unquantized QAT checkpoint (about 63 GB), downloaded through a signed URL, with the same
parity check reported but not required.

## Rendering and loss mask

Rows are rendered with the model's own `chat_template.jinja`, the template vLLM uses
for scoring, with the row's `tools`. Within one context the template keeps earlier
thoughts of tool-calling assistant turns and renders the whole agent episode after the
task message as one model turn, so a row is one training sequence.

The trained tokens of an assistant message at index `i ≥ loss_from` are exactly the text
the model generated at that step: the rendering of `messages[:i + 1]` minus the
rendering of `messages[:i]` with the generation prompt. That span includes thoughts,
tool calls, final text and the end marker that stops generation. A row is used only if
each such rendering is a prefix of the full rendering and the sequence fits 32,768
tokens; otherwise it is skipped and counted. System and task text, tool results,
summaries given as context and retained events before `loss_from` are never trained.

The template does not render the reasoning of a text-only final reply or of a summary
reply, so those are trained on their visible text only, as the template renders them.

## Training

- LoRA rank 16, alpha 32, dropout 0.05, on the `q_proj`, `k_proj`, `v_proj`, `o_proj`,
  `gate_proj`, `up_proj` and `down_proj` modules of the language model; the vision tower and other
  non-language modules are untouched.
- 3 epochs, learning rate 1e-4 with cosine decay and 5% warmup, effective batch of 8
  rows by gradient accumulation, bfloat16, gradient checkpointing, seed 20261012.
- The model is split across GPUs 6 and 7 (see the memory rule below); the loss is
  computed only at trained positions
  so the 262k-token vocabulary never materializes logits for a whole sequence.
- A separate virtual environment holds PEFT and the training dependencies; the
  evaluation environment `.venv-eval` is never modified.
- The run logs loss per step, trained tokens, skipped rows and throughput, and keeps the
  adapter after every epoch. The adapter after the last epoch is the candidate; no
  checkpoint is chosen by an evaluation result.

## Adapter export and serving checks

The adapter is saved as `adapters/compact-v1/adapter_config.json` and
`adapter_model.safetensors`, with module names that vLLM resolves for
`Gemma4ForConditionalGeneration`, rank ≤ 128 and an unpacked size under 3 GiB, as the
competition requires. Before evaluation:

1. A zero adapter (all `lora_B` weights zero) served through vLLM with LoRA enabled must
   give the same greedy completions as the base model on 8 prompts.
2. The trained adapter must load in vLLM with `enable_lora=True`, `max_loras=8` and
   `max_lora_rank=128` on one GPU; the KV cache size with and without LoRA is recorded.
3. On 3 dataset tasks the tuned model's completions are inspected for format breakage
   (unparsed tool calls, empty turns).

## Evaluation

Two submission packages differ only in the adapter: the control is the exp331 package
unchanged; the candidate adds `adapters/compact-v1/` and `adapter: compact-v1` in
`agent.yaml`. Both run once on the frozen cv_v2 `search_half_v1` cohort (159 tasks) with
the team's `kaggle_pool` path: official ADK harness, external317 snapshots, 360-second
virtual L4 budget, 40 tools, 60 turns, 60-second commands and context 32,768.

Both arms run in the same pool at the same time on two TP1 vLLM servers on GPUs 6 and 7,
with tasks interleaved. Every server has LoRA enabled with the competition settings
(`max_loras=8`, `max_lora_rank=128`); control requests use the base model name and
candidate requests the adapter name. `kaggle_pool` gains a GPU list and an adapter option
for this; their defaults keep the team's current behaviour (GPUs 4–7, LoRA off).

Reported per arm: resolved tasks, timeouts, virtual L4 seconds, tool calls, output
tokens and summarization requests per task. Reported between arms: tasks gained and
lost, and the team's repository-cluster bootstrap from `scripts/validation/compare_study`.

Decision rule, fixed before the run:

- candidate − control ≥ +8 tasks and the bootstrap interval excludes zero: signal; next
  are the full 317 tasks with repeats and a LoRA serving check on L4 hardware;
- difference within ±7 tasks: no detectable effect; more data or a stronger teacher
  comes before more training;
- candidate − control ≤ −8 tasks: the adapter hurts; the cause is analysed before any
  further training.

## Experiments and resources

The training run and the evaluation study are registered as two
[experiment_v2](../../../skills/gemma4-developer-agent/experiments.md) runs on branch
`msm1rnov/compact-traces`. Only GPUs 6 and 7 are used. Another user's process on them is
never stopped; memory limits leave room for it instead. Each stage reads the free memory
of both GPUs before it starts: training splits the layers unevenly so each GPU keeps at
least 6 GB free, and vLLM uses at most the free memory minus 4 GB as its memory fraction
(0.90 when the GPU is empty). A stage that cannot fit stops with the measured numbers.
Expected use: about one hour of training and two to four hours of evaluation.

## Code layout

| Path | Responsibility |
|---|---|
| `src/gemma4_agent/training/data.py` | Row rendering, trained spans and token masks |
| `src/gemma4_agent/training/weights.py` | Dequantization and the parity check |
| `src/gemma4_agent/training/train.py` | LoRA training loop with sliced loss |
| `src/gemma4_agent/training/adapter.py` | Adapter export and format checks |
| `src/gemma4_agent/evaluation/kaggle_pool.py` | GPU list and LoRA serving options |
| `src/gemma4_agent/evaluation/kaggle_worker.py` | Adapter model registration |
| `scripts/training/run.py` | CLI entry point |
| `tests/training/` | Offline behavioral tests |

## Testing

Tests are written before the code they cover and run offline. Rendering and masks are
tested with a small template that reproduces the real template's model-turn, thinking
and tool-call structure; the real template is exercised in the server checks above.
Adapter export is tested for file names, module names, rank and size. The `kaggle_pool`
options are tested for unchanged defaults and for the server and model configuration
they produce. `make check` passes before every commit.

## Risks

- The data is small and mostly bounded runs that already fit (79 of 109 accepted
  trajectories are native), so the effect may be smaller than the cohort noise; the
  untuned baseline varied between 10 and 15 of 40 tasks across repeats.
- One replicate per arm cannot separate a small effect from noise; only a large
  difference counts under the decision rule.
- LoRA serving on L4 is reported to shrink the KV cache; the virtual L4 clock does not
  model it, so a positive result still needs a hardware check.
- Final-reply and summary reasoning are not trained, because the template does not
  render them.
- cv_v2 is a development split; no result here is blind evidence.
