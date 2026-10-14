# LoRA signal check on compact traces

Status: compact-v1 (2026-10-12) and compact-v2 with the reply mask fixed (2026-10-14) both
show no detectable effect on resolved tasks (inconclusive). See [Result](#result).

This module fine-tunes a LoRA adapter for the scored Gemma model on the compact-trace
dataset from [traces](../traces/README.md) and measures it against the untuned model on
held-out SWE-rebench-V2 tasks under the competition harness and budget. It answers one
question: do the pilot-v2 trajectories change what Gemma solves under the 360-second
budget? It is a development signal check, not a submission candidate.

The [research plan](../../../about_task/gpt_research/deep-research-report.md) puts
training after harness, prompt and teacher work ("No early SFT"). This run is early by
that order and is reported as development evidence only. It does not use cv_v2: the
complete cv_v2 kit (tasks with hidden tests, dependency locks and the validation
backend) is not on this server, so the comparison uses tasks the traces pipeline can
build and verify itself.

## Scope

| In scope | Out of scope |
|---|---|
| One LoRA adapter trained on the pilot-v2 dataset | Hyperparameter search, several adapters, RL |
| Dequantized QAT weights as the training base, with a parity check | Training on float or NF4 checkpoints, except the fallback below |
| Adapter export in the competition format and vLLM loading checks | Measuring LoRA latency or KV cache on L4 hardware |
| One paired comparison on held-out SWE-rebench-V2 tasks | cv_v2 evaluation, full confirmations and repeats; they follow only a positive signal |

## Data

The pilot-v2 export on the server, `~/gemma4-traces/pilot-v1/dataset.jsonl`, SHA-256
`613157000a77688741f08100fc30f920a53241627cf92bca045cc545dce6b2ae`: 217 rows (163
`agent`, 54 `summary`) from 109 accepted trajectories in 83 repositories. Every row is
one context the model saw, with `messages`, `tools` and `loss_from` as described in
[Export and storage](../traces/README.md#export-and-storage). Task selection excluded
every cv_v2 repository by name. The longest row has a peak prompt of 17,548 tokens.

## Training base

The scored model is `gemma-4-31b-it-qat-w4a16-ct` (compressed-tensors, pack-quantized
W4A16). Training uses its weights dequantized to bfloat16, so the adapter learns on the
exact values vLLM serves; transformers dequantizes the checkpoint at load time
(measured: 155 s on CPU, 32.19 B parameters). Parity check before training: on 8 prompts
built from dataset rows, the dequantized model in transformers and the QAT model in vLLM
must agree on the greedy next token at no fewer than 99% of the last 64 positions of the
prompts, and the log-probabilities of agreeing tokens must differ by at most 0.05 on
average; different kernels may swap near-tied tokens, so exact agreement is not required.
If the check does not pass, the fallback is the official unquantized QAT checkpoint
(about 63 GB), downloaded through a signed URL, with the same parity check reported but
not required.

## Rendering and loss mask

Rows are rendered with the model's own `chat_template.jinja`, the template vLLM uses for
scoring, with the row's `tools` and the request's template argument `enable_thinking:
true`. Assistant tool-call arguments are parsed from JSON strings into objects before
rendering, as vLLM does. Within one context the template keeps earlier thoughts of
tool-calling assistant turns and renders the whole agent episode after the task message
as one model turn, so a row is one training sequence.

The trained tokens of an assistant message at index `i ≥ loss_from` are exactly the text
the model generated at that step: the rendering of `messages[:i + 1]` minus the rendering
of `messages[:i]` with the generation prompt. That span includes thoughts, tool calls,
final text and the end marker that stops generation. A row is used only if each such
rendering is a prefix of the full rendering and the sequence fits 32,768 tokens;
otherwise it is skipped and counted. System and task text, tool results, summaries given
as context and retained events before `loss_from` are never trained.

The template does not render the reasoning of a text-only reply (a final answer or a
summary), while the model generates one as `<|channel>thought\n` + reasoning +
`<channel|>` + text. Since compact-v2 (commit `1b75ccd`), a text-only reply that ends its
row is trained with its stored reasoning inserted in exactly that form, and an assistant
turn without stored reasoning is not trained. Text-only replies always end their row in
the pilot-v2 data. compact-v1 trained those replies from their first visible token and
learned to skip thinking before them (see [Result](#result)).

## Training

- LoRA rank 16, alpha 32, dropout 0.05, on the `q_proj`, `k_proj`, `v_proj`, `o_proj`,
  `gate_proj`, `up_proj` and `down_proj` modules of the language model only; the vision
  tower, which has modules of the same names, and other non-language modules are
  untouched.
- 3 epochs, learning rate 1e-4 with cosine decay and 5% warmup, effective batch of 8 rows
  by gradient accumulation, bfloat16, gradient checkpointing, seed 20261012.
- The model is split across GPUs 6 and 7 (see the memory rule below). The loss is
  computed only at trained positions, with the model's final logit soft-capping (30), so
  the 262,144-token vocabulary never materializes logits for a whole sequence.
- A separate virtual environment holds PEFT and the training dependencies, pinned like
  `runtime/eval.lock`; the evaluation environment `.venv-eval` is never modified.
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

Held-out tasks come from the same SWE-rebench-V2 revision through the traces selection
(same filters, cv_v2 and public repositories excluded), with three further rules: every
repository of the 300 pilot tasks is excluded, so no evaluated repository was ever seen
in training or sampled for it; at most two tasks per repository; and the sample rank uses
the salt `lora-signal-heldout-v1`. 200 tasks are selected, pulled and gated exactly like
the pilot; every gate-passed task is evaluated.

Two submission packages differ only in the adapter: the control is the exp331 package
unchanged; the candidate adds `adapters/compact-v1/` and `adapter: compact-v1` in
`agent.yaml`. Each arm runs once per task with the bounded profile of the traces pipeline:
official ADK harness, Docker task containers, 360-second virtual L4 budget, 40 tools,
60 turns, 60-second commands and context 32,768. Patches are verified with the hidden
tests as in the pilot.

Both arms run at the same time on the same two TP1 vLLM servers on GPUs 6 and 7. Every
server has LoRA enabled with the competition settings (`max_loras=8`,
`max_lora_rank=128`); control requests use the base model name and candidate requests
the adapter name. The traces pipeline gains this: `serve` can load the adapters of a
submission package, and a rollout registers the package's adapters as models so
`adapter: <name>` resolves to them.

Reported per arm: resolved tasks, timeouts, virtual L4 seconds, tool calls, output tokens
and summarization requests per task. Reported between arms: tasks gained and lost, and a
repository-cluster bootstrap of the difference in resolved tasks (2,000 replicates, seed
548, as in the team's study analysis).

Decision rule, fixed before the run, with `n` gate-passed tasks:

- candidate − control ≥ +5% of `n` and the bootstrap 95% interval excludes zero: signal;
  next are cv_v2 with the full kit, repeats and a LoRA serving check on L4 hardware;
- difference within ±5% of `n`: no detectable effect; more data or a stronger teacher
  comes before more training;
- candidate − control ≤ −5% of `n`: the adapter hurts; the cause is analysed before any
  further training.

## Experiments and resources

The training run and the evaluation are registered as two
[experiment_v2](../../../skills/gemma4-developer-agent/experiments.md) runs on branch
`msm1rnov/compact-traces`. Only GPUs 6 and 7 are used. Another user's process on them is
never stopped; memory limits leave room for it instead. Each stage reads the free memory
of both GPUs before it starts: training splits the layers unevenly so each GPU keeps at
least 6 GB free, and vLLM uses at most the free memory minus 4 GB as its memory fraction
(0.90 when the GPU is empty). A stage that cannot fit stops with the measured numbers.
Expected use: about one hour of training and two to three hours of evaluation; pulling
the held-out images runs before, without GPUs.

## Code layout

| Path | Responsibility |
|---|---|
| `src/gemma4_agent/training/data.py` | Row rendering, trained spans and token masks |
| `src/gemma4_agent/training/weights.py` | Dequantization, GPU memory budget and the parity check |
| `src/gemma4_agent/training/train.py` | LoRA training loop with sliced loss |
| `src/gemma4_agent/training/adapter.py` | Adapter format checks and the zero adapter |
| `src/gemma4_agent/training/compare.py` | Paired comparison and bootstrap |
| `src/gemma4_agent/traces/tasks.py` | Held-out selection rules |
| `src/gemma4_agent/traces/serving.py` | LoRA serving and per-GPU memory fractions |
| `src/gemma4_agent/traces/harness.py` | Adapter model registration in a rollout |
| `scripts/training/run.py` | CLI entry point |
| `tests/training/` | Offline behavioral tests |
| `src/gemma4_agent/training/compact-v1/` | Training log, examples summary, parity, zero-adapter and format checks |
| `src/gemma4_agent/training/heldout-v1/` | Report and metrics of the held-out comparison |

## Testing

Tests are written before the code they cover and run offline. Rendering and masks are
tested with a small template that reproduces the real template's model-turn, thinking
and tool-call structure; the real template is exercised in the server checks above.
Adapter checks are tested on small safetensors files. Held-out selection, LoRA serving
options, adapter registration and the paired comparison are tested with fakes, keeping
the pilot's defaults unchanged. `make check` passes before every commit.

## Risks

- The data is small and mostly bounded runs that already fit (79 of 109 accepted
  trajectories are native), so the effect may be smaller than the noise of one run per
  arm.
- Held-out tasks come from the same dataset and environment as the training data, so a
  gain may be larger here than on cv_v2; the numbers are not comparable with the team's
  cv_v2 results.
- LoRA serving on L4 is reported to shrink the KV cache; the virtual L4 clock does not
  model it, so a positive result still needs a hardware check.
- compact-v1 trained summary and final-reply spans from their first visible token and
  suppressed reasoning before text replies (experiment 356); compact-v2 restores the
  generated thought. The template still renders tool-call thoughts with one extra newline
  before `<channel|>` compared with generation, a format-only difference left in place.

## Result

Experiments [355](../../../experiments/2026-10-12_355_compact-lora-train/experiment.md)
(training) and [356](../../../experiments/2026-10-12_356_compact-lora-heldout/experiment.md)
(evaluation), run on 2026-10-12.

Training used all 217 rows (455,858 trained tokens). The dequantized model agreed with the
served QAT model on 509 of 512 greedy tokens (mean log-probability difference 0.006), so no
fallback checkpoint was needed. Three epochs took 4.4 hours on GPUs 6 and 7 and lowered the
mean step loss from 0.230 to 0.125. The adapter (rank 16, 490 MB) passes the competition
checks, a zeroed copy reproduces the base model's greedy completions on 8 of 8 prompts, and
LoRA serving costs 0.5% of the KV cache on an H100 (54,416 to 54,144 tokens).

Held-out evaluation: 161 of the 200 selected tasks passed the gate and finished in both arms.

| Arm | Resolved | Timeouts | L4 s median | Output tokens median |
|---|---:|---:|---:|---:|
| Control (exp331 package) | 51 | 34 | 194.1 | 5,956 |
| Candidate (+ compact-v1) | 49 | 26 | 189.3 | 5,336 |

The candidate gained 5 tasks and lost 7 (net −2); the repository-cluster 95% interval is −10
to +5. Under the decision rule this is no detectable effect, recorded as `inconclusive`: the
adapter is not a submission candidate. Report: [heldout-v1/report.md](heldout-v1/report.md).

Not registered before the run: the adapter learned to skip thinking before text replies.
With it, 1 of 138 final replies and 6 of 144 compaction summaries carried reasoning,
against 131 of 131 and 116 of 130 without it, and the median summary fell from 781 to 312
tokens; tool-call turns kept their reasoning ([audit](heldout-v1/reasoning-audit.json):
responses with a non-empty `reasoning` field, by request kind and finish reason). This is
consistent with the mask described in [Rendering and loss mask](#rendering-and-loss-mask),
though no ablation separates it from other effects. It likely explains much of the lower
output-token count (fewer on 95 of 161 tasks, sign test p = 0.027, uncorrected for four
post-hoc tests) and possibly the fewer timeouts (11 against 19 discordant tasks, p = 0.20).

Deviations from the design: the vLLM side of the parity check asks one completion per
compared position instead of `prompt_logprobs`, which allocated full-vocabulary logits for
whole prompts and ran out of memory beside another process; the loss is computed in chunks
of 1,024 positions with recomputed logits; PEFT is 0.20.0, the first release after
transformers 5.13.1. Next: any further training on these traces must first fix the summary
and final-reply spans; per the decision rule, more data or a stronger teacher comes before
more training.

Evidence files: [compact-v1/](compact-v1/) (training log, examples summary, parity,
zero-adapter and format checks) and [heldout-v1/](heldout-v1/) (report, metrics, reasoning
audit).

### compact-v2: reply mask fixed

Experiments [360](../../../experiments/2026-10-14_360_compact-lora-v2-train/experiment.md)
(training) and [361](../../../experiments/2026-10-14_361_compact-lora-v2-heldout/experiment.md)
(evaluation), run on 2026-10-14 with the mask described in
[Rendering and loss mask](#rendering-and-loss-mask) and the corrected schedule ends; data,
hyperparameters and seed as compact-v1. Training used 211 rows (475,141 trained tokens) and
lowered the mean step loss from 0.176 to 0.114 over three epochs.

| Arm | Resolved | Timeouts | Final replies with reasoning | Summaries with reasoning |
|---|---:|---:|---:|---:|
| Control (exp331 package, run again) | 54 | 31 | 132 / 132 | 120 / 136 |
| Candidate (+ compact-v2) | 51 | 27 | 135 / 135 | 132 / 132 |

The candidate gained 6 tasks and lost 9 (net −3; interval −11 to +5): no detectable effect,
recorded as `inconclusive`; the interval does not exclude a gain of up to about 5 tasks. One
pair of control runs, 356 and 361, differs by 3 tasks (interval −4 to +10), so a difference
of this size is within the run-to-run variation of one rollout per task. The registered
reasoning check passed: after the fix the adapter reasoned before text replies again. Not
registered: it wrote shorter thoughts on tool-call turns (median 114 against 153 characters)
and fewer output tokens on 100 of 161 tasks (sign test p = 0.003, uncorrected). After
training on the pilot-v2 traces Gemma wrote more briefly, with no detectable gain in resolved
tasks; more data or a stronger teacher comes before more training. Evidence: [compact-v2/](compact-v2/) and [heldout-v2/](heldout-v2/).

## Reproduce

Commands of the run on the GPU server, from the repository root (the run copied the epoch-3
adapter's two files to a separate directory first); `T` is a work directory and
`M=models/gemma-4-31b-it-qat-w4a16-ct`. The plan's Tasks 10 and 11
([lora-plan.md](lora-plan.md)) list the full sequence with expected outputs.

```bash
uv venv .venv-train --python 3.12
uv pip sync runtime/training.lock --python .venv-train/bin/python --torch-backend cu128
TR="env PYTHONPATH=src:. .venv-train/bin/python -m scripts.training.run"
EV="env PYTHONPATH=src:. .venv-eval/bin/python -m scripts.traces.run"
$TR examples --dataset DATASET.jsonl --model-dir $M --output $T/examples.jsonl
$TR parity-reference --model-dir $M --examples $T/examples.jsonl --gpus 6,7 --output $T/parity-reference.json
$EV serve --campaign $T/serve-base --gpus 6,7 --base-port 8610   # stop with SIGTERM after the next command
$TR parity-served --examples $T/examples.jsonl --port 8610 --output $T/parity-served.json
$TR parity-compare --reference $T/parity-reference.json --served $T/parity-served.json --output $T/parity.json
$TR train --model-dir $M --examples $T/examples.jsonl --output $T/run --gpus 6,7
$TR check-adapter --adapter $T/run/epoch-3
$TR zero-adapter --source $T/run/epoch-3 --target $T/zero
$TR package --control CONTROL_PACKAGE --adapter $T/zero --output $T/pkg-zero --name compact-v2
$EV serve --campaign $T/serve-zero --gpus 6,7 --base-port 8600 --adapters-from $T/pkg-zero
$TR same-completions --examples $T/examples.jsonl --port 8600 --prompts 8 --tokens 64 --models gemma-4-31b-it-qat-w4a16-ct,compact-v2 --output $T/zero-check.json
$TR package --control CONTROL_PACKAGE --adapter $T/run/epoch-3 --output $T/pkg-candidate --name compact-v2
$EV serve --campaign $T/serve-candidate --gpus 6,7 --base-port 8600 --adapters-from $T/pkg-candidate
$EV rollout --campaign CONTROL_CAMPAIGN --submission CONTROL_PACKAGE --unbounded-samples 0 --workers 12
$EV rollout --campaign ADAPTER_CAMPAIGN --submission $T/pkg-candidate --unbounded-samples 0 --workers 12
$TR compare --control CONTROL_CAMPAIGN --candidate ADAPTER_CAMPAIGN --output $T/heldout-report
```

Both rollouts run at the same time against the candidate servers; the held-out campaigns
come from `$EV select --rows data/swe-rebench-v2/train.parquet --revision
10483de0f50fe5da545942705a76c6150171af7f --campaign CONTROL_CAMPAIGN --size 200 --per-repo 2
--salt lora-signal-heldout-v1 --exclude-campaign PILOT_CAMPAIGN`, then `pull` and `gate`, with
the campaign files and gate results copied to the adapter campaign. The comparison tool
labels the registered no-effect band `no_effect`; the experiment records it as `inconclusive`.

