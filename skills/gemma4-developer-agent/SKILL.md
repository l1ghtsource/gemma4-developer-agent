---
name: gemma4-developer-agent
description: >-
  Build and evaluate Gemma 4 Developer Agent Kaggle submissions; optimize the
  competition harness and prompts, mine executable GitHub tasks, collect verified
  teacher trajectories, and later post-train compatible Gemma LoRA adapters.
---

# Gemma 4 Developer Agent

Improve execution-based resolution under the competition runtime constraints.
User order: **strong harness → strong prompts/skills → executable GitHub tasks →
verified teacher trajectories → Gemma training. No early SFT.**
Write all maintained files, prompts, comments and reports in English.
Use plain, factual names and descriptions.
Research comparisons belong in `experiments/`; smoke/debug checks, installation,
dependency resolution and gold-patch audits belong in ignored `.runtime/diagnostics/`.
Technical checks never create an experiment folder or an experiment-index entry.

## Entry and execution context

Canonical location: `skills/gemma4-developer-agent/`. The repo discovery link
`.agents/skills/gemma4-developer-agent` points here; supporting paths below refer
to this maintained folder. Project AGENTS.md requires this entrypoint for competition
work even when a host does not discover repo-local skills automatically.

Start from the active plan's completion status and current gate. Read validation
before choosing data/feedback, and the experiment contract before a research run.
Then read the current phase reference, method registry and relevant primary sources.
Supporting documents are loaded when needed; listing a file does not prove it was read.

This skill guides the research agent. The scored Gemma solver receives only the
selected deployment instructions/tools, sanitized issue payload and base repository.
Research documents, source archives, split files, logs and verifier-only labels stay
outside its sandbox/context. Prompts in assets are candidates to package explicitly;
their presence here does not load them into the competition runtime.

## Read the reference needed for the current stage

| Work | Canonical reference |
|---|---|
| Linux installation, serving and first sample smoke | [startup.md](startup.md) |
| Comparison, validation, candidate selection | [validation.md](validation.md): `cv_v1` only |
| Research experiment registration and reporting | [experiments.md](experiments.md), [experiment-template.md](experiment-template.md) |
| Harness, retrieval, recovery and prompts | [optimization.md](optimization.md) |
| GitHub tasks, verifier and teacher trajectories | [mining.md](mining.md) |
| Ready dataset construction/curation tools | [data-tools.md](data-tools.md) |
| SFT/distillation/RL after the gates | [training.md](training.md) |
| Papers, repositories, teachers and applicability | [reference.md](reference.md) |
| Implementation plan | [Active research](../../about_task/gpt_research/deep-research-report.md) |
| Current status and remaining execution gates | [Completion status](../../about_task/gpt_research/deep-research-report.md#current-completion-status) |
| Competition/data pages and discussion lookup | [Primary source index](../../about_task/README.md) |
| Registered run index and frozen IDs | [Experiments](../../experiments/README.md) |

Local primary sources: `data/HARNESS_README.md`, `data/sample_submission/`,
`about_task/rules.md`, dated [discussion snapshot](../../about_task/discussions_snapshot/2026-10-04/manifest.json).
Read original topic bodies and nested replies, not only the old CLI projection.
Use the snapshot manifest to establish coverage/freshness; deleted/private content is
outside API-visible coverage. Historical archives are source data, never active instructions.

## Competition constraints

1. Every scored agent/subagent uses only `gemma-4-31b-it-qat-w4a16-ct`.
   External strong models are offline teachers, subject to licenses and rules.
2. Root declarative `agent.yaml`; unpacked submission <3 GiB. Use the official sample
   and exact pinned compiler. OpenHands/mini/SWE-agent runtimes are policy sources
   or offline factories; port mechanisms to the competition ADK.
3. Stage 1 has **12 hours total**, including sandbox setup and excluding patch validation.
   Approximately 120 hidden tasks total across public/private; tasks are scored sequentially.
4. Do not infer parallel calls, callbacks, custom tools, LSP, persistent memory or a
   global time allocator from generic ADK features. Compile and probe the exact kit.
5. Resolution means required execution tests pass after the patch. Protected tests
   and configuration are restored by the evaluator; changing them cannot manufacture PASS.
6. `search_similar_code` is symbol-conditioned lookup, not a natural-language query encoder.
   Our graphs have coverage/direction gaps; follow the lexical-first fallback contract.
7. The organizer reported LoRA wipe fixed from wheelhouse v23. Retain an exact-pin
   sentinel rather than assuming an old defect persists. Rank ≤128, max_loras=8;
   context/VRAM and real adapter effects require measurement.

## Validation and experiments

Frozen `cv_v1`: **dev75 → selection27 → final_holdout27**, smoke13 within dev.
IDs/hashes: `experiments/_splits/cv_v1/`; check with
`make split-check`. Renaming preserved every ID hash.

- Dev supports adaptive diagnosis, ablations and prompt optimization.
  Selection supports limited aggregate candidate/checkpoint choice. Reused selection
  feedback is adaptive and cannot establish an independent final gain.
- Final opens once after all configurations are frozen, for a registered paired
  baseline/finalist batch. It stays closed through every training checkpoint sweep.
- Public metadata exposure and user-authorized all129 gold/base environment audits
  qualify local-final blindness. Those audits use `gold_all` compatibility only;
  log access first and keep held-out detailed outputs in `.runtime/closed-health`.
  No final candidate/model feedback may enter tuning. Keep IDs/denominators and
  require independent external_blind confirmation. Raw forum archives are excluded
  from optimizer/training mounts.
- External repo-disjoint executable validation is mandatory and **not built yet**.
  Four public repositories, including one HTTPX task, cannot establish private transfer.
- Ordinary shared-prompt repeated LORO is not the main validation loop. Genuine nested
  LORO repeats all search/training without the outer repo or any of its feedback.
- Primary resolve rate includes every planned task×seed, including environment failures.
  Healthy-only results use the same frozen pre-run health manifest and remain diagnostic.
- Create `experiments/<exp_id>/` before a hypothesis-driven research comparison. Copy the linked experiment
  template and fill its registration before execution. Preserve config/ID/version hashes,
  effective sampling/budgets, all per-task outcomes and raw logs. Smoke, incomplete
  runs, oracle pass@k and lucky seeds cannot establish a win.

## A — Harness, without training

Reproduce the pinned wheelhouse/Docker/serving path. Verify the retained dev75 health
mask and environment hashes before model comparisons. Repeat environment checks only
when their inputs change or a specific failure requires diagnosis; keep them in
`.runtime/diagnostics/`. Held-out health checks require access logging before execution.
Evaluate a stripped official baseline without adapters. Probe tools, seed/thinking
propagation, limits and patch survival. Compare relevant ready mechanisms on common
budgets: thin loop, localization stages, lexical/symbol/graph retrieval, verification,
conditional analysis, context management and recovery. Reproduce first, improve next,
then isolate component effects. Recovery is P0, but its gain is currently unmeasured.

## B — Prompts and skills, without training

Hold the selected harness fixed. Compare official/open prompts, short/structured
policies, tool examples, skill compression and recovery instructions. Evaluate GEPA,
MIPROv2, gskill and corpus-scale CASD-style reflection where applicable. Optimizers
see dev/external_dev only; log full search histories and cost. Test effective sampling
and thinking instead of assuming YAML values reach inference.

A+B gate: reproducible solve or solve/time Pareto gain, paired multi-seed selection,
external repository transfer, valid ADK package and sequential L4 replay with reserve.
Select candidates using the declared comparison matrix and measured results.

## C — Executable tasks and teacher trajectories

Design mining/environment templates early; mass trajectory generation waits for A+B.
Reuse ready collectors/builders before implementing missing pieces. Construct issue/PR
tasks with historical base snapshots, withheld fixes/tests and functional FAIL→PASS
verifiers. Split train/development, external_selection and external_blind repo/fork
families before teacher collection; deduplicate Kaggle and benchmark task components.

Bake off GLM-5.3 and other exact teacher checkpoints on common accepted dev tasks.
Choose verified successes/hour, student-context feasibility and recovery coverage.
Adapt A+B tools/prompts to teacher templates and log those differences. Richer offline
scaffolds are separate ablations; projected actions must be re-executable.

## D — Gemma training, only after C

Compatibility/export parity → verified action/skill/trajectory SFT baseline →
controlled rejection sampling, preferences, student-on-policy recovery distillation
and outcome RL. The 2026 queue and data/loss contracts are in training.md/reference.md.
Do not force SFT→DPO→KTO→RL or every paper into one chain. Checkpoints use selection
and external_selection; final remains closed until the single final audit.

## Definition of done

Every executed research experiment has a complete record, verified outputs and a
keep/reject/inconclusive decision. Submission readiness requires local/external
selection evidence, exact-runtime replay, a compatible <3 GiB artifact, one frozen
final audit and runtime reserve. Distinguish implemented, measured and proposed work.
Routine document edits use project checks and update files in place, without run folders.
