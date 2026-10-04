---
name: gemma4-developer-agent
description: >-
  End-to-end agent workflow for Google's Gemma 4 Developer Agent Kaggle
  competition (slug: gemma-4-developer-agent). Use when researching the
  competition, building ADK agent.yaml submissions, local swegemma eval,
  LoRA/post-training plans, graph-tool usage, or packaging submission.zip.
---

# Gemma 4 Developer Agent — Competition Skill

This `SKILL.md` is the **operational workflow**.  
Research docs below are **idea libraries only** — pick sources to study, do not execute them as a full plan:

- Ideas / papers / harness index: [`reference.md`](./reference.md)
- Long research dump: [`about_task/gpt_research/deep-research-report.md`](../../about_task/gpt_research/deep-research-report.md)

### Local corpus already in the repo

| Path | What |
|---|---|
| [`about_task/discussions/`](../../about_task/discussions/) | Full dump of **~109** competition forum threads (`topic.md` / `messages.md` / json per topic). Index: [`about_task/discussions_index.md`](../../about_task/discussions_index.md). Use for harness bugs, LoRA/vLLM, CV↔LB, gold-patch env issues — not as a solution plan. |
| [`data/sample_submission/`](../../data/sample_submission/) | Official baseline ADK layout: `agent.yaml`, `eval_config.yaml`, `prompts/`, `sub_agents/code_analyzer.yaml`, `configs/sampling.yaml`, optional `adapters/`. **Copy exact YAML / AgentTool syntax from here** when building a submission. |
| `about_task/overview.md`, `about_task/data-description.md` | Competition pages (CLI-fetched) |
| `data/HARNESS_README.md` | swegemma / adk-submission / tools / budgets |
| `data/tasks.jsonl`, `data/graphs/`, `data/embeddings/`, `data/snapshots/` | Public tasks + assets for local eval |
| [`experiments/`](../../experiments/) | **All** local runs: per-exp MD + metrics + logs (see Validation & Experiments below) |

When unsure about submission shape → open `data/sample_submission/agent.yaml` first.  
When unsure about runtime quirks → search `about_task/discussions_index.md`, then read the matching folder under `about_task/discussions/`.

## Goal

Ship a **prompt-only competitive ADK agent** first, validated via smoke → LORO-dev → final holdout, then improve prompts/skills, then (later) collect **execution-verified teacher traces** and post-train Gemma LoRAs.

**Every claim must come from a logged experiment** under `experiments/<exp_id>/` — harness/prompts on **LORO-dev**, ship/train on **final_holdout**; no vibes.

Core hypothesis from the research report:

> Gold comes from Gemma that picks the right 10–20 tool calls and a minimal verified patch — not from maximal CoT or a swarm of subagents.

Order of work (do not invert):

1. **Agent harness / pipeline** (no training)
2. **Prompt + skill tuning** (no training)
3. **Teacher traces → SFT → DPO/KTO → optional RL**

## Hard Constraints (do not violate)

1. Base model for every agent/subagent: `gemma-4-31b-it-qat-w4a16-ct` only.
2. Submission is declarative: root `agent.yaml` in `submission.zip` — no arbitrary `agent.py` imports.
3. Tools: harness tools + `agent_tool` subagents + ADK `skills/` only.
4. Wall budget: **12h for all tasks** (~6 min/task if ~120 hidden). Validation time is excluded.
5. Score = PASS/FAIL on hidden tests after patch apply — not patch similarity.
6. Do **not** train or attach LoRA until a **sentinel adapter** proves the competition vLLM actually applies it (community reports of silent wipe).
7. Never tune harness/prompts on the locked **final holdout**; never train models on it either.
8. Do not edit tests to force green; patch production code only.
9. **Always validate honestly** in the **unified experiment format** below; never skip logging.

## Validation & Experiments (mandatory)

Every agent iteration (harness change, prompt, skill, sampling, analyzer, adapter, teacher setting) is an **experiment**. No exception for “quick smoke” that later becomes a claim — if you cite a number, it must exist in `experiments/<exp_id>/`.

### Split protocol `cv_v1` (harness + prompts)

Two-level design — compute is available (e.g. multi-H200); prefer honesty over a cheap single holdout.

```text
all public tasks
├── final_holdout  (~20% temporal per repo)     ← SHIP GATE ONLY; never tune on it
└── dev            (~80% remainder)
    ├── smoke      (small stratified subset)  ← harness debug / obvious breakage
    └── LORO       leave-one-repo-out folds   ← PRIMARY for prompt/harness keep/reject
         fold_<repo>: test = that repo ∩ dev; train = other repos ∩ dev
```

**Build once** under `experiments/_splits/cv_v1/` (see that README). Do not mutate lists mid-campaign; cut `cv_v2` if the protocol must change.

| Stage | What you run | Used for |
|---|---|---|
| `smoke` | ~10–20 tasks from `dev`, stratified by repo | Harness wiring, gold-patch env, crash checks — **not** keep/reject |
| `loro` | Full leave-one-repo-out on `dev` (4 folds: fastapi / rich / requests / httpx) | **Primary** ablation score for harness + prompts |
| `final_holdout` | Temporal last ~20% per repo | **Ship gate only** after a LORO winner; also later train holdout |

**LORO honesty:** fix config A vs B *before* the run → evaluate all folds → report mean± (and per-repo fold rates). Do **not** edit prompts from fold-`R` failures and re-report the same CV as if fresh. Iterate only between full LORO experiments (or on smoke for infra bugs).

**Phase C (model train):** train/SFT only on `dev` (optionally nested splits inside `dev`); always reserve `final_holdout` as the long-train holdout. Prompt-era LORO numbers are not a substitute for a post-train holdout pass.

### Honesty rules

1. **Right score for the claim.** Smoke ≠ LORO ≠ final_holdout. Keep/reject harness/prompts on **LORO-dev**. Ship / post-train claims need **final_holdout**.
2. **One intentional change per experiment** vs `parent_exp` (or declare baseline). Bundled edits → `inconclusive` for causal claims.
3. **Same eval protocol** across compared runs: same `split_id` + `eval_protocol`, task ids, harness/docker/wheelhouse, model id, seed(s), timeouts, tool caps. Any drift → document and treat comparison as soft.
4. **Score = execution PASS/FAIL** after patch apply — not patch similarity, not vibe.
5. **Separate env failures.** Gold-patch / missing-wheel / sandbox bugs → `n_env_error`; do not silently fold into resolve_rate (state denom policy in `experiment.md`).
6. **No final_holdout leakage.** Never read `final_holdout` patches / test_patches / failure traces to edit prompts, skills, or train data.
7. **No LORO peek-cheat.** Do not mine per-fold failures to rewrite the candidate and then cite that same LORO run as unbiased.
8. **No cherry-picking.** Full protocol set for that stage. Subsets only as `smoke` or a new exp that names the subset.
9. **Seeds.** ≥2 seeds on LORO finalists before holdout; always record seeds in `metrics.json`.
10. **Incomplete runs.** `status: aborted`, `incomplete: true` — do not promote partial resolve_rate as a win.

### Unified directory layout

```text
experiments/
├── README.md
├── _splits/
│   └── cv_v1/
│       ├── README.md
│       ├── final_holdout_ids.txt
│       ├── dev_ids.txt
│       ├── smoke_ids.txt
│       └── loro/
│           ├── fold_fastapi/{train_ids.txt,test_ids.txt}
│           ├── fold_rich/{train_ids.txt,test_ids.txt}
│           ├── fold_requests/{train_ids.txt,test_ids.txt}
│           └── fold_httpx/{train_ids.txt,test_ids.txt}
└── YYYY-MM-DD_NNN_short-slug/
    ├── experiment.md
    ├── metrics.json
    ├── metrics_by_fold.json          # required when eval_protocol=loro
    ├── per_task.jsonl
    ├── config/
    ├── logs/
    └── splits/                       # copy of ids used THIS run
        ├── protocol.txt              # smoke | loro | final_holdout
        └── ...
```

`exp_id` format: `YYYY-MM-DD_NNN_short-slug` (UTC date, zero-padded sequence that day, kebab slug).

Copy [`experiment-template.md`](./experiment-template.md) → `experiments/<exp_id>/experiment.md` and fill it **before** keep/reject.

### `metrics.json` schema (required keys)

```json
{
  "exp_id": "2026-10-04_001_baseline-prompt-v0",
  "parent_exp": null,
  "phase": "A",
  "status": "done",
  "incomplete": false,
  "split_id": "cv_v1",
  "eval_protocol": "smoke|loro|final_holdout",
  "n_eval": 0,
  "n_solved": 0,
  "resolve_rate": 0.0,
  "resolve_rate_mean_folds": null,
  "resolve_rate_std_folds": null,
  "n_no_patch": 0,
  "n_invalid_patch": 0,
  "n_timeout": 0,
  "n_env_error": 0,
  "env_error_excluded_from_denom": true,
  "median_wall_s": 0.0,
  "p90_wall_s": 0.0,
  "mean_tool_calls": 0.0,
  "median_tool_calls": 0.0,
  "seeds": [0],
  "model": "gemma-4-31b-it-qat-w4a16-ct",
  "harness": {"name": "swegemma", "version_or_commit": "", "docker_image": ""},
  "git_commit": "",
  "started_at_utc": "",
  "finished_at_utc": "",
  "decision": "keep|reject|inconclusive|baseline",
  "decision_reason": ""
}
```

For `eval_protocol=loro`: `resolve_rate` = micro-average over all dev test tasks (each task once across folds); also fill `resolve_rate_mean_folds` / `resolve_rate_std_folds` and `metrics_by_fold.json`.

### `metrics_by_fold.json` (LORO)

```json
{
  "folds": [
    {
      "fold_id": "fold_fastapi",
      "test_repo": "fastapi",
      "n_eval": 0,
      "n_solved": 0,
      "resolve_rate": 0.0,
      "median_wall_s": 0.0
    }
  ]
}
```

### `per_task.jsonl` schema (one line per task)

```json
{
  "instance_id": "",
  "repo": "",
  "fold_id": "fold_fastapi|smoke|final_holdout",
  "seed": 0,
  "resolved": false,
  "outcome": "pass|fail|no_patch|invalid_patch|timeout|env_error",
  "wall_s": 0.0,
  "n_tool_calls": 0,
  "failure_bucket": "none|bad_localization|right_file_wrong_patch|tool_loop|context_blowup|timeout|env_error|other",
  "log_path": "logs/<instance_id>.log"
}
```

### `experiments/README.md` index

| exp_id | phase | protocol | parent | resolve_rate | median_wall_s | decision | one-line change |
|---|---|---|---|---:|---:|---|---|

### Agent behavior when running experiments

When acting under this skill you **must**:

1. Create `experiments/<exp_id>/` **before** the eval run (`planned` → `running`).
2. Snapshot configs into `config/`; copy the protocol id lists into `splits/`; set `eval_protocol`.
3. Stream harness output into `logs/`; never discard.
4. Write `per_task.jsonl` + `metrics.json` (+ `metrics_by_fold.json` for LORO) from artifacts only.
5. Fill `experiment.md` (honesty checklist, vs parent, failure taxonomy, decision).
6. Update `experiments/README.md` index.
7. Keep/reject harness/prompts only on **LORO**; run **final_holdout** only for ship-gate / post-train.
8. Only then recommend shipping / next ablation.

If validation cannot be completed honestly → `status: invalid` or `aborted`; **do not** claim improvement.

## Recommended Agent Stack

Thin root + conditional analyzer (not a swarm). Inspired by Agentless (localize→repair→validate), SWE-agent (ACI/tool UX), RepoGraph (structure), Repoformer (selective retrieval), Kimi-Dev (skill priors before agentic adaptation).

```text
submission/
├── agent.yaml                 # root coder, gemma-4-31b-it-qat-w4a16-ct
├── eval_config.yaml           # per-task timeouts / tool / turn caps
├── configs/sampling.yaml      # low-T root; near-0 analyzer
├── prompts/
│   ├── system.md              # compact operating policy (no long CoT)
│   └── analyzer.md            # read-only root-cause report schema
├── sub_agents/
│   └── code_analyzer.yaml     # AgentTool; call ONLY on hard/ambiguous tasks
├── skills/
│   ├── repo_navigation/       # repo_summary, find_tests, changed_symbols
│   ├── verification/          # fast_pytest, diff_guard, import_smoke
│   └── patch_review/          # bug_patterns.md resources
└── adapters/                  # EMPTY until LoRA sentinel passes
```

**Root tools:** `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `search_similar_code`, `get_code_neighbors`, `get_code_subgraph`.

**Analyzer tools:** read + search + graph only — never edit.

**Pipeline (per task):**

```text
triage → lexical+semantic localize
      → (optional) analyzer / graph expand
      → read slices → cheap repro if available
      → minimal edit → targeted test
      → (budget) cheap regression → diff_guard → submit_patch
```

**Retrieval fusion (heuristic):** lexical `rg` + 1–2 `search_similar_code` → neighbors on top 2–4 → optional subgraph → read only those slices. Cap semantic search — it blows context.

**Dynamic budget classes:** A easy 2–3m · B medium 5–6m · C hard 8–12m · D hopeless early exit. Call `get_status` after major phases; unused easy budget feeds the hard tail.

Copy exact YAML/`AgentTool` syntax from `data/sample_submission/` + `data/HARNESS_README.md` — generic ADK docs are not the competition compiler.

Prompts, **top harnesses, papers, metrics, and repo links**: [`reference.md`](./reference.md).

## Top Workflow

### Phase A — Agent pipeline without training (P0)

Goal: reproducible local eval + competitive **prompt-only** `submission.zip`.

1. **Harness**
   - Build sandbox from `data/docker/`; use host wheelhouse / `swegemma` as documented in discussions + `HARNESS_README.md`.
   - Gold-patch smoke on a small stratified slice (FastAPI/Rich/Requests). Document env fails separately (missing wheels ≠ agent fail).
2. **Locked splits (`cv_v1`)**
   - Generate `final_holdout` / `dev` / `smoke` / LORO folds under `experiments/_splits/cv_v1/`. Never tune on `final_holdout`.
3. **Baseline package**
   - Start from `data/sample_submission/`; strip LoRAs; ship `baseline_no_lora.zip`.
4. **Implement pipeline ablations (measure each on LORO-dev):**
   - prompt v0 only
   - + lexical search policy
   - + graph / semantic (selective)
   - + conditional analyzer
   - + verification/navigation skills
5. **Metrics table (required):** LORO micro resolve_rate + mean± folds; invalid/no_patch; median/p90 s; tool calls. Prefer McNemar / bootstrap over “+2 tasks one seed”.
6. **Gate to Phase B:** harness green on smoke, splits locked, ≥1 ablation beats prompt-v0 on **LORO** without exploding runtime.

### Phase B — Prompt & skill tuning (still no training)

Goal: squeeze solve rate and wall-time from the fixed base model.

1. Keep root prompt **short**: TRIAGE → LOCALIZE → TESTS AS EVIDENCE → MINIMAL PATCH → VERIFY → RECOVER → MANAGE TIME → `submit_patch` (see `reference.md`).
2. Analyzer returns only structured fields (`ROOT_CAUSE`, `PRIMARY_SYMBOLS`, …) — context compressor, not second coder.
3. Tune skills so scripts **replace** model turns (find tests, diff guard), not add ceremony.
4. Sampling: analyzer T≈0–0.1; root T≈0.15–0.3. No long plans between tools.
5. Kill analyzer-on-every-task if it doesn’t buy stable **LORO** wins or burns budget.
6. Track failure clusters: bad localization · wrong patch after right file · tool loops · context blowups · timeouts.
7. **Gate to Phase C:** LORO winner + multi-seed; optional `final_holdout` smoke-gate before train; failure taxonomy; competition packaging.

### Phase C — Teacher traces, then Gemma post-training (later)

Do not start here. When Phase B is strong:

1. **Trace factory** on verified executable tasks (Kaggle public hold-in + SWE-Gym / R2E / mined PRs with fail→pass checks).
2. **Teachers:** pick from idea list in [`reference.md` §3](./reference.md) (≤1T): bulk Qwen3.8-27B / Flash-Next / Coder-Next; mid GLM-5.3-Flash / MiniMax M2.5; hard GLM-5.3 / Qwen3-Coder-480B / Kimi K2.x. Diversity 4–8 rollouts/task (lexical-first / graph-first / test-first).
3. Store **observable tool trajectories** + execution labels (success / near / fail / loop / timeout) — short decisions, not essays.
4. Curriculum: atomic localization/edit/reflection SFT → long-horizon agent SFT → DPO/KTO on verified pairs → RLVR/GRPO only after compatibility gate; fallback = rejection sampling + SFT/KTO.
5. **LoRA sentinel** in exact competition wheelhouse before any scored adapter submit. Multi-adapter (main/analyzer) only after one-adapter baseline works.
6. Re-eval every training stage on **final_holdout + out-of-repo** (SWE-bench family), then exact-harness replay.

### Day-to-day loop (Phases A–B: harness / prompts)

```text
smoke (infra only) → change ONE thing → full LORO on dev
  → metrics.json + metrics_by_fold.json + per_task.jsonl + logs/ + experiment.md
  → keep if LORO resolve↑ or (time↓ and resolve≥parent); else reject
→ finalists: ≥2 seeds on LORO → winner → final_holdout once (ship gate)
```

Phase C train loop: train on `dev` only → eval on `final_holdout` (same locked lists).

Never “vibes submit” to Kaggle as the primary experiment. Kaggle submit is optional after a logged holdout keep.

## Definition of Done for a working iteration

### Every experiment done (any phase)

- [ ] `experiments/<exp_id>/experiment.md` filled from template (honesty checklist checked)
- [ ] `metrics.json` + `per_task.jsonl` + `logs/` + `config/` present
- [ ] LORO runs also have `metrics_by_fold.json`
- [ ] Row appended to `experiments/README.md` (include `protocol`)
- [ ] Decision recorded (`keep` / `reject` / `inconclusive` / `baseline`) with reason

### Phase A done

- [ ] Docker/sandbox + gold-patch notes for known env issues
- [ ] `cv_v1` lists generated: `final_holdout` / `dev` / `smoke` / LORO folds — frozen
- [ ] `baseline_no_lora` end-to-end on smoke + logged LORO baseline
- [ ] Ablation table = LORO rows in `experiments/README.md`
- [ ] Per-task traces + wall-time in each exp’s `logs/` + `per_task.jsonl`

### Phase B done

- [ ] Final prompts/skills beaten prompt-v0 on **LORO** (paired; both exps logged)
- [ ] Multi-seed on finalist; then **final_holdout** ship-gate logged
- [ ] Analyzer conditional or justified by LORO metrics
- [ ] Median tool calls and p90 time fit ~6 min/task budget story
- [ ] Failure taxonomy from `per_task.jsonl` buckets
- [ ] Ready `submission.zip` (no adapters) for smoke submit

### Phase C done (later)

- [ ] Trace schema + verification policy enforced (FAIL base+test, PASS patch+test)
- [ ] LoRA sentinel green in competition-like vLLM (logged exp)
- [ ] SFT (±DPO/KTO) improves **final_holdout** vs Phase B prompt-only (logged)
- [ ] Adapter export path matches `adapters/<name>/` competition layout

## Anti-patterns

- Starting with RL / LoRA before a strong prompt-only agent and LoRA sentinel
- Swarm of subagents that eats the 12h budget
- Unbounded `search_similar_code` / reading whole files
- Tuning on all 129 public tasks (FastAPI-heavy) as if they were the hidden set
- Long CoT / multi-page plans between every tool call
- Treating public gold-patch env failures as agent regressions
- Editing tests or overfitting reference `patch` strings
- Assuming votes on notebooks = LB score
- Shipping adapters while community LoRA wipe reports are unresolved for your wheel pin
- **Reporting metrics without an `experiments/<exp_id>/` folder**
- **Using smoke or a single holdout as the only prompt-ablation score**
- **Tuning on `final_holdout` or mining LORO fold failures then re-citing that CV**
- **Changing the CV split silently to make a run look better**
- **Comparing runs with different harness/timeouts/seeds/protocol without saying so**
- **Hand-editing `resolve_rate` instead of deriving it from `per_task.jsonl`**

## Companion skills / local sources

- `kaggle-cli` — CLI for pages, topics, downloads, submits
- Idea libraries: `reference.md`, `about_task/gpt_research/deep-research-report.md` (not runbooks)
- Forum dump: `about_task/discussions/` + `about_task/discussions_index.md`
- Official starter package: `data/sample_submission/`
- Facts / harness: `about_task/overview.md`, `about_task/data-description.md`, `data/HARNESS_README.md`
