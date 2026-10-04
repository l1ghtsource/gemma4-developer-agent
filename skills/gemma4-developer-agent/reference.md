# Reference — harnesses, papers, metrics, prompts

## How to use (important)

This file is a **research index / idea catalog**, not a solution plan.

- Use it to find a paper, harness, or repo → open that source → study it → extract one useful idea.
- Do **not** treat tables or “P0/P1” labels as a mandatory checklist to execute end-to-end.
- Do **not** copy every scaffold or training recipe into the Kaggle submission.
- Operational step-by-step workflow: [`SKILL.md`](./SKILL.md). Long-form research narrative: [`deep-research-report.md`](../../about_task/gpt_research/deep-research-report.md).

**For the agent:** borrow ideas selectively; validate locally against competition constraints (`swegemma` + Gemma 4 QAT + 12h). Prefer mechanisms over absolute SWE-bench %.

Official LB: [swebench.com](https://www.swebench.com/?tab=verified) (scores move; recheck before citing).  
SWE-bench % are not comparable across harness / TTS / budget / date.

---

## 1. Top harnesses (what to look at)

### A. Leaderboard / inference scaffolds

| Harness | Kind | SWE-bench Verified (approx.) | Paper / blog | Repo | Steal for Gemma/Kaggle |
|---|---|---|---|---|---|
| **mini-SWE-agent** | Bash-only ReAct (~100 LOC); official fair LM compare | Claude 4.5 Opus **~76.8%** (bash-only, official) | [announcement](https://www.swebench.com/) | [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | **P0.** Thin loop: shell → edit → test → submit; maps to ADK tools |
| **live-SWE-agent** | mini + runtime self-evolution | Claude 4.5 Opus **~79.2%** (open SOTA scaffold) | [README claims](https://github.com/OpenAutoCoder/live-swe-agent) | [OpenAutoCoder/live-swe-agent](https://github.com/OpenAutoCoder/live-swe-agent) | **P0.** How to strengthen mini without tool zoo |
| **SWE-agent** (legacy ACI) | Specialized navigation/edit/exec tools | Historic open baseline; still paper standard | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html) | [SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent) | Tool UX / ACI lessons; authors now push mini |
| **OpenHands** (CodeAct) | Sandbox: shell, editor, browser, multi-agent | ~60–74% depending on model/TTS/critic; SAGE ~**73.8%** on official LB | [ICLR 2025](https://openreview.net/forum?id=OJd3ayDDoF), [TTS+critic blog](https://www.openhands.dev/blog/sota-on-swe-bench-verified-with-inference-time-scaling-and-critic-model) | [All-Hands-AI/OpenHands](https://github.com/All-Hands-AI/OpenHands) | **P1 teacher.** Trajectory factory; too heavy as Kaggle submit |
| **Agentless** | Fixed workflow: localize → repair → validate | Lite **~32%** (2024 paper); Kimi-Dev workflow **60.4%** Verified | [arXiv:2407.01489](https://arxiv.org/abs/2407.01489) | [OpenAutoCoder/Agentless](https://github.com/OpenAutoCoder/Agentless) | **P0 policy.** Stage structure in prompts/skills |
| **Qwen Code** | CLI agentic coding (Gemini Code fork) | Used in Qwen3-Coder training mix | [Qwen3-Coder blog](https://qwenlm.github.io/blog/qwen3-coder/) | [QwenLM/qwen-code](https://github.com/QwenLM/qwen-code) | Teacher CLI; not ADK submit |
| **Claude Code** | Proprietary CLI scaffold | Strong proprietary; used as teacher scaffold in Qwen reports | Anthropic product | — | Teacher API only |
| **OpenCode** | Open-source coding agent (CLI/IDE product), MIT | Not an official SWE-bench harness column; general agent UX | [opencode.ai](https://opencode.ai) | [anomalyco/opencode](https://github.com/anomalyco/opencode) | **Ideas only:** tool loop / UX / prompts. Not a SWE-bench eval stack; not Kaggle submit runtime |
| Closed prod (Sonar, TRAE, EPAM, Warp, Rovo, …) | Full systems on official LB | **~74–79%** Verified | — | mostly closed | Ideas only |

### B. Scaffold × open model (from Qwen3-Coder-Next report)

Same model, three scaffolds — shows scaffold gap is often small when the LM is strong ([arXiv HTML](https://arxiv.org/html/2603.00729v1)):

| Model | SWE-Agent | Mini-SWE-Agent | OpenHands |
|---|---:|---:|---:|
| Qwen3-Coder-Next (~80A3) | 70.6% | 71.1% | 71.3% |
| Claude Opus 4.5 (reported) | 78.2% | 77.8% | 79.0% |
| Kimi K2.5 | 73.2% | 70.8% | — |
| DeepSeek-V3.2 | 70.2% | 67.2% | 72.6% |

### C. Kaggle competition harness (your runtime)

| Piece | Link / path | Note |
|---|---|---|
| Competition | [gemma-4-developer-agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) | Fixed tools + 12h + Gemma 4 QAT only |
| Local guide | `data/HARNESS_README.md` | swegemma / adk-submission / adk-eval-core |
| Sample agent | `data/sample_submission/` | Exact YAML / AgentTool syntax |
| Overview / data | `about_task/overview.md`, `about_task/data-description.md` | CLI-fetched |

**Kaggle tools:** `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `search_similar_code`, `get_code_neighbors`, `get_code_subgraph` (+ skills / AgentTool).

---

## 2. Top papers & systems (methods + metrics + links)

Sorted by how much they matter for *this* competition (not raw LB rank).

| Work | Method | Headline metric | Paper | Repo / code | Steal |
|---|---|---|---|---|---|
| **Kimi-Dev** | Agentless skill prior → SWE-agent adaptation | **60.4%** Verified workflow; **48.6%** agentic after ~5k traj | [arXiv:2509.23045](https://arxiv.org/abs/2509.23045) | [MoonshotAI/Kimi-Dev](https://github.com/MoonshotAI/Kimi-Dev) | Train localize/edit/reflect *before* free agent |
| **SWE-Master** | Teacher traj → long SFT → exec RL → LSP → TTS | **61.4%** pass@1; **70.8%** TTS@8 (Qwen2.5-Coder-32B) | [arXiv:2602.03411](https://arxiv.org/abs/2602.03411) | [RUCAIBox/SWE-Master](https://github.com/RUCAIBox/SWE-Master) | Full post-train blueprint; TTS@8 too costly for Kaggle 12h |
| **DeepSWE** | RL-only agent on Qwen3-32B / R2E-Gym | **42.2%** pass@1; **71%** pass@16; **58.8%** Verified w/ TTS (294/500) | — | [agentica-project/rllm](https://github.com/agentica-project/rllm) | Outcome RL after strong scaffold |
| **SWE-Gym** | Executable envs + verified agent traj | up to **+19** abs.; **~32%** Verified / **~26%** Lite in paper | [arXiv:2412.21139](https://arxiv.org/abs/2412.21139) | search SWE-Gym release w/ paper | Verified traj >> raw diffs |
| **SWE-RL** | RL on software evolution | ~**41%** Verified (Llama-based, reported) | [arXiv:2502.18449](https://arxiv.org/abs/2502.18449) | [facebookresearch/swe-rl](https://github.com/facebookresearch/swe-rl) (CC BY-NC) | PR history as RL signal |
| **Self-Play SWE-RL** | Agent injects test-defined bug then repairs | **+10.4** pp Verified; **+7.8** SWE-Bench Pro vs baseline | [PMLR wei26x](https://proceedings.mlr.press/v306/wei26x.html) | — | Scale envs without human issues |
| **SWE-World** | Learned surrogate vs Docker | 6.2→52 SFT, 55 RL, **68.2** TTS@8 (reported) | [arXiv:2602.03419](https://arxiv.org/abs/2602.03419) | [RUCAIBox/SWE-World](https://github.com/RUCAIBox/SWE-World) | Cheap filter only; never final verifier |
| **SWE-Universe** | Auto verified envs from PRs | **807k** envs; Qwen3-Max-Thinking **75.3%** Verified (claimed setup) | [arXiv:2602.02361](https://arxiv.org/abs/2602.02361) | — | Miner template for own corpus |
| **Agentless** | localize → repair → validate | Lite **32%** / 96 fixes (2024) | [arXiv:2407.01489](https://arxiv.org/abs/2407.01489) | [OpenAutoCoder/Agentless](https://github.com/OpenAutoCoder/Agentless) | Decomposition before free agency |
| **SWE-agent** | ACI tools | **12.5%** full SWE-bench (2024); **87.7%** HumanEvalFix | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html) | [SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent) | Tool interface quality |
| **OpenHands** | Generalist coding platform | Platform; strong w/ TTS+critic | [OpenReview](https://openreview.net/forum?id=OJd3ayDDoF) | [All-Hands-AI/OpenHands](https://github.com/All-Hands-AI/OpenHands) | Sandbox loop; traj gen |
| **RepoGraph** | Repo code graph plugin | Improves agentic + workflow baselines (Lite / CrossCodeEval) | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html) | [ozyyshr/RepoGraph](https://github.com/ozyyshr/RepoGraph) | Direct map to Kaggle graph tools |
| **Repoformer** | Selective RAG | ~**70%** online speedup w/o quality loss (completion benches) | [arXiv:2403.10059](https://arxiv.org/abs/2403.10059) | — | Don’t semantic-retrieve every turn |
| **Qwen3-Coder** | Massive code PT + agent RL | Strong open teacher; multi-scaffold traces | [blog](https://qwenlm.github.io/blog/qwen3-coder/) | [QwenLM/Qwen3-Coder](https://github.com/QwenLM/Qwen3-Coder) | Teacher for hard traces |
| **Qwen3-Coder-Next** | Multi-scaffold traj SFT/RL | **~71%** Verified across SWE-Agent / Mini / OpenHands | [arXiv HTML](https://arxiv.org/html/2603.00729v1) | Qwen3-Coder org | Multi-harness data → one student |
| **OpenHands × Qwen3-Coder-480B traj** | Teacher traj dataset | 480B on OpenHands **~64.7%** Pass@1 (Nebius report) | [Nebius blog](https://nebius.com/blog/posts/openhands-trajectories-with-qwen3-coder-480b) | [HF: SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | Ready traj corpus pattern |
| **R2E-Gym** | Executable SWE training envs | Used by DeepSWE | — | search R2E-Gym w/ DeepSWE | RL / rejection-sampling envs |
| **SWE-smith** | Train your own SWE agents / data | Companion to SWE-bench family | [swebench.com news](https://www.swebench.com/) | [SWE-bench/SWE-smith](https://github.com/SWE-bench/SWE-smith) | Synthetic SWE data tooling |
| **LoRA / QLoRA** | PEFT | Classic efficiency | [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314) | PEFT / TRL | Competition adapters; Gemma 4 QLoRA via Google docs |
| **KTO** | Binary desirable/undesirable | Aligns with PASS/FAIL | [arXiv:2402.01306](https://arxiv.org/abs/2402.01306) | TRL `KTOTrainer` | Preference stage after SFT |
| **DPO** | Chosen vs rejected | Offline preference | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) | TRL `DPOTrainer` | Success vs fail traj pairs |

### Benchmark hubs

| Resource | URL |
|---|---|
| SWE-bench official leaderboards | https://www.swebench.com/ |
| SWE-bench Verified tab | https://www.swebench.com/?tab=verified |
| SWE-bench paper | https://arxiv.org/abs/2310.06770 |
| Aggregated Verified scores (3rd party; mixed protocols) | https://llmlearner.com/rankings/swe-bench-verified |

---

## 3. Teacher models for distillation / traces (≤1T, as of 2026-10-04)

**Idea catalog only** — pick teachers to *collect verified trajectories*, then distill into Gemma 4 LoRA. Not a mandatory shopping list.  
**Cap:** total params ≤ **~1T** (exclude Kimi K3 ~2.8T, DeepSeek V4-Pro ~1.6T for local single-node plans).  
**Rule:** every kept trace must pass execution verification; mix cheap bulk + hard-tail experts. Prefer open weights when possible; check competition Rules before using external APIs for training data.

| Role | Model | Size (total / active) | SWE / agentic signal (mixed protocols!) | Weights / docs | Notes for 8×H200-class |
|---|---|---|---|---|---|
| **Bulk factory** | **Qwen3.8-27B** | 27B dense | SWE-bench Pro ~61.7; Multilingual ~73.8; DeepSWE 1.1 ~42.2 (vendor table) | [HF](https://huggingface.co/Qwen/Qwen3.8-27B) · [Qwen Cloud](https://www.qwencloud.com/models/qwen3.8-27b) | Fits 1×H200; best $/trace local worker |
| **Bulk / fast MoE** | **Qwen3.8-Flash-Next** | ~125B / 6B (+~51B n-gram) | DeepSWE 1.1 ~58.7; SWE-bench Pro ~62.5; Multilingual ~81 (vendor) | [HF](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | High throughput agentic coding |
| **Bulk / efficient coder** | **Qwen3-Coder-Next** | ~80B / ~3B | ~70.6–71.3% Verified across scaffolds | [report](https://arxiv.org/html/2603.00729v1) · Qwen3-Coder org | Cheap SWE specialist |
| **Mid teacher** | **GLM-5.3-Flash** | 320B / 18B | Strong DeepSWE / agentic claims; vendor coding focus | [HF](https://huggingface.co/zai-org/GLM-5.3-Flash) · [GLM-5 repo](https://github.com/zai-org/GLM-5) | Good volume hard-ish traces |
| **Mid teacher** | **MiniMax M2.5** | ~229B / 10B | ~75.8% bash-only Verified (official mini); ~80% in aggregators | MiniMax releases / HF | Strong open coding MoE |
| **Mid–hard** | **DeepSeek-V3.2** (and Reasoner) | ~685B / ~37B | ~70%+ Verified depending on harness | DeepSeek HF | Solid open generalist teacher |
| **Hard teacher** | **Qwen3-Coder-480B-A35B** | 480B / 35B | ~65–70% Verified-class; OpenHands traj public | [blog](https://qwenlm.github.io/blog/qwen3-coder/) · [Nebius traj](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | Classic SWE teacher |
| **Hard teacher** | **Qwen3.5 / 3.7-class large MoE** (e.g. ~397B-A17B Plus) | ~397B / ~17B | Strong coding/agent tables vs Flash-Next | Qwen HF | Use latest Plus/Max open checkpoint ≤1T |
| **Hard expert** | **GLM-5.3** (also 5.2 / 5.1 / 5) | **744B / 40B** | Top open coding claims (Terminal Bench / long-horizon); same base, PT gains on 5.3 | [HF GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · [GitHub](https://github.com/zai-org/GLM-5) | FP8 ≈ hard-tail on 8×H200 TP |
| **Ceiling ≤1T** | **Kimi K2.5 / K2.6** | ~1T / ~32B | ~70–80% Verified-class (harness-dependent) | Moonshot HF | Edge of single-node; prefer API if VRAM tight |
| **Student (competition)** | **gemma-4-31b-it-qat-w4a16-ct** | 31B QAT | N/A (submit model) | Kaggle / Google | Distillation *target*, not teacher |

### Suggested mix (idea, not plan)

```text
~55–70%  Qwen3.8-27B / Flash-Next / Coder-Next   → volume
~15–25%  GLM-5.3-Flash / MiniMax M2.5 / DS-V3.2 → mid difficulty
~10–20%  GLM-5.3 / Qwen3-Coder-480B / Kimi K2.x → hard tail
(+ optional) Gemma self-rollouts after first SFT   → reduce teacher–student gap
```

### Over 1T (skip for local ≤1T policy; API-only if rules allow)

| Model | Size | Why listed |
|---|---|---|
| DeepSeek V4-Pro | ~1.6T / ~49B | Frontier open coding; too big for 8×H200 full weights |
| Kimi K3 | ~2.8T / ~104B | Far above 1T; API/multi-node only |

Proprietary APIs (Claude Opus / GPT / Gemini) can be teachers **only if** competition Rules allow distillation from external models — verify in `about_task` rules / discussions first.

---

## 4. What to study by phase (this repo)

| Phase | Harnesses / papers / teachers | Goal |
|---|---|---|
| **A — pipeline, no train** | mini-SWE-agent, live-SWE-agent, Agentless, RepoGraph, Repoformer | Prompt-only ADK agent + LORO-dev / final holdout |
| **B — prompt/skill tune** | Kimi-Dev (skill prior), SWE-agent ACI lessons | Squeeze base Gemma |
| **C — traces + train** | Teachers in §3 + OpenHands/mini scaffolds; SWE-Gym, SWE-Master, DeepSWE, Self-Play SWE-RL | Teacher traj → SFT → DPO/KTO → optional RL |

Recipe alignment with research report:

```text
mini/live loop  +  Agentless stages in prompts
        ↓
Kimi-style skill priors (localize / edit / reflect)
        ↓
Qwen/GLM/MiniMax teacher traces (OpenHands + mini)  ← §3
        ↓
SWE-Master / DeepSWE post-train (SFT → preference → RL)
```

---

## 5. Root system prompt (v0)

```text
You are an autonomous software-engineering agent working inside /workspace.

Objective:
Produce the smallest correct production-code patch that makes the hidden
validation tests pass without breaking existing behavior.

Operating policy:

1. TRIAGE
   Read the issue carefully. Identify the observable incorrect behavior,
   expected behavior, and likely subsystem.

2. LOCALIZE BEFORE EDITING
   Start with cheap lexical search.
   Use semantic code search and graph tools when the responsible symbol is
   unclear, behavior crosses files, or callers/callees matter.
   Do not read large files wholesale; inspect relevant slices.

3. USE TESTS AS EVIDENCE
   Inspect nearby tests and existing conventions.
   Run the narrowest useful reproducer when practical.
   Do not modify tests merely to make them pass.

4. PATCH MINIMALLY
   Prefer the smallest implementation change consistent with repository style.
   Preserve public APIs and backwards compatibility unless the issue explicitly
   requests a change.

5. VERIFY
   Run targeted tests first.
   If they pass and budget permits, run the cheapest relevant regression set.
   Inspect git diff before submission.

6. RECOVER
   When a test fails, update the hypothesis from the failure.
   Do not repeat the same command or edit without new evidence.

7. MANAGE TIME
   Use get_status after major phases.
   Stop broad exploration once evidence strongly identifies the defect.
   Prefer a verified minimal patch over additional speculative investigation.

8. FINISH
   Never finish with unsubmitted working-tree changes.
   Call submit_patch after final diff review.

No internet is available.
Do not assume unseen files or APIs.
Base every edit on repository evidence.
```

## 6. Analyzer prompt

```text
You are a read-only repository analyzer.

Your job is to return a compact root-cause report to the main coding agent.

You may:
- read files,
- use semantic code search,
- inspect graph neighbors,
- inspect induced code subgraphs.

You must not edit files.

Return only:

ROOT_CAUSE:
<1-3 sentences>

PRIMARY_SYMBOLS:
- path :: symbol :: evidence

RELEVANT_TESTS:
- path :: why relevant

CALL_GRAPH_EVIDENCE:
<concise>

RECOMMENDED_CHANGE:
<minimal implementation direction, not a full speculative rewrite>

RISKS:
<compatibility / edge cases>

CONFIDENCE:
0.0-1.0
```

## 7. Retrieval recipe

```text
problem statement
  → extract 3–5 entities (class/fn/exception/config/domain noun)
  → rg exact terms
  → search_similar_code(q1), search_similar_code(q2)   # cap at 2
  → union top candidates
  → get_code_neighbors(top 2–4)
  → get_code_subgraph(selected)                        # optional
  → read only top code slices
```

Heuristic fusion (starting point only):  
`0.35 semantic + 0.25 lexical + 0.20 graph + 0.10 test-adjacency + 0.10 path-prior`.

## 8. Sampling defaults

| Role | temperature | notes |
|---|---:|---|
| Analyzer | 0.0–0.1 | deterministic reports |
| Root (submit) | 0.15–0.3 | reproducible LB runs |
| Teacher traces | 0.4–0.7 | diversity for data |
| RL rollouts | 0.7–1.0 | later only |

## 9. Local eval metrics (ablation table)

**Operational truth** lives in [`experiments/`](../../experiments/) — each row is an `exp_id` with `metrics.json` + `experiment.md`. Schema and honesty rules: [`SKILL.md` → Validation & Experiments](./SKILL.md); report template: [`experiment-template.md`](./experiment-template.md).

Idea of the ablation columns (fill from logged exps, never from memory):

```text
                 solve   invalid   no_patch   median_s   p90_s   calls
baseline prompt
+ lexical policy
+ graph retrieval
+ analyzer
+ skills
(+ later SFT / DPO / KTO / RL)
```

Split by family when possible: localization, API, validation, async, HTTP, typing, exceptions, rendering.  
Stats: paired per-task outcomes, McNemar, bootstrap CI; ≥2–3 seeds if sampling-sensitive.

## 10. Locked CV (`cv_v1`)

Operational protocol (do this, not a single 25% holdout for prompt search):

1. **final_holdout** — last ~20% per repo by `created_at` → ship gate + Phase C train holdout only.
2. **dev** — remaining ~80% → **leave-one-repo-out (LORO)** is the primary score for harness/prompt ablations.
3. **smoke** — small stratified subset of `dev` → infra only.

Persist under `experiments/_splits/cv_v1/`. Never mutate; never mine `final_holdout` (or the same LORO run’s fold failures) for prompt edits.  
Optional extra: out-of-repo SWE-bench / SWE-Gym family before trusting hidden private repos.

## 11. Later training order (Phase C)

```text
skill SFT → long-horizon agent SFT → DPO/KTO → RLVR/GRPO
fallback: rejection sampling + SFT/KTO
```

Only after LoRA sentinel in exact competition harness.
