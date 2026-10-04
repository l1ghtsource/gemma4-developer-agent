# Стратегия на gold в Google — Gemma 4 Developer Agent Competition: SOTA, данные, трассы, post-training и инженерия под 8×H200

## Как читать этот документ (важно)

Это **ресерч и сборник идей**, а не план решения соревнования и не runbook.

- Документ собран поиском топ-подходов, статей, репозиториев, harness’ов и метрик.
- Используй его, чтобы **найти** релевантную статью/репо, открыть отдельно, изучить и **извлечь** конкретный приём (retrieval, trace schema, RL recipe, …).
- **Не** исполняй документ сверху вниз как обязательный roadmap. Не делай «всё как написано здесь».
- Рекомендации вроде «неделя 1…», Gantt, приоритеты P0–P4, размеры корпусов и железо — **гипотезы и ориентиры**, не инструкции к действию.
- Операционный workflow соревнования (что делать по шагам) живёт в [`skills/gemma4-developer-agent/SKILL.md`](../../skills/gemma4-developer-agent/SKILL.md); краткий индекс ссылок — в [`reference.md`](../../skills/gemma4-developer-agent/reference.md).

**Для агента:** опирайся на этот файл как на библиотеку идей и источников. Выбирай 1–2 идеи, проверяй их локально / по первоисточнику, адаптируй под Kaggle ADK + Gemma 4. Не копируй весь документ в план работ.

> **Living index (harnesses / papers / metrics / repos):**  
> [`skills/gemma4-developer-agent/reference.md`](../../skills/gemma4-developer-agent/reference.md)

## Executive summary

По состоянию на **2 октября 2026 года** эта соревнование выглядит не как обычный fine-tuning challenge, а как задача совместной оптимизации четырех систем: **политики агента, интерфейса с репозиторием, post-training данных и runtime-бюджета**. Kaggle оценивает не похожесть патча на reference fix, а бинарный PASS/FAIL после применения патча и запуска скрытых validation tests. На все задачи агентам выделено суммарно **12 часов**, включая setup sandbox, но без patch validation. Все `LlmAgent`, включая subagents, обязаны использовать только `gemma-4-31b-it-qat-w4a16-ct`; разрешены prompts, skills, AgentTool-subagents и разные PEFT/LoRA adapters. citeturn23search0turn37search1

Моя главная рекомендация для gold:

> **Не начинать с RL. Сначала построить очень сильный, быстрый, воспроизводимый agent harness; затем обучить Gemma на verified tool-use trajectories, затем preference/outcome training, и только после этого — execution RL.**

Это хорошо согласуется с текущим SOTA. Kimi-Dev показывает, что сначала можно обучить модели локализации, редактированию и self-reflection как «skill prior», а затем сравнительно небольшим количеством agent trajectories превратить их в намного более сильного SWE-agent. SWE-Gym показывает большие gains от сотен verified trajectories. SWE-Master демонстрирует полный путь teacher trajectories → long-horizon SFT → RL с execution feedback. DeepSWE показывает, что RL способен добавить огромный прирост к уже подходящему agent scaffold. Self-Play SWE-RL 2026 показывает, что repository-only self-play может генерировать новое полезное обучение без ручных issue labels. citeturn28academia11turn26academia7turn26academia5turn28search2turn26search0

Для **8×H200** у тебя очень сильная позиция. H200 SXM имеет 141 GB HBM3e на GPU и 4.8 TB/s bandwidth; восемь GPU дают **1,128 GB HBM** суммарно, если это восьми-GPU HGX/H200-система. Сам Gemma 4 31B содержит 30.7B параметров; BF16-weights занимают порядка 61.4 GB до runtime overhead, поэтому model size сам по себе для твоего железа не проблема. citeturn33search1turn33search3

Я бы использовал кластер примерно так:

| Задача | Оптимальная роль 8×H200 |
|---|---|
| Gemma SFT / QLoRA | 8-way data parallel для 8–16K traces; gradient checkpointing |
| Long-horizon SFT 32–64K | FSDP/ZeRO либо несколько replicas в зависимости от trainer |
| Trace synthesis | 8 независимых Qwen3.8-27B workers либо один большой TP8 teacher |
| Hard-trace teacher | GLM-5.3 FP8 TP8 либо Qwen3-Coder-class model |
| RL rollouts | 4 GPU rollout workers + 4 GPU learner как исходная конфигурация |
| Massive validation | много параллельных Docker/sandbox workers, GPU serving отдельно |

Qwen3.8-27B особенно удобен как локальный массовый teacher: это dense 27B model с 262K native context, и он легко помещается на одном H200. GLM-5.3 — 744B-A40B и опубликован в FP8; его FP8 weights имеют порядок 744 GB до runtime overhead, поэтому TP8 на 1.128 TB HBM технически реалистичен при хорошей interconnect-топологии. Kimi K3, напротив, имеет **2.8T total parameters** и MXFP4 weights; даже идеальный 4-bit weight-only lower bound составляет около 1.4 TB, то есть превышает суммарные 1.128 TB восьми H200 — его разумнее использовать через API или на большем multi-node кластере. citeturn35search0turn35search1turn35search9turn35search6turn33search3

Самый большой практический риск прямо сейчас — **LoRA integration в competition runtime**. На Kaggle 29 сентября появился воспроизводимый community report, что patched vLLM 0.19.1 для Gemma 4 способен загрузить adapter, а затем фактически обнулить его из-за двойной регистрации decoder layers. На доступной странице я не нашёл официального сообщения Kaggle, подтверждающего, что проблема уже исправлена. Поэтому на 2 октября я бы считал это **не подтверждённым организаторами, но критическим blocker-risk** и до любого масштабного LoRA-тренинга сделал sentinel-adapter test: adapter, который намеренно радикально меняет logits, должен давать очевидно другое распределение от base model в exact competition wheel/harness. citeturn23search3turn38search1

И ещё важнее: до **2 декабря 2026** осталось всего 61 день, а не 12 недель. Paper-track закрывается **12 ноября**, entry/team merger — **25 ноября**, final submission — **2 декабря, 23:59 UTC**. Поэтому настоящий competition roadmap занимает примерно девять недель; оставшиеся три недели из запрошенного 12-недельного плана уже находятся после дедлайна. citeturn23search0

### Мой целевой стек на gold

**Agent:** thin root coder + один read-only analyzer, вызываемый только на сложных задачах; не swarm.

**Retrieval:** `rg/git grep` + semantic `search_similar_code` + 1–2-hop graph expansion + test adjacency.

**Training:** skill SFT → long-horizon agent SFT → DPO/KTO на verified successes/failures → RLVR/GRPO только после compatibility gate.

**Data:** Kaggle public + SWE-Gym/R2E-style mined tasks + собственные PR-mined executable tasks + self-play bug injection.

**Trace generation:** 70–80% local cheap teachers, 20–30% hard traces от сильного teacher; каждый trace обязан проходить execution verification.

**Validation:** strict temporal/out-of-repo holdout, а не tuning по всем 129 public задачам.

**Runtime:** dynamic budget scheduler; если скрытый test действительно около 120 задач, упомянутых в описании соревнования, номинальный budget — всего около **6 минут на задачу**. Следовательно, архитектура, которая красиво решает одну issue за 25 минут, бесполезна для leaderboard.

Главная гипотеза, которую я бы проверял первой:

> **На этом competition gold скорее даст Gemma, отлично обученная выбирать правильные 10–20 tool calls и делать минимальный verified patch, чем Gemma с максимально длинным reasoning trace.**

Agentless, Repoformer и Kimi-Dev независимо указывают в эту сторону: структурированная локализация, selective retrieval и хорошо обученные primitive SWE skills способны конкурировать с гораздо более тяжёлыми свободными агентными циклами. citeturn27academia7turn27academia9turn28academia11


## SOTA автономных coding agents, graph reasoning и post-training

### Что действительно переносится на Gemma 4 competition

Сравнивать SWE papers только по абсолютному SWE-bench Verified score опасно: отличаются harness, inference budget, test-time scaling, model size и момент снимка benchmark. Для этого соревнования полезнее смотреть на **какой именно механизм дал gain**.

| Работа | Основной метод | Данные / среда | Ключевой результат | Что брать в Gemma | Слабость / reproducibility |
|---|---|---|---|---|---|
| **SWE-agent, NeurIPS 2024** — [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html) | Agent-Computer Interface: специализированные навигация, edit, execution | SWE-bench, HumanEvalFix | 12.5% SWE-bench, 87.7% HumanEvalFix | Tool UX важен не меньше модели | Open implementation; текущие авторы уже рекомендуют более простой mini-SWE-agent. citeturn27search0turn30search4 |
| **Agentless, 2024** — [paper](https://arxiv.org/abs/2407.01489) | Жёсткий pipeline localization → repair → validation | SWE-bench Lite | 32%, 96 fixes | Декомпозиция перед свободной агентностью | Меньше гибкости для задач, требующих discovery/runtime debugging. citeturn27academia7 |
| **OpenHands, ICLR 2025** — [paper](https://openreview.net/forum?id=OJd3ayDDoF) | Generalist sandboxed coding platform, shell/code/web, multiagent | 15 agent benchmarks | Platform result, а не единый score | Архитектура sandbox/tool loop | Platform heavy; web/tool set значительно шире Kaggle. MIT. citeturn27search8 |
| **RepoGraph, ICLR 2025** — [paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html), [repo](https://github.com/ozyyshr/RepoGraph) | Repository-level code graph как plugin | SWE-bench Lite, CrossCodeEval | Улучшает несколько agentic и workflow baselines | Прямо соответствует Kaggle graph tools | Граф зависит от качества symbol extraction; не заменяет lexical/test search. citeturn26search3 |
| **Repoformer, 2024** — [paper](https://arxiv.org/abs/2403.10059) | Selective RAG: модель решает, нужен ли retrieval | RepoEval, CrossCodeEval, CrossCodeLongEval | до ~70% online speedup без потери качества | Не делать semantic retrieval на каждом шаге | Completion-oriented, а не full SWE loop. citeturn27academia9 |
| **SWE-Gym, ICML-era 2025** — [paper](https://arxiv.org/abs/2412.21139) | Executable training environments + agent trajectories + verifier | 2,438 Python SWE tasks | до +19 abs.; 32% Verified / 26% Lite | Verified trajectories дают большой SFT gain | Dataset меньше современных corpora; environment maintenance expensive. citeturn26academia7 |
| **SWE-RL, NeurIPS 2025** — [repo](https://github.com/facebookresearch/swe-rl), [paper](https://arxiv.org/abs/2502.18449) | RL на software evolution + rule-based similarity reward | Open-source evolution data | Llama-based SWE-RL сообщал ~41% Verified | Использовать PR history как RL data | Official repo предупреждает, что refactoring кода может отличаться от internal implementation; основная лицензия CC BY-NC 4.0. citeturn26search1 |
| **DeepSWE, 2025** — [repo](https://github.com/agentica-project/rllm) | RL-only agent training поверх Qwen3-32B | R2E-Gym environments | 42.2% pass@1, 71% pass@16; официальный SWE-bench run с TTS решил 294/500 = 58.8% | Outcome RL действительно двигает tool-use policy | Высокая стоимость rollouts; exact score зависит от TTS config. citeturn28search2turn28search7 |
| **Kimi-Dev, 2025** — [paper](https://arxiv.org/abs/2509.23045), [repo](https://github.com/MoonshotAI/Kimi-Dev) | Agentless skill prior → agentic adaptation | SWE data + 5K public trajectories | 60.4% workflow; 48.6% agentic after 5K traces | Один из самых релевантных рецептов: сначала localization/edit/reflection | 72B teacher/student setup больше Gemma 31B. citeturn28academia11turn28search0 |
| **SWE-Master, 2026** — [paper](https://arxiv.org/abs/2602.03411), [repo](https://github.com/RUCAIBox/SWE-Master) | Teacher traces → long-horizon SFT → execution RL → LSP → TTS | SWE environments | 61.4% pass@1, 70.8% TTS@8 на Qwen2.5-Coder-32B | Практически blueprint для твоей post-training pipeline | TTS@8 слишком дорог для Kaggle 12h budget; framework adaptation к Gemma нужна. citeturn26academia5turn26search2 |
| **SWE-World, 2026** — [paper](https://arxiv.org/abs/2602.03419), [repo](https://github.com/RUCAIBox/SWE-World) | Learned surrogate вместо Docker feedback | Agent-environment traces | 6.2→52 SFT, 55 RL, 68.2 TTS@8 | Surrogate можно использовать для дешёвого filtering/ranking | Никогда не заменять им финальный real execution verifier. citeturn28academia12turn28search4 |
| **SWE-Universe, 2026** — [paper](https://arxiv.org/abs/2602.02361) | Автоматическое построение verified SWE environments из PR | 807,693 multilingual environments | Qwen3-Max-Thinking 75.3% Verified в заявленном setup | Лучший масштабируемый template для собственного data miner | Очень большой pipeline; paper-scale resources и task distribution шире Kaggle. citeturn26academia6 |
| **Self-Play SWE-RL, ICML 2026** — [paper](https://proceedings.mlr.press/v306/wei26x.html) | Агент сам генерирует test-defined bug, затем его ремонтирует | Реальные repositories, без human issue labels | +10.4 п.п. Verified, +7.8 SWE-Bench Pro относительно baseline | Очень сильный способ масштабировать training environments | Synthetic bug distribution надо контролировать, иначе агент научится искусственным паттернам. citeturn26search0 |
| **Qwen3-Coder, 2025** — [official post](https://qwenlm.github.io/blog/qwen3-coder/) | Массовый code pretraining + agent RL + long context | 7.5T pretraining tokens, 70% code | сильный open agentic coding teacher | Teacher для hard synthetic traces | 480B total model значительно дороже Gemma 31B. citeturn35search7 |

Наиболее важный общий вывод из этой литературы: **навигация, environment interaction и качество trajectories дают сопоставимый или больший эффект, чем просто увеличение размера модели**. SWE-agent показывает важность ACI, Agentless — важность structured localization, RepoGraph — repository structure, Kimi-Dev — skill priors, а SWE-Master/DeepSWE — execution-driven post-training. citeturn27search0turn27academia7turn26search3turn28academia11turn26search2turn28search2

### PEFT, preference optimization и RL

LoRA остаётся естественным выбором именно потому, что Kaggle submission умеет доставлять отдельные PEFT adapters. LoRA фиксирует base weights и обучает low-rank update matrices; исходная работа показала радикальное уменьшение trainable parameters и memory footprint. QLoRA добавляет frozen 4-bit backbone, NF4, double quantization и paged optimizers; исходная работа смогла fine-tune 65B model на одной 48 GB GPU. citeturn34academia0turn34academia1

Google сейчас прямо документирует QLoRA для Gemma 4 через Transformers + TRL + PEFT. Официальный пример использует `prepare_model_for_kbit_training()` и `LoraConfig`; особенно важно, что для Gemma 4 Google рекомендует позволить PEFT самому определить language-model targets, вместо бездумного hard-code списка слоёв. citeturn36search0

Важно различать типы post-training:

| Метод | Что реально делает | Для этой задачи |
|---|---|---|
| SFT | Имитирует verified trajectory | Обязательная база |
| DPO | Оптимизирует chosen vs rejected без explicit reward model | Отлично для successful vs failed patch/trajectory |
| KTO | Может обучаться на бинарном desirable/undesirable label | Очень естественно для PASS/FAIL |
| PPO | On-policy RL с reward model/environment | Дороже и сложнее |
| GRPO/RLVR | Групповые on-policy rollouts с verifiable reward | Лучший кандидат для execution-based stage |
| Rejection sampling + SFT | Sampling → execution verify → переобучение на winners | Очень сильный fallback, если RL infra нестабилен |

TRL сейчас классифицирует `DPOTrainer` и `KTOTrainer` как offline methods, а `GRPOTrainer` и RLOO — как online methods. Поэтому выражение «offline PPO» лучше не использовать: **PPO по своей природе on-policy; demonstrations обычно используются для initialization, RM или SFT, но не превращают PPO в offline algorithm**. citeturn36search4turn36search5

KTO особенно привлекателен здесь: paper показывает обучение на бинарном desirable/undesirable feedback без обязательных preference pairs. Это почти буквально соответствует competition reward `tests pass / tests fail`. citeturn34academia2

### Почему я не ставил бы RL первым

Как минимум две причины.

Первая — execution data quality. RL очень легко оптимизирует неправильный proxy: короткий diff, test subset, similarity к reference patch или brittle local test. Финальный reward должен доминироваться именно **full verification pass**, а shaping rewards использоваться только для credit assignment.

Вторая — current software risk. `verl` хорошо подходит для agent RL и FSDP rollouts, но в 2026 году в официальном issue tracker были открыты конкретные проблемы с Gemma 4: request на Gemma3/4 processor support и issue с Gemma-4-31B FSDP state-dict loading. Это не доказывает, что проблема сохраняется в твоей точной версии, но достаточно, чтобы я не делал `verl + Gemma4` критическим путём без короткого compatibility spike. citeturn36search6turn36search7turn36search8

**Gold-oriented fallback:** если on-policy Gemma RL за первые 1–2 дня prototyping не стабилен, делай iterative rejection sampling:

\[
\pi_t \rightarrow N \text{ rollouts/task}
\rightarrow \text{tests}
\rightarrow
\{\text{success},\text{near-success},\text{fail}\}
\rightarrow
\text{SFT+DPO/KTO}
\rightarrow \pi_{t+1}
\]

Это значительно проще и всё ещё превращает execution feedback в обучение.


## Данные: mining GitHub, executable tasks и benchmark mix

### Как строить собственный SWE corpus

Competition pipeline уже даёт почти идеальный шаблон: issue/PR → base commit → natural-language statement → functional patch → test patch → baseline fail → solution pass. Kaggle также предоставляет code graphs/embeddings и offline wheels; сам competition dataset на Kaggle помечен лицензией Apache 2.0. citeturn23search2turn25search1

Я бы построил miner в следующем виде:

```mermaid
flowchart LR
    A[GH Archive / GitHub API] --> B[PR and commit candidates]
    B --> C[License + repo quality filter]
    C --> D[Clone repository]
    D --> E[Resolve base / fix commit]
    E --> F[Issue + PR text extraction]
    E --> G[Functional diff extraction]
    E --> H[Test diff extraction]

    F --> I[Task de-noising]
    G --> I
    H --> I

    I --> J[Build isolated environment]
    J --> K{Base + test patch fails?}
    K -- No --> X[Reject]
    K -- Yes --> L{Fix + test patch passes?}
    L -- No --> X
    L -- Yes --> M[Verified task]

    M --> N[AST / symbol graph]
    M --> O[Teacher rollouts]
    O --> P[Execution verification]
    P --> Q[SFT positives]
    P --> R[DPO/KTO negatives]
    P --> S[RL environments]
```

Для массового local history parsing я предпочёл бы **libgit2/pygit2**: libgit2 предоставляет native diff APIs между trees/index/workdir и позволяет rename post-processing; GitPython проще для быстрого прототипирования, но с большим corpus я обычно использую его как orchestration layer, а не как самую горячую часть miner. citeturn32search0turn32search1turn32search3

Для discovery:

1. **GH Archive** — дешёво найти Push/PR/Issue event candidates; он хранит GitHub public event stream по часовым архивам и доступен также через BigQuery. citeturn31search5
2. **GitHub REST/GraphQL** — hydration issue body, linked PR, commits, comments, files.
3. `git clone --filter=blob:none` или mirrors — получить exact base commit и full diff.
4. GitHub `pulls/{number}/files` уже возвращает filename/status/additions/deletions/patch; compare-commits API умеет `application/vnd.github.diff` и `application/vnd.github.patch`. citeturn31search0turn31search1

Текущий GitHub primary REST limit для обычного authenticated user — 5,000 requests/hour; unauthenticated — 60/hour. Поэтому GH Archive discovery + batched GitHub hydration намного эффективнее brute-force API crawling. citeturn31search2

### Candidate heuristics

Самые полезные positive filters для Kaggle-подобного corpus:

```text
PR merged
AND changes *.py
AND changes test_*.py OR *_test.py
AND linked issue/PR body length > threshold
AND functional LOC in [1, ~300]
AND test LOC > 0
AND no generated files
AND no pure format/refactor dependency bump
```

Затем нужно **перепроверять execution**, а не верить commit message.

Сильный candidate становится training task только если:

```text
checkout base_commit
apply test_patch
run verifier
=> FAIL

reset base_commit
apply functional_patch + test_patch
run verifier
=> PASS
```

Именно этот fail-to-pass / pass-to-pass pattern делает data намного ценнее обычных bug-fix diffs.

При построении problem statement я бы использовал в таком порядке: linked issue title/body → PR-linked issue → PR title/body → maintainer discussion/comments → commit message только как fallback. Убирай solution leakage: filenames, exact function names и code snippets из maintainer comments иногда напрямую раскрывают reference fix.

### Лицензии и privacy

Публичный GitHub repository **не означает автоматическое право переиспользовать код как open-source dataset**. GitHub прямо указывает, что без лицензии действуют стандартные copyright rights; GitHub ToS разрешает другим пользователям просматривать и fork public repository через GitHub, но это не равно общей лицензии на создание и распространение derivative corpus. citeturn31search6turn31search7

Практически я бы завёл allowlist:

```text
MIT
BSD-2-Clause
BSD-3-Clause
Apache-2.0
ISC
Python-2.0
```

GPL/LGPL можно использовать после отдельной policy review; unlicensed repos — исключать из redistributable training corpus.

Храни provenance на **каждый example**:

```json
{
  "repo": "owner/name",
  "base_commit": "...",
  "fix_commit": "...",
  "license_spdx": "MIT",
  "issue_url": "...",
  "pr_url": "...",
  "created_at": "...",
  "collected_at": "2026-10-...",
  "source_hash": "..."
}
```

Для corpus, который можешь потом публиковать в paper track, разумно удалять лишние emails/author metadata; они не помогают repair policy.

### Сравнение датасетов

| Dataset | Размер / язык | Доступность и лицензирование | Пригодность для Gemma competition |
|---|---|---|---|
| **Kaggle Gemma 4 public** | 129 задач, Python — по текущему competition dataset, приведённому в условии | Kaggle Data metadata: Apache 2.0; snapshots/graphs/embeddings/wheels доступны участникам. citeturn23search1turn23search2 | **5/5.** Главный in-domain источник; очень мал для одного только training |
| **SWE-bench** | 2,294 full; 500 Verified; current docs также показывают Lite 534; основной benchmark — real GitHub issues | Official repo MIT; upstream code имеет собственные лицензии. citeturn29search0turn29search2 | **5/5.** Лучший out-of-repo validation + trace source |
| **SWE-Gym** | 2,438 executable Python tasks | Models/data/trajectories released авторами. citeturn26academia7 | **5/5.** Особенно ценны trajectories |
| **R2E-Gym** | несколько тысяч executable SWE tasks; exact current release size зависит от snapshot | Open agent-training environment; использовался DeepSWE | **5/5.** Хорош для RL/rejection sampling; pin exact release |
| **SWE-Universe** | 807,693 multilingual environments | Paper/framework опубликованы; фактическую availability конкретного subset надо сверять с release | **5/5 methodology**, **4/5 direct data**. Лучший miner blueprint. citeturn26academia6 |
| **Skywork-SWE** | >8K collected training trajectories в опубликованном model release | Open model/data ecosystem | **4.5/5.** Хорош для масштабирования long-horizon SFT. citeturn28search1 |
| **CodeXGLUE / Bugs2Fix** | CodeXGLUE: 14 datasets / 10 code-intelligence tasks; multilingual; включает code repair | Code MIT; datasets под C-UDA. citeturn29search3 | **2/5.** Хорош для atomic repair pretraining, плохо отражает repository-agent loop |
| **ManySStuBs4J** | Java: 12,598 bug commits / 25,539 changed statements / 7,824 SStuBs в малом варианте; большой вариант 86,771 commits / 153,652 statements | Public GitHub-mined corpus; upstream licenses нужно сохранять. citeturn29search4 | **1.5/5.** Хорош для edit primitives, но другой язык и слишком простые patches |
| **FixEval** | Python + Java competitive-programming fixes; exact filtered pair count зависит от release | Official repo; основан на Project CodeNet + rich test cases. citeturn29search5turn29academia7 | **2/5.** Полезен для test-driven correctness, не repo navigation |
| **HumanEval+** | 164 Python synthesis tasks, около 80× test amplification vs HumanEval | EvalPlus released; NeurIPS 2023. citeturn30search0turn30search10 | **1/5.** Smoke-test coding correctness, не SWE agent |
| **MBPP+** | 378 Python tasks; ~35× больше tests vs MBPP | EvalPlus public. citeturn30search0turn30search8 | **1/5.** Аналогично |
| **CommitFixes** | **Неоднозначно:** на 2026-10-02 я не нашёл в первичных источниках единственного канонического benchmark с этим точным именем, которому можно честно приписать один размер/license | **unspecified** | Не строил бы pipeline на этом имени без точной ссылки/version |
| **MoreFixes** | 2026 release: 43,357 CVEs, 9,972 GitHub projects, 47,616 unique commits в опубликованном release | Public research dataset | **2–3/5.** Много real patches, но security-heavy distribution |

Самая важная мысль здесь — не максимизировать количество patches. Тебе нужна **исполняемая verifiable data**. 100K commit diffs без reproducer значительно менее ценны, чем 10K tasks, где ты можешь автоматически доказать FAIL(base) → PASS(fix).


## Генерация agent traces и synthetic SWE data

### Какие traces обучать

Для Gemma важнее не «chain of thought» как текст, а **observable decision trajectory**:

\[
\text{issue}
\rightarrow \text{search}
\rightarrow \text{observation}
\rightarrow \text{read}
\rightarrow \text{hypothesis summary}
\rightarrow \text{edit}
\rightarrow \text{test}
\rightarrow \text{repair}
\rightarrow \text{submit}.
\]

Это особенно важно потому, что competition оценивает tool policy, а не красоту reasoning. Я бы обучал краткие decision summaries и tool calls, не длинные эссе между каждым действием.

### Trace schema

Например:

```json
{
  "instance_id": "project_1234",
  "repo": "owner/project",
  "base_commit": "012345...",
  "source": "mined_pr",
  "problem_statement": "...",

  "turns": [
    {
      "role": "assistant",
      "decision": "Need to localize the parser handling this option.",
      "tool": "search_similar_code",
      "args": {
        "query": "option parsing validation ..."
      }
    },
    {
      "role": "tool",
      "tool": "search_similar_code",
      "observation": "...",
      "observation_sha256": "..."
    },
    {
      "role": "assistant",
      "decision": "The top result is called from two paths; inspect callers.",
      "tool": "get_code_neighbors",
      "args": {
        "node": "pkg.module.function"
      }
    }
  ],

  "final_patch": "diff --git ...",

  "verification": {
    "baseline_with_test_patch": "fail",
    "candidate_targeted_tests": "pass",
    "candidate_full_verifier": "pass",
    "timeout": false
  },

  "labels": {
    "success": true,
    "minimal_patch": true,
    "task_family": "validation",
    "retrieval_quality": 0.93
  },

  "cost": {
    "tool_calls": 14,
    "model_output_tokens": 8124,
    "wall_seconds": 186.3
  }
}
```

### Trace types

| Trace | Как получить | Обучает | Использование |
|---|---|---|---|
| **Atomic localization** | issue → correct file/function | Retrieval | Analyzer SFT |
| **Graph navigation** | query → similar node → neighbors → subgraph | Competition graph usage | Analyzer/main SFT |
| **Patch-only oracle** | base + known reference diff | Edit primitive | Early skill training |
| **Full successful agent trajectory** | teacher runs from base with no reference patch | End-to-end agent behavior | Main SFT |
| **Failed → recovered** | сохранить первую ошибку и successful correction | Debug/reflection | SFT + preference |
| **Success/failure pair** | несколько rollouts одной task | Ranking | DPO |
| **Binary labelled rollout** | PASS/FAIL | Outcome alignment | KTO |
| **Self-play bug injection/repair** | mutate repo + create tests + repair | Generalization | RLVR / synthetic SFT |
| **Retrieval-noise trace** | inject irrelevant files / stale hypotheses | Recovery from bad context | Robustness SFT |
| **Compressed long trajectory** | summarize old observations | Context discipline | Long-horizon agent |

### Human developer replay

Самая высокая fidelity достигается, если восстановить chronology реального PR:

```text
issue created
↓
developer commits
↓
tests introduced
↓
implementation changes
↓
review corrections
↓
final merge
```

Но `git commit history != exact developer reasoning`. Не надо притворяться, что commit sequence является chain-of-thought. Используй его как **edit/action sequence**.

Хороший способ:

1. checkout parent;
2. применить commits по одному;
3. запускать affected tests;
4. строить AST delta;
5. преобразовать последовательность в abstract actions:
   `locate → inspect → modify → test → modify`;
6. LLM заполняет только короткие decision summaries;
7. всё execution-verifies.

### Synthetic teacher traces

Для каждого task я бы генерировал **4–8 diverse rollouts**:

```text
2 × lexical-first
2 × graph-first
2 × test-first
1 × minimal-context
1 × high-reasoning hard attempt
```

Sampling на teacher:

```yaml
temperature: 0.3-0.6
top_p: 0.9-0.95
n_rollouts: 4-8
max_agent_turns: 30-60
```

Но student Gemma на final inference я бы держал значительно детерминированнее.

Не оставляй только successes. Для каждой задачи полезно иметь:

```text
winner: full tests pass
near_winner: targeted tests pass, full verifier fail
bad_localization
bad_patch
unnecessary_large_patch
tool_loop
timeout
```

Это даёт почти идеальные DPO/KTO labels.

### Noise injection

Нужно специально обучать агент восстанавливаться после типичных ошибок:

- semantic retrieval возвращает похожий, но не тот symbol;
- test command отсутствует;
- command timeout;
- stack trace усечён;
- два одинаково вероятных call sites;
- false-positive graph neighbor;
- stale hypothesis;
- patch компилируется, но ломает backward compatibility;
- targeted test passes, regression test fails.

Я бы делал 10–20% traces с controlled noise. Это особенно важно потому, что hidden repositories будут отличаться от четырёх public repos.

### Verification policy

Synthetic trace становится positive только после:

```text
base + test_patch          => FAIL
base + generated_patch
     + test_patch          => PASS
```

Затем по возможности:

```text
existing regression suite => PASS
git diff --check           => PASS
compile/import smoke       => PASS
```

Reference patch нельзя показывать teacher при генерации end-to-end imitation trace: иначе модель учится угадывать уже известный answer distribution. Reference patch лучше использовать для **labels**: touched symbols, edit-size, patch semantic class, comparison и curriculum.

### Как использовать Qwen3.8, GLM и Kimi на 8×H200

#### Qwen3.8-27B: bulk trace factory

Official Qwen release описывает Qwen3.8-27B как dense 27B model с 262K native context и поддержкой vLLM/SGLang; Qwen приводит command examples с TP4, но на H200 он спокойно помещается и значительно меньшим TP из-за 141 GB VRAM. citeturn35search0turn35search1

Я бы начал с:

```text
GPU0 ... GPU7
Qwen3.8-27B BF16 or FP8
8 independent vLLM servers
```

Это даст намного больше diverse trajectories/hour, чем один TP8 server.

Использование:

```text
70% bulk tasks
atomic localization traces
failed/recovered traces
synthetic mutation explanations
patch review
```

#### Qwen3-Coder large teacher

Qwen3-Coder-480B-A35B имеет 480B total / 35B active и native 256K context, расширяемый до 1M. Это намного более серьёзный SWE teacher. citeturn35search7

FP8 weight lower bound около 480 GB позволяет TP8 на твоём узле с хорошим запасом. Это хороший candidate для hard 10–20% corpus.

#### GLM-5.3

GLM-5.3 — 744B-A40B; Z.ai прямо указывает, что прирост 5.3 относительно 5.2 получен post-training, с особым фокусом на complex coding и long-horizon tasks. Официально доступны FP8 weights и vLLM/SGLang serving. citeturn35search3turn35search9

Для 8×H200:

```text
744 GB FP8 raw weights
1128 GB aggregate HBM
=> theoretically feasible TP8
```

при условии HGX/NVSwitch-class topology и адекватного runtime overhead.

Я бы использовал его не для миллионов traces, а как **expert teacher для hard tail**.

#### Kimi K3

Kimi K3 имеет 2.8T total, 104B active, 1M context и MXFP4 weights. citeturn35search5turn35search6

Весовой lower bound:

\[
2.8\cdot10^{12}\times0.5\text{ byte}
\approx1.4\text{ TB}.
\]

Это больше 1.128 TB суммарной памяти твоих восьми H200 ещё до KV cache/runtime overhead. Поэтому single-node 8×H200 — плохой target для полного K3. Использовать API имеет смысл **только если правила соревнования разрешают external API/generated training data**. В доступной public Overview/Data документации я не нашёл достаточно явного пункта, чтобы утверждать это как разрешённое правило; этот момент следует считать **unspecified до проверки вкладки Rules**. citeturn25search0

### Мой teacher mix

Я бы делал:

```text
55% Qwen3.8-27B local
20% Gemma-4 self-generation
15% Qwen3-Coder / GLM-5.3 hard traces
10% human/reference-informed programmatic traces
```

Gemma self-generated traces нужны, потому что teacher/student mismatch реален: teacher может использовать navigation style, который маленькая student policy не умеет стабильно воспроизводить.

Самое ценное — **verified trajectories от текущей Gemma**:

```text
Gemma checkpoint A
  ↓ sample 8 rollouts
execution verifier
  ↓ select best 1-2
checkpoint B SFT/KTO
  ↓
repeat
```

Это ближе всего к competition objective.


## Training Gemma 4 на 8×H200

### Что именно мы обучаем

Competition требует `gemma-4-31b-it-qat-w4a16-ct` при inference. Google описывает этот suffix как **4-bit weights / 16-bit activations в compressed-tensors representation для vLLM/SGLang**. Gemma 4 31B — dense 30.7B, 60-layer model с context до 256K. citeturn33search0turn33search1

Для training я **не стал бы сразу пытаться backprop через competition compressed-tensors checkpoint**.

Более надёжный pipeline:

```text
official Gemma 4 31B IT / corresponding QAT-unquantized checkpoint
        ↓
NF4 QLoRA or BF16 frozen backbone + LoRA
        ↓
PEFT adapter.safetensors
        ↓
attach adapter to exact W4A16-CT competition model
        ↓
sentinel/logit equivalence tests
        ↓
exact competition harness evaluation
```

Google официально публикует QAT-unquantized variants для research/conversion и W4A16-CT для serving; QLoRA training Gemma через Transformers/TRL официально документирован. citeturn33search0turn36search0

Главный gate: module names и adapter targets должны совпадать с competition serving model.

### LoRA configuration

Google Gemma 4 QLoRA example:

```python
from peft import LoraConfig

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    modules_to_save=["lm_head", "embed_tokens"],
    ensure_weight_tying=True,
)
```

и отдельно отмечает, что target modules можно не задавать, чтобы PEFT применил Gemma 4 defaults. citeturn36search0

Для competition я бы начал агрессивнее:

```python
from peft import LoraConfig

peft_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
```

а затем ablation:

```text
r = 32 / 64 / 128
```

Но rank 128 имеет смысл только после проверки final harness constraints и adapter package size.

Другой сильный вариант PEFT — `target_modules="all-linear"`, который официальная PEFT документация рекомендует как QLoRA-style approach. citeturn36search3

Я бы сравнил:

```text
A: Gemma-default LM targets
B: all-linear
```

на одинаковом количестве train tokens.

### Curriculum

Мой основной curriculum:

```text
Stage A
Atomic SWE skills
localization / graph navigation / test selection / patch editing

        ↓

Stage B
Successful short agent trajectories
5–15 tool calls

        ↓

Stage C
Long-horizon traces
15–50 tool calls + recovery

        ↓

Stage D
DPO/KTO
success > failure
minimal success > bloated success

        ↓

Stage E
RLVR / GRPO
real execution reward

        ↓

Stage F
Rejection-sampling self-improvement
current Gemma → verified winners → final adapter
```

Kimi-Dev особенно сильно поддерживает первые три stages: его ключевой результат в том, что agentless localization/edit/self-reflection skills эффективно переносятся на полноценного agent. citeturn28academia11

### Рекомендуемые hyperparameters

Это **стартовые engineering priors**, а не параметры, опубликованные Google как optimum для этого competition.

| Stage | Seq len | LoRA | LR | Data / iterations | 8×H200 layout | Плановая VRAM |
|---|---:|---:|---:|---|---|---:|
| Atomic SFT | 8–16K | r=32–64, α=2r | `1e-4` | 10–30M high-quality tokens | DP8 QLoRA | ~35–70 GB/GPU |
| Agent SFT | 16–32K | r=64 | `5e-5–1e-4` | 30–100M tokens | DP8 or FSDP | ~55–110 GB/GPU |
| Long horizon | 32–64K | r=64–128 | `3e-5–7e-5` | best verified traces only | checkpointing + FSDP/seq-parallel where stable | ~80–135 GB/GPU |
| DPO | 16–32K | same adapter | `5e-6–2e-5` | 10K–50K pairs | DP/FSDP | ~70–130 GB |
| KTO | 16–32K | same | `5e-6–2e-5` | 20K–100K binary examples | DP/FSDP | ~70–130 GB |
| RLVR/GRPO | max traj 32–64K | r=64 | `5e-7–2e-6` | groups 4–8 | 4 rollout + 4 learner initially | workload-dependent |

Для всех SFT stages я бы использовал:

```yaml
optimizer: adamw
betas: [0.9, 0.95]
weight_decay: 0.01
warmup_ratio: 0.03
lr_scheduler: cosine
max_grad_norm: 1.0
bf16: true
gradient_checkpointing: true
packing: true
train_on_assistant_turns_only: true
```

Packing особенно полезен для коротких atomic traces; для full agent trajectories его нужно делать только с корректными attention boundaries.

### Expected memory and throughput

Точные numbers зависят от Transformers version, FlashAttention kernel, sequence distribution, checkpointing и quantization implementation. Поэтому следующие numbers — **capacity-planning estimates, не benchmark claims**.

Gemma 4 31B BF16 raw weights:

\[
30.7B\times2\text{ bytes}\approx61.4\text{ GB}.
\]

На 141 GB H200 это оставляет достаточно VRAM для PEFT activations при умеренных sequences. QLoRA backbone весит значительно меньше, хотя runtime metadata/scales делают фактическое потребление выше идеального 4-bit lower bound. Архитектура и memory capacity подтверждены официальными Google/NVIDIA specifications. citeturn33search1turn33search3

Я бы планировал примерно:

| Workload | Реалистичный planning order |
|---|---|
| 8–16K QLoRA SFT | ~4K–12K aggregate train tokens/s на 8×H200 |
| 32K long-horizon SFT | ~1.5K–5K aggregate tokens/s |
| Qwen3.8-27B trace generation | 8 independent one-GPU workers |
| Gemma 31B W4A16 inference | single-GPU serving feasible по model memory; exact throughput benchmark locally |
| Massive RL rollout | bottleneck обычно environment + decoding, не HBM capacity |

Первое, что я бы сделал на кластере, — не запуск training, а собрать `bench.py` и измерить:

```text
tokens/s
peak HBM
examples/s
sequence-length histogram
rollout wall time
Docker environment wall time
```

для 8K, 16K, 32K и 64K.

### SFT command skeleton

Google официально использует Transformers + TRL `SFTTrainer` для Gemma QLoRA. citeturn36search0

В production я бы имел примерно такой launch:

```bash
torchrun \
  --nproc_per_node=8 \
  train_sft.py \
  --model google/<exact-gemma4-31b-it-training-checkpoint> \
  --train_jsonl data/agent_sft.jsonl \
  --output_dir checkpoints/gemma4_swe_r64 \
  --max_seq_length 32768 \
  --learning_rate 5e-5 \
  --epochs 1 \
  --lora_rank 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --gradient_checkpointing \
  --bf16
```

Критично pin-ить:

```text
transformers
trl
peft
accelerate
torch
bitsandbytes
vllm
competition wheelhouse
```

и сохранять versions в metadata checkpoint.

### Checkpoint policy

Не выбирай checkpoint по training loss.

Сохранять каждые:

```text
~5–10M observed training tokens
или
250–500 optimizer updates
```

и оценивать по:

```text
ResolveRate
InvalidToolCallRate
NoPatchRate
MedianWallTime
ToolCallsPerSolved
PatchLOC
RegressionFailureRate
GraphToolUsage
```

Top-3 checkpoints хранить по **locked validation resolve rate**, а не по loss.

### DPO dataset

Очень сильная конструкция:

```json
{
  "prompt": "... full task + observation history ...",
  "chosen": "successful next action / successful trajectory",
  "rejected": "failed next action / failed trajectory",
  "metadata": {
    "chosen_full_pass": true,
    "rejected_full_pass": false
  }
}
```

Особенно полезные pairs:

```text
PASS minimal patch > FAIL
PASS minimal patch > PASS oversized patch
targeted+full PASS > targeted-only PASS
correct retrieval > irrelevant retrieval
recover after failure > repeated failed tool loop
```

TRL предоставляет native DPOTrainer и умеет работать вместе с PEFT/quantization. citeturn36search5

### KTO dataset

KTO почти идеально совпадает с binary grader:

```json
{"trajectory": "...", "label": true}
{"trajectory": "...", "label": false}
```

Но я бы не давал всем failures одинаковую ценность. Лучше stratify:

```text
+1.0 full pass
+0.3 near-pass / one regression
 0.0 clean failure
-0.2 invalid patch
-0.4 tool loop / timeout
```

Сам KTO objective принимает бинарные desirability labels; дополнительные gradations можно использовать для sampling/weighting вокруг trainer. citeturn34academia2

### RL reward

Финальный reward:

\[
R =
10\,\mathbf 1_{\text{full pass}}
+ 1.5\,r_\text{target tests}
+0.5\,r_\text{patch valid}
+0.2\,r_\text{import}
-0.1\,r_\text{waste}
\]

но `full pass` должен настолько доминировать, чтобы агент никогда не предпочёл красивый near-pass реальному solve.

Например:

```python
reward = 0.0

if patch_applies:
    reward += 0.5

if target_tests_pass:
    reward += 1.5

if full_verifier_pass:
    reward += 10.0

reward -= 0.01 * min(tool_calls, 40)
reward -= 0.001 * min(changed_loc, 500)
```

LOC/tool penalties должны быть **tiny tie-breakers**, иначе agent начинает reward-hack минимальность.

### Multi-adapter routing

Competition явно разрешает разные adapters на разных `LlmAgent`. citeturn38search0

Я бы тестировал только два:

```text
main_lora
  localization + coding + testing + submission

analyzer_lora
  read-only retrieval + graph reasoning + root-cause report
```

Не делал бы 5–10 adapters. Каждый новый adapter создаёт:

- дополнительную inference variability;
- сложность regression testing;
- package/runtime risk;
- ещё одну точку отказа LoRA serving.

И, учитывая текущий community report о vLLM LoRA, сначала вообще нужен **prompt-only competitive baseline**. citeturn38search1


## Competition agent: архитектура, prompts, graph retrieval и evaluation

### Рекомендуемая архитектура

Kaggle предоставляет ровно те инструменты, которые нужны для очень сильного SWE loop: shell execution, file read/edit/write, status, patch submit, semantic code search и graph operations. Skills исполняются в persistent sandbox и их время списывается из общего budget. citeturn23search0turn37search1

Я бы использовал:

```mermaid
flowchart TD
    P[Problem statement] --> T[Root Gemma: fast triage]

    T -->|simple / obvious| L[Lexical + semantic localization]
    T -->|ambiguous / cross-file| A[Read-only Analyzer Agent]

    A --> G[Graph search:
similar code -> neighbors -> subgraph]
    G --> L

    L --> R[Read only relevant slices]
    R --> X{Cheap reproducer available?}

    X -->|yes| TEST0[Run targeted failing test]
    X -->|no| H[Form evidence-backed hypothesis]

    TEST0 --> H
    H --> E[Minimal edit]
    E --> T1[Targeted test]

    T1 -->|fail| D[Inspect failure + one repair loop]
    D --> E

    T1 -->|pass| DIFF[git diff / diff guard]
    DIFF --> T2{Cheap regression suite?}

    T2 -->|yes| REG[Run regression]
    T2 -->|no / budget low| S[Submit patch]

    REG -->|pass| S
    REG -->|fail| D
```

Принципиально **Analyzer не вызывается на каждой task**. Один дополнительный 31B agent-turn может стоить дорого в 12-hour aggregate limit.

### Retrieval fusion

Competition уже даёт embeddings и symbol graph. Их надо использовать не как replacement для `rg`, а как complementary signal.

Я бы делал retrieval score:

\[
S =
0.35S_{\text{semantic}}
+0.25S_{\text{lexical}}
+0.20S_{\text{graph}}
+0.10S_{\text{test adjacency}}
+0.10S_{\text{path prior}}
\]

Это heuristic starting point, не learned truth.

Workflow:

```text
problem statement
   ↓
extract 3–5 entities:
class/function/exception/config/domain noun
   ↓
rg exact terms
   +
search_similar_code(query1)
search_similar_code(query2)
   ↓
union top candidates
   ↓
get_code_neighbors(top 2–4)
   ↓
get_code_subgraph(selected)
   ↓
read only top code slices
```

RepoGraph показывает, что repository structural graph действительно улучшает как workflow, так и agentic SWE methods. Repoformer показывает другую важную вещь: retrieval стоит делать **selectively**, поскольку не каждый context полезен и лишний retrieval может только ухудшать generation. citeturn26search3turn27academia9

### Skills

Я бы вынес deterministic work в skills/scripts:

```text
skills/
├── repo_navigation/
│   ├── SKILL.md
│   └── scripts/
│       ├── repo_summary.py
│       ├── find_tests.py
│       └── changed_symbols.py
├── verification/
│   ├── SKILL.md
│   └── scripts/
│       ├── fast_pytest.sh
│       ├── diff_guard.py
│       └── import_smoke.py
└── patch_review/
    ├── SKILL.md
    └── resources/
        └── bug_patterns.md
```

Но skill scripts тоже тратят central runtime, поэтому скрипт должен заменять несколько model/tool turns, а не добавлять ceremony. Kaggle прямо указывает, что scripts выполняются в persistent Docker container и их execution time входит в central budget. citeturn37search1

### `agent.yaml`

Минимальная структура соответствует официальному competition format: root `agent.yaml`, `!include` prompts/configs, optional adapters/subagents/skills. citeturn37search1

Концептуально:

```yaml
name: gold_swe_agent
model: gemma-4-31b-it-qat-w4a16-ct

# Enable only after exact-harness LoRA sentinel passes.
adapter: main_lora

instruction: !include prompts/system.md

tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
  - search_similar_code
  - get_code_neighbors
  - get_code_subgraph

generate_content_config: !include configs/sampling.yaml
```

Для subagent/AgentTool я бы **копировал exact syntax из актуального `sample_submission/` и `HARNESS_README.md`**, поскольку competition compiler накладывает дополнительные ограничения поверх experimental Google ADK Agent Config. Google ADK действительно поддерживает YAML config, tools и AgentTool/subagents, но generic ADK docs не являются полной спецификацией competition compiler. citeturn33search2turn23search0

### Root system prompt

Я бы начал с такого компактного prompt:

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

В prompt я специально не заставляю модель писать длинный plan или CoT. При tight budget лучше короткая internal task state.

### Analyzer prompt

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

Это делает subagent не «вторым кодером», а context compressor.

### Sampling

Исходный sweep я бы сделал:

| Component | temperature | max output |
|---|---:|---:|
| Analyzer | 0.0–0.1 | 4–8K |
| Root | 0.15–0.3 | 8–16K |
| Teacher trace generation | 0.4–0.7 | 32–64K |
| RL rollouts | 0.7–1.0 | 32–64K |

SWE tasks выигрывают от diversity во время training rollouts, но single-shot competition inference — от большей воспроизводимости.

### Dynamic time budget

Если hidden suite содержит примерно 120 задач, как указано в предоставленном описании dataset:

\[
\frac{12\text{ h}\times60}{120}\approx6\text{ minutes/task}.
\]

Я бы не выдавал всем 6 минут одинаково.

Сначала за 30–60 секунд оценить complexity:

```text
A easy:
single-file / clear symbol / direct test
budget ~2–3 min

B medium:
cross-function / moderate debugging
budget ~5–6 min

C hard:
multi-file / unclear symptoms / complex tests
budget ~8–12 min

D environment-broken / hopeless:
early patch or early exit
```

Unused budget из easy tasks переносится в long tail.

`get_status()` должен быть частью policy, поскольку competition предоставляет live budget status. citeturn23search0

Kaggle staff отдельно сообщил в discussion, что patch validation ориентировочно занимает около двух часов, если patch есть для каждой task, а validation не входит в 12-hour agent limit; это staff estimate, не SLA. citeturn23search4

### Evaluation protocol

Самая большая Kaggle-ошибка — улучшать score на тех же 129 public tasks, из которых обучается adapter.

Я бы сделал три evaluation tiers.

**In-domain locked temporal CV.**

Для каждого public repo сортировать по `created_at` и держать последние 20–30% как validation. Ни patch, ни traces этих tasks не могут попадать в training.

**Out-of-repo validation.**

SWE-bench/SWE-Gym repositories, отсутствующие в public Kaggle set. Это проверяет generalization к hidden private repos. SWE-bench full содержит 2,294 tasks, Verified — 500. citeturn29search0

**Exact-harness replay.**

Финальный candidate обязан прогоняться через competition environment, model serving stack и packaging format.

Основная таблица эксперимента:

```text
                 solve   invalid   no_patch   median_s   p90_s   calls
baseline prompt
+ graph retrieval
+ analyzer
+ skills
+ SFT r32
+ SFT r64
+ long SFT
+ DPO
+ KTO
+ RL
```

Дополнительно разбивать tasks:

```text
localization
API behavior
validation
serialization
async
HTTP semantics
typing
compatibility
exception handling
rendering
```

### Статистика

На 129 tasks одна дополнительная решённая задача — уже примерно 0.78 percentage point. Поэтому мелкие score deltas очень шумные.

Для сравнения A/B я бы использовал:

- paired per-task outcomes;
- McNemar test;
- bootstrap CI по задачам;
- минимум 2–3 inference seeds для sampling-sensitive configs.

Побеждает не checkpoint с `+2 tasks` на одном seed, а изменение, которое стабильно помогает нескольким folds/task families.


## Практический gold plan до дедлайна

### Что я бы приоритизировал

Порядок вложения времени:

| Priority | Работа | Почему |
|---:|---|---|
| **P0** | Exact local harness + baseline | Без этого все training gains недостоверны |
| **P0** | LoRA sentinel test | Сейчас есть реальный integration risk |
| **P0** | Locked CV | Не дать себе переобучиться на 129 tasks |
| **P1** | Graph+lexical retrieval policy | Дешёвый большой potential gain |
| **P1** | Verified trajectory factory | Основа всех последующих stages |
| **P1** | Skill + long-horizon SFT | Самый надёжный learned gain |
| **P2** | DPO/KTO | Дешевле RL, хорошо использует failures |
| **P2** | Dynamic runtime scheduler | Может дать leaderboard gain без training |
| **P3** | RLVR | Очень мощный, но высокий infra risk |
| **P3** | Multiple specialized adapters | Только после доказанного one-adapter baseline |
| **P4** | Swarm/many subagents | Скорее съест 12-hour budget |

### Gantt до финала

```mermaid
gantt
    title Gemma 4 gold roadmap — 2 Oct to 2 Dec 2026
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b

    section Harness
    Exact baseline + packaging        :a1, 2026-10-02, 5d
    LoRA sentinel / runtime tests     :a2, 2026-10-02, 7d
    Locked CV infrastructure         :a3, 2026-10-05, 7d

    section Data
    Git / PR executable miner         :b1, 2026-10-06, 12d
    External SWE environment build    :b2, 2026-10-10, 15d
    Trace factory                     :b3, 2026-10-14, 25d

    section Agent
    Retrieval + graph policy          :c1, 2026-10-06, 10d
    Skills / analyzer                 :c2, 2026-10-12, 10d
    Budget scheduler                  :c3, 2026-10-20, 10d

    section Training
    Atomic skill SFT                  :d1, 2026-10-17, 8d
    Long-horizon SFT                  :d2, 2026-10-24, 10d
    DPO / KTO                         :d3, 2026-11-02, 9d
    RLVR compatibility + training     :d4, 2026-11-08, 14d
    Final distillation                :d5, 2026-11-18, 8d

    section Deadlines
    Paper freeze                      :milestone, p1, 2026-11-12, 0d
    Entry / team merge                :milestone, p2, 2026-11-25, 0d
    Final model freeze                :p3, 2026-11-26, 4d
    Final submission                  :milestone, p4, 2026-12-02, 0d
```

Эти competition deadlines соответствуют текущей официальной странице Kaggle. citeturn23search0

### Неделя за неделей

#### Неделя Oct 2–8 — baseline, а не training

К концу недели должны существовать:

```text
baseline_no_lora.zip
exact local serving
full 129-task evaluation
per-task traces
wall-time profiler
locked folds
LoRA sentinel
```

Запустить абляции:

```text
prompt v0
prompt + lexical search policy
prompt + graph
prompt + analyzer
prompt + graph + analyzer
```

Если analyzer не даёт ≥ несколько стабильных tasks на locked CV или слишком увеличивает runtime — он становится conditional-only.

#### Неделя Oct 9–15 — data factory

Цель:

```text
5K–20K candidate PRs
1K–3K fully verified executable tasks
```

Главный bottleneck здесь — environment reproduction, не LLM generation.

Начать Qwen3.8 trajectory generation, но всё сохранять вместе с execution outcome.

#### Неделя Oct 16–22 — skill SFT

Собрать:

```text
localization traces
graph retrieval traces
test selection
single-edit repair
reflection/recovery
```

Обучить:

```text
r32
r64
all-linear vs default-target
```

Не более нескольких серьёзных runs; на locked CV выбрать architecture.

#### Неделя Oct 23–29 — long-horizon SFT

Теперь использовать только verified end-to-end successes.

Curriculum:

```text
short successes
→ medium trajectories
→ hard recovery traces
```

Запустить iterative self-generation текущей Gemma.

#### Неделя Oct 30–Nov 5 — preference training

Собирать 4–8 rollouts/task.

Создать:

```text
10K–50K DPO pairs
или
20K–100K KTO labels
```

Сравнить:

```text
SFT
SFT+DPO
SFT+KTO
```

по resolve rate **и runtime**.

#### Неделя Nov 6–12 — RL gate + paper

До 12 ноября есть paper deadline. citeturn23search0

48-hour engineering gate:

```text
Can Gemma4 train stably on multi-turn RL?
Can rollout workers interact with Docker tasks?
Can adapters be exported to competition runtime?
Does RL improve held-out solve rate?
```

Если нет — **закрыть RL ветку** и вкладываться в rejection sampling + KTO.

Paper уже можно строить вокруг:

> graph-conditioned trajectory curriculum + execution-verified post-training for local SWE agents.

Это достаточно оригинальная и competition-aligned research story.

#### Неделя Nov 13–19 — hard-tail optimization

Кластер использовать для:

```text
hard trace teacher generation
Gemma self-play
failure clustering
task-type-specific curriculum
```

Особенно изучать tasks, где:

```text
correct file found, patch wrong
wrong file
tests never run
tests expensive
model loops
model over-edits
```

Каждая категория требует отдельного fix.

#### Неделя Nov 20–26 — freeze

Entry/team deadline 25 ноября. citeturn23search0

После 23–24 ноября я бы **перестал менять training data pipeline**.

Сосредоточиться на:

```text
packaging
LoRA serving
L4x4 runtime
timeouts
no-patch bugs
yaml errors
adapter path errors
skill execution
archive integrity
```

#### Неделя Nov 27–Dec 2 — leaderboard deployment

Не тренировать новую архитектуру в последний день.

Держать минимум:

```text
submission_A:
best prompt-only / safe

submission_B:
best SFT adapter

submission_C:
best SFT+preference/RL
```

Если LoRA runtime всё ещё подозрителен, prompt-only candidate является реальным страховочным submission.

### Оставшиеся три недели из «12-недельного» плана

С 3 декабря они уже не могут повлиять на competition result.

Использовать их для:

```text
Week 10: reproduce final artifacts
Week 11: paper revision / open-source cleanup
Week 12: postmortem and larger SWE study
```

То есть для gold **реальный план — 8 недель и 5 дней**, а не 12.


## Финальная стратегия: что, скорее всего, отделит gold от среднего решения

Gold-система, на мой взгляд, должна выглядеть не как «Gemma 4 + большой prompt», а как замкнутый learning system:

```text
               ┌───────────────────┐
               │ GitHub / SWE data │
               └────────┬──────────┘
                        ↓
              executable environments
                        ↓
                 teacher rollouts
                        ↓
                real test verification
                ↙       ↓        ↘
          successes  near-fails  failures
             ↓          ↓          ↓
            SFT       DPO/KTO     RLVR
                ↘      ↓       ↙
                   Gemma 4
                      ↓
             competition agent
                      ↓
              trajectory logging
                      ↓
               failure analysis
                      ↓
             next training round
```

### Что я считаю наиболее вероятными источниками leaderboard gain

**Первый — localization accuracy.**  
Плохая модель с правильным файлом иногда починит bug. Отличная модель, ушедшая в неправильный subsystem, почти никогда. SWE-agent, Agentless, RepoGraph и Kimi-Dev все поддерживают приоритет localization/navigation. citeturn27search0turn27academia7turn26search3turn28academia11

**Второй — verified trajectory quality.**  
Лучше 20K полностью исполненных, clean trajectories, чем миллион text-only patch examples. SWE-Gym, SWE-Master, DeepSWE и SWE-Universe показывают именно движение к execution-grounded training. citeturn26academia7turn26search2turn28search2turn26academia6

**Третий — использование failures как training signal.**  
Каждый generated failure — не мусор, а negative example для DPO/KTO или RL. KTO особенно хорошо совпадает с бинарной природой competition. citeturn34academia2turn36search4

**Четвёртый — runtime discipline.**  
12 часов на весь suite превращают tool efficiency в часть model quality. Kaggle оценивает конечный patch pass rate, а не количество рассуждений. citeturn23search0

**Пятый — graph tools как conditional accelerator, а не ritual.**  
Использовать embeddings/graph, когда lexical search недостаточен; не платить graph-call overhead на очевидной single-file bug. RepoGraph и Repoformer вместе дают очень сильное теоретическое обоснование именно такой политики. citeturn26search3turn27academia9

**Шестой — self-play.**  
После того как реальный mined corpus насыщается, заставить teacher придумывать test-defined regressions на permissive Python repos и затем их ремонтировать. Self-Play SWE-RL 2026 показал заметное улучшение даже без human-labelled issues. citeturn26search0

**Седьмой — не переобучиться на public leaderboard.**  
Четыре public project families слишком легко превратить в набор project-specific tricks. Hidden set, по описанию соревнования, построен сходным pipeline, но на private repositories; следовательно, transferable localization/testing behavior важнее memorized FastAPI/Rich/Requests/HTTPX idioms.

### Что я бы не делал

Я бы не начинал с full fine-tuning: LoRA/QLoRA естественно соответствует submission format и намного быстрее позволяет делать ablations. Google официально поддерживает PEFT/QLoRA для Gemma. citeturn36search0turn36search2

Я бы не делал agent swarm из пяти Gemma instances. Каждый subagent — тот же dense 31B model, а global 12-hour budget делает redundant deliberation особенно дорогой. Competition действительно позволяет multi-agent/adapters, но разрешённая возможность не означает, что это оптимально. citeturn38search0

Я бы не обучал reward на similarity к reference patch как основной signal. Два семантически эквивалентных fixes могут иметь совершенно разные diffs; competition objective — tests pass.

Я бы не делал surrogate execution единственным verifier: SWE-World показывает его ценность для scaling, но финальная competition semantics — реальная validation. citeturn28academia12

Я бы не хранил massive raw repository context в model prompt. Gemma 4 действительно поддерживает до 256K context, но больше context не означает лучшее SWE решение; selective retrieval позволяет экономить latency и уменьшать distraction. citeturn33search1turn27academia9

### Минимальный набор экспериментов, после которого я решал бы, что тренировать дальше

| Experiment | Вопрос |
|---|---|
| Base prompt vs structured prompt | Насколько слаб scaffold? |
| lexical vs lexical+semantic | Даёт ли embeddings measurable gain? |
| + graph expansion | Даёт ли graph hidden-like generalization? |
| root-only vs conditional analyzer | Окупает ли subagent latency? |
| SFT r32 vs r64 | Нужна ли capacity? |
| short-only SFT vs curriculum | Нужны ли long trajectories? |
| SFT vs SFT+DPO | Используются ли negatives? |
| DPO vs KTO | Что лучше использует PASS/FAIL labels? |
| preference model vs rejection iteration | Нужен ли полноценный RL? |
| RLVR vs best offline method | Стоит ли infra complexity? |
| teacher mix ablation | Нужны ли massive frontier teachers? |
| graph-trace SFT vs prompt-only graph | Учится ли модель пользоваться graph правильно? |
| no-LoRA vs LoRA exact Kaggle runtime | Работает ли adapter вообще? |

Именно последний тест сейчас должен быть первым.

### Gold checklist

К моменту model freeze у тебя должны быть одновременно:

- exact competition-compatible agent archive и reproducible build;
- prompt-only fallback;
- LoRA adapter с доказанным logit effect в exact runtime;
- strict holdout, который никогда не видел training patches;
- несколько тысяч **execution-verified** SWE environments;
- десятки тысяч verified/rejected agent trajectories;
- model, обученная отдельно localization/navigation primitives;
- long-horizon SFT;
- preference/outcome training;
- graph/semantic retrieval policy;
- deterministic skills для дешёвых repetitive operations;
- dynamic per-task budget;
- detailed failure taxonomy;
- L4x4 runtime profile, потому что final Kaggle hardware, а не твои H200, определяет submission latency;
- несколько independently packaged final candidates.

Моя итоговая ставка для **наиболее вероятной gold-конфигурации** на 2 октября:

```text
Gemma 4 31B QAT W4A16
+
LoRA r64 main policy
+
possibly r32 analyzer adapter
+
skill-prior SFT
+
30–100M tokens of verified agent SFT
+
10K–50K execution-derived preference pairs
+
KTO/DPO
+
small RLVR or rejection-self-training stage
+
lexical + semantic + code-graph retrieval
+
conditional read-only analyzer
+
minimal-patch test-driven system prompt
+
strict dynamic 12-hour scheduler
```

А наиболее вероятная **ошибочная** стратегия:

```text
train huge LoRA
+
very long reasoning
+
many subagents
+
always call every graph tool
+
no strict CV
+
optimize public 129 tasks
+
assume adapter works
```

Современный SOTA SWE-agent research за 2024–2026 годы фактически сходится к одному выводу: сильная coding model становится сильным software engineer не тогда, когда просто «думает дольше», а когда она обучена **правильно локализовать код, выбирать информативные actions, получать execution feedback и превращать его в следующий правильный action**. SWE-Gym, Kimi-Dev, SWE-Master, DeepSWE, SWE-Universe и Self-Play SWE-RL дают почти все составные части такой системы. citeturn26academia7turn28academia11turn26academia5turn28search2turn26academia6turn26search0

С твоими **8×H200** compute, скорее всего, перестаёт быть главным ограничением. Главными ограничениями становятся **качество executable data, exact-match с competition harness, качество agent policy и скорость итерации экспериментов**. Именно туда я бы направил основную часть оставшихся до 2 декабря 61 дня. citeturn33search3turn23search0