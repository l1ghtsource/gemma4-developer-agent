---
name: gemma4-developer-agent
description: >-
  Build and evaluate Gemma 4 Developer Agent Kaggle submissions; compare harnesses
  and prompts, construct executable GitHub tasks, collect verified teacher
  trajectories, and post-train compatible Gemma LoRA adapters.
---

# Gemma 4 Developer Agent

Start from the [research plan's current gate](../../about_task/gpt_research/deep-research-report.md#current-completion-status).
Its phase order and completion criteria determine the next work. Read only the
references relevant to that work; do not load the whole source or paper archive.

| Work | Read |
|---|---|
| Evaluation, data access or candidate selection | [validation.md](validation.md), active cv_v2; historical cv_v1 stays frozen |
| Registering or interpreting a research run | [experiments.md](experiments.md), [run index](../../experiments/README.md) |
| Linux installation, serving or environment diagnosis | [Runtime guide](startup.md) |
| Harness, retrieval, prompts or recovery comparisons | [optimization.md](optimization.md) |
| Task construction, verifier or teacher trajectories | [mining.md](mining.md) |
| Choosing ready data tools | [data-tools.md](data-tools.md) |
| Gemma training after its gates | [training.md](training.md) |
| A method's source and applicability | Relevant section of [reference.md](reference.md) |
| Competition rules or organizer claims | Relevant source in [about_task](../../about_task/README.md) |

For a comparison, reproduce the relevant method under a declared common protocol,
then improve and ablate it. Use complete execution outcomes and measured cost to
keep or reject candidates. Published scores and technical probes are not local gains.
Record selected source versions and the actual solver artifacts through experiment_v2.

This skill guides the research agent. The scored solver receives only deployment
instructions/tools explicitly packaged in its YAML, the sanitized issue and base
repository. Research documents, split metadata, source archives and evaluator labels
stay outside its context and sandbox. Check effective prompt/tool loading in traces.
The repo discovery link `.agents/skills/gemma4-developer-agent` points to this folder.
