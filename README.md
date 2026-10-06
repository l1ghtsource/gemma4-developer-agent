# Gemma 4 Developer Agent

Research and tooling for the Kaggle competition: evaluate coding-agent harnesses
and prompts, construct executable GitHub tasks, collect verified trajectories,
and later train compatible Gemma adapters.

## Start here

| Need | Document |
|---|---|
| Research priorities and next comparisons | [Research plan](about_task/gpt_research/deep-research-report.md) |
| Agent workflow and phase-specific instructions | [Project skill](skills/gemma4-developer-agent/SKILL.md) |
| Setup and local evaluation | [Runtime guide](runtime/README.md) |
| Experiment results | [Run index](experiments/README.md) |
| GitHub data collection | [Data pipeline](src/gemma4_agent/data_pipeline/README.md) |
| Official sources and discussions | [Source index](about_task/README.md) |

## Development

Use Python 3.13 and the locked uv environment:

```bash
make setup
make check
make split-check  # Requires the downloaded local task data.
```

`make help` lists project commands. Serving and evaluation use a separate Linux
Python 3.12 environment; see the runtime guide before starting GPU work.

Reusable logic lives in `src/gemma4_agent/<topic>/`, CLI entry points and small
operational helpers in `scripts/<topic>/`, and tests in `tests/<topic>/`.
Development conventions are maintained in [AGENTS.md](AGENTS.md).
Large models, datasets, runtime logs and credentials are excluded from Git.
