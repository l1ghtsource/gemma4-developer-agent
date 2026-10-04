# Experiments index

All local validation runs for the Gemma 4 Developer Agent competition live here.

Rules (from [`skills/gemma4-developer-agent/SKILL.md`](../skills/gemma4-developer-agent/SKILL.md)):

- One folder per experiment: `YYYY-MM-DD_NNN_short-slug/`
- Always: `experiment.md`, `metrics.json`, `per_task.jsonl`, `config/`, `logs/`, `splits/`
- LORO runs also need `metrics_by_fold.json`
- Template: [`skills/gemma4-developer-agent/experiment-template.md`](../skills/gemma4-developer-agent/experiment-template.md)
- Locked split: [`_splits/cv_v1/`](./_splits/cv_v1/) — **smoke → LORO-dev → final_holdout** (do not mutate)

## Protocols

| protocol | use |
|---|---|
| `smoke` | Harness / env debug only |
| `loro` | Primary keep/reject for harness + prompts |
| `final_holdout` | Ship gate; Phase C train holdout |

## Index

| exp_id | phase | protocol | parent | resolve_rate | median_wall_s | decision | one-line change |
|---|---|---|---|---:|---:|---|---|
| _(none yet)_ | | | | | | | |

## Splits

| split_id | path | note |
|---|---|---|
| `cv_v1` | [`_splits/cv_v1/`](./_splits/cv_v1/) | Temporal final holdout (~20%/repo) + LORO on remaining ~80% |
