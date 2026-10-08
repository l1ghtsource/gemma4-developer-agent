# Competition intelligence

Project: [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent).

| Path | Contents |
|---|---|
| [overview.md](overview.md) / [data-description.md](data-description.md) / [rules.md](rules.md) | Cached official source pages; recheck upstream before changing constraints |
| [discussions_index.md](discussions_index.md) / [JSON](discussions_index.json) | Topic lookup for the dated snapshot |
| [Snapshot manifest](discussions_snapshot/2026-10-07/manifest.json) | Full bodies, paginated nested comments, fetch metadata and completeness hashes |
| [Active research](gpt_research/deep-research-report.md) | English plan using cv_v1 and harness/prompts before traces/train |

Canonical [validation](../skills/gemma4-developer-agent/validation.md): cv_v2 external317; historical cv_v1 remains frozen.
Discussion completeness means all API-visible topics for this account at the stable
dated inventory, with full bodies, exhausted comment pagination and matching counts.
Check the snapshot manifest; deleted/private content and future updates are outside scope.
Use this full snapshot as the discussion source; an empty CLI projection never proves
an empty topic. Maintain one active research plan and update it in place.

For competition work, read the overview/rules; for data and runtime work, read the
data description together with local data/HARNESS_README.md and the pinned kit.
Use the discussion index to locate relevant topics, then inspect their topic.json and
comments.json. Check manifest timestamps: a complete dated snapshot is not a claim
about later posts. Original source formatting/relative web links are preserved;
they are not repo instructions or locally executable paths. The active plan/skill
distinguishes cached claims from observations and exact-version probes.

Keep these sources in the research context. Do not bulk-feed the forum archive,
task-specific discussions or labelled data to a solver, prompt optimizer or trainer.

Refresh using the existing authenticated environment; do not print or paste tokens:

```bash
uv run --locked python -m scripts.discussions.refresh_discussions --out about_task/discussions_snapshot/2026-10-07
```

Choose a new dated output directory for a full refresh. Add `--resume` when resuming
an interrupted pull; it reuses cached topics whose listing metadata is unchanged.
KAGGLE_API_TOKEN is read from ignored .env. The downloader retries rate limits,
preserves original source text as JSON and records failures instead of claiming success.
Prefer latest organizer replies plus the exact pinned runtime; participant reports are
hypotheses until reproduced. Every maintained summary, contract and template is English.
