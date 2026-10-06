# Gemma 4 Developer Agent — Kaggle competition

Order: **harness → prompts/skills → executable GitHub tasks → verified teacher
trajectories → Gemma training**. Early SFT is currently disabled.

| Working document | Purpose |
|---|---|
| [Main skill](skills/gemma4-developer-agent/SKILL.md) | Competition constraints, phase order and gates |
| [Linux startup](skills/gemma4-developer-agent/startup.md) | Pinned runtime, explicit vLLM serving and sample compatibility check |
| [Active plan](about_task/gpt_research/deep-research-report.md) | Strategy grounded in actual data; reviewed 2026-10-06 |
| [Validation cv_v1](skills/gemma4-developer-agent/validation.md) | Dev75 / selection27 / final27; smoke13; external repo gate |
| [Experiments](experiments/README.md) | Canonical experiment_v2 contract and run index |
| [Harness/prompts/recovery](skills/gemma4-developer-agent/optimization.md) | Reproductions, improvements and corrected retrieval |
| [Mining/trajectories](skills/gemma4-developer-agent/mining.md) | Reproducible tasks, verifiers and teacher contracts |
| [Dataset tools](skills/gemma4-developer-agent/data-tools.md) | Ready discovery, environment, cleaning and generation tools |
| [Later training](skills/gemma4-developer-agent/training.md) | SFT/distillation/RL candidates and compatibility gates |
| [Research registry](skills/gemma4-developer-agent/reference.md) | Primary repositories/papers, 2026 methods and transfer limits |
| [Discussions](about_task/discussions_index.md) | Dated full API snapshot and completeness evidence |

Actual `cv_v1` IDs are frozen. Unused original placeholders were removed; the real
split was renamed without resampling or changing ID hashes. Final remains closed
throughout training and opens once after all configurations are frozen.
The [GitHub collection pipeline](src/gemma4_agent/data_pipeline/README.md) has a local
CPU pilot: 120 listed PRs, 16 normalized candidates and three reviewed execution-verified
tasks. Broad external validation, baseline model scores, a mined training corpus,
trajectories, training and submissions are **not completed**.
Public metadata and authorized all129 gold/base environment audits are recorded in
the access log; local-final claims are qualified. Held-out health details stay outside
published development artifacts. Independent external_blind confirmation remains mandatory.

## Development

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). Dependencies and tool settings
are defined in [pyproject.toml](pyproject.toml); [uv.lock](uv.lock) pins the environment.

```bash
make setup         # Sync the locked environment and install pre-commit hooks.
make check         # Ruff lint/format, ty, pytest and project integrity.
make format        # Safe lint fixes and formatting.
make split-check   # Verify cv_v1 when local data/tasks.jsonl is available.
make pre-commit    # Run the Git checks over the repository.
```

Run individual checks with `make lint`, `make typecheck`, `make test` or `make docs-check`.
`make help` lists all targets. Git hooks enforce Ruff lint, Ruff formatting and ty
using the same locked tools as the Makefile. All maintained Python scripts, including
Kaggle skill helpers, participate; downloaded task repositories and immutable run
snapshots are source data. Tests run offline on synthetic fixtures and temporary files.
Project integrity checks validate local links/heading anchors, reachability of skill
resources, the repo discovery link, frozen split hashes, and discussion index/source
consistency. They do not establish solver performance or effective runtime loading.

Keep functions focused and interfaces typed. Validate external data at boundaries,
use normal module imports, and test behavior with pytest fixtures/parameterization.
Routine edits update files in place. Experiments test a concrete idea and retain
exact inputs, metrics and outcomes. Installation, dependency resolution, smoke/debug
checks and gold-patch audits use ignored `.runtime/diagnostics/`; they never enter
the experiment index. `make docs-check` enforces this distinction.

Reusable data/training/validation/trajectory logic grows under `src/gemma4_agent/`;
`scripts/` contains CLI entry points and small operational helpers. Existing helpers
migrate when their responsibilities change. Project entry points and tests include:

| Scripts | Tests | Responsibility |
|---|---|---|
| [scripts/runtime/](scripts/runtime/) | [tests/runtime/](tests/runtime/) | Runtime assets, compatibility and sample serving |
| [scripts/validation/](scripts/validation/) | [tests/validation/](tests/validation/) | Frozen splits and evaluation metrics |
| [scripts/discussions/](scripts/discussions/) | [tests/discussions/](tests/discussions/) | Discussion collection and snapshot integrity |
| [scripts/quality/](scripts/quality/) | [tests/quality/](tests/quality/) | Maintained documents, links and skill integrity |
| [scripts/data_pipeline/](scripts/data_pipeline/) | [tests/data_pipeline/](tests/data_pipeline/) | Thin entry point for [data pipeline logic](src/gemma4_agent/data_pipeline/) |

Reuse an existing topic for new helpers and tests; add a topic when its responsibility
is new. Keep standalone files out of the directory roots. Run project CLIs from the
repository root as `uv run --locked python -m scripts.<topic>.<module>`; Makefile targets
use these module paths. Python annotations work without `from __future__ import annotations`;
Ruff prevents reintroducing that import. Downloaded sources and frozen run inputs
remain unchanged.
Maintained Python files have no opening module docstrings; function/class docstrings
are allowed.

All maintained project text is English. Current source data is preserved verbatim.
Update documents in place; do not retain superseded research copies or audit folders.
Do not commit large local data/model assets or `.env`. Record data hashes, environment
versions and provenance in every run; authentication guidance is in [skills](skills/README.md).
