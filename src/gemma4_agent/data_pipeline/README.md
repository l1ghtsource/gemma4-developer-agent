# Historical GitHub task pipeline

The Mac controller collects historical Python issue/PR tasks and builds Linux amd64
Python 3.12 Docker environments. Reusable logic lives here; the
[CLI](../../../scripts/data_pipeline/run.py) provides stage commands. Task, verifier
and trajectory requirements are owned by [mining.md](../../../skills/gemma4-developer-agent/mining.md).
Tool adoption and source audits are in [data-tools.md](../../../skills/gemma4-developer-agent/data-tools.md).

## Run the pilot

Use GitHub CLI authentication and Docker Desktop from the repository root:

```bash
uv sync --locked --extra mining
uv run --locked --extra mining python -m scripts.data_pipeline.run collect --limit 40
uv run --locked --extra mining python -m scripts.data_pipeline.run verify --limit 6
uv run --locked --extra mining python -m scripts.data_pipeline.run review \
  --task-id owner__repo-123 --decision accepted \
  --note 'The original issue specifies the behavior exercised by the withheld tests.'
uv run --locked --extra mining python -m scripts.data_pipeline.run export
```

The [pilot configuration](../../../configs/data_pipeline/pilot.json) defines repository
families and environment profiles. Default storage is ignored `data/pipelines/pilot-v2/`;
`--output` selects another run. Configuration is frozen on first use. Reuse the same
output to resume; use a new output for changed methods or environments. Cached GitHub
responses and exact-commit repositories can be shared explicitly between runs.

## Broad discovery and collection

[discovery.json](../../../configs/data_pipeline/discovery.json) owns repository filters,
owner reservations, dates and split policy. Discovery partitions star/date ranges
around GitHub's search cap and retains queries, source hashes and count mismatches.
This is a dated API-visible inventory, not proof of complete GitHub coverage.
Selection/blind receive repository metadata only; task collection excludes their owners.

```bash
uv run --locked --extra mining python -m scripts.data_pipeline.launch \
  --output data/pipelines/github-scale-v1 --pr-limit 100 --max-tasks 2000
```

The persistent launcher runs discovery, development PR indexing and bounded historical
normalization. It freezes inputs under `.runtime/diagnostics/data-pipeline/`, records
PID/log paths in `active-launch.json`, and prevents duplicate active launches for an
output. Rate limits and transient errors have recorded retry policies; stopped runs
resume from caches/checkpoints. Increasing only the normalization budget is supported;
changed selection methods require a new output.

Individual stages are available through `scripts.data_pipeline.run discover`, `queue`
and `collect --queued`. See CLI help for their configuration/output arguments.
Broad collection does not automatically build Docker images, call models, generate
teacher trajectories or mark tasks training-eligible.

## Reports and exported inputs

| Artifact | Meaning |
|---|---|
| `discovery-report.json` | Repository inventory and discovery completeness diagnostics |
| `tasks/queue-report.json` | Indexed development repositories and PR candidates |
| `tasks/collection-report.json` | Normalized historical tasks and rejection reasons |
| `build-status.json`, `build-report.json` | Controller stage/progress and completion |
| `export/solver/` | Sanitized tasks, base-only snapshots and AST symbols |
| `export/evaluator/` | Gold, withheld tests, required F2P/P2P and verifier metadata |
| `export/harbor/` | Separate instruction, environment, oracle and verifier artifacts |

Keep evaluator exports outside solver/training mounts. Execution acceptance and a
hash-bound issue/test-alignment and leakage review are both required before export.
Candidate counts, native validity, competition compatibility and training eligibility
are separate states.

## Measured pilot and remaining work

The 2026-10-06 technical pilot used Click, more-itertools and Lark:

| Stage | Count |
|---|---:|
| Listed PRs | 120 |
| Normalized candidates | 16 |
| Considered for verification | 6 |
| Executed after excluding one duplicate | 5 |
| Native execution PASS | 4 |
| Reviewed and exported after one solution-leak rejection | 3 |

The exports are more-itertools PRs 1193/1248 and Click PR 3769, with F2P counts
1/2/6 and P2P counts 726/737/1957. Both verification repetitions and full-suite
reference runs are retained in ignored pilot storage. This is construction evidence;
no builder comparison or completed external validation set is claimed.

Current limits: Lark's test submodule is unsupported; near-duplicate detection does
not provide code-semantic deduplication; related-owner/mirror and benchmark-component
audits are unfinished. New repository environment profiles and competition protected-file
restoration need validation. Harbor export was smoke-tested, but full orchestration,
solver egress control and process isolation remain gates before teacher collection.
