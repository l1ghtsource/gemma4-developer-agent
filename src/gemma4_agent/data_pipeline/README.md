# Historical GitHub task pipeline

This CPU pipeline runs on the Mac controller and builds Linux amd64 Python 3.12
Docker environments. The project controller uses locked Python 3.13. CUDA is not
needed. It implements the organizer's published issue/base/production-patch/
withheld-test execution contract, not the organizer's unavailable private crawler.

Reusable logic lives here; [the CLI](../../../scripts/data_pipeline/run.py) delegates
to it. [The pilot configuration](../../../configs/data_pipeline/pilot.json) freezes
repository/owner families before collection. [The tool audit](../../../skills/gemma4-developer-agent/data-tools.md)
describes adoption choices and [source pins](../../../configs/data_pipeline/tools.lock.json).

## Execution

Broad collection uses [discovery.json](../../../configs/data_pipeline/discovery.json):
primary Python, 200–1,000,000 stars, pushed since 2024-10-06, at least ten closed
issues and ten merged PRs, a supported permissive head license, no forks/archives,
and at most 500,000 KiB reported repository size. Obvious `awesome*` catalogs are
excluded. These are candidate filters, not executable-task or training acceptance.
The activity filter checks pushes on any branch. Head license metadata still needs
the historical base-license check. The star upper bound is a declared search bound.

Repository search recursively partitions star counts and, when necessary, creation
dates to avoid GitHub's 1,000-result cap. Four independent read workers fetch the
result pages, shrinking page size when GraphQL resource limits require it;
failed/partial GraphQL responses cannot enter the cache. Queries,
fetch timestamps, response hashes, shard counts and count mismatches are retained.
This is a dated API-visible inventory; mutable search does not guarantee every
repository was found. Topics are omitted from the production discovery request
after the initial nested-topic query exceeded GitHub resource limits.

The pilot's owner reservations are preserved. Other owners receive deterministic
80/10/10 development/selection/blind assignments before PR/issue/test reads.
Related-owner/mirror and benchmark component audits remain pending; these owner
groups are conservative discovery families, not a completed semantic dedup audit.
Selection/blind receive repository metadata only; `queue` and `collect` never fetch
their task content. All discovered records remain `training_eligible=false`.

Start a persistent CPU crawl from the repository root:

```bash
uv run --locked --extra mining python -m scripts.data_pipeline.launch \
  --output data/pipelines/github-scale-v1 --pr-limit 100 --max-tasks 2000
```

The launcher freezes source/config copies under `.runtime/diagnostics/data-pipeline/`,
records the PID/log in `active-launch.json`, and prevents duplicate active launches
for the same output. It discovers the full configured pool, indexes up to 100
recently updated merged PRs per development repository within 2023-10-06 through
2026-10-06, then attempts at most 2,000 historical normalizations in total. This is
a bounded first normalization wave, not a claim that every PR in the pool is read.
PR metadata prefiltering requires Python production/test changes, an original issue
link, bounded file count and a non-mechanical title. Full hydration and provenance
checks still run in `collect`. Native environment recipes for new repos are pending.
No automatic Docker build, LLM call, teacher trajectory or training starts here.

Rate limits pause the worker with a recorded retry time and a bounded retry count;
short transient failures have bounded retries; authentication/query errors stop it.
Rerun the same launch after a stopped job to
reuse cached discovery, indexed repos and per-task checkpoints. Frozen thresholds,
date/PR windows and pools cannot change in place. Increase only the normalization
budget for a subsequent wave, or use a new output for changed selection methods.

Stage commands and reports:

```bash
uv run --locked python -m scripts.data_pipeline.run discover \
  --output data/pipelines/github-scale-v1
uv run --locked python -m scripts.data_pipeline.run queue \
  --config data/pipelines/github-scale-v1/pipeline-config.json \
  --output data/pipelines/github-scale-v1/tasks --pr-limit 100
uv run --locked --extra mining python -m scripts.data_pipeline.run collect \
  --config data/pipelines/github-scale-v1/pipeline-config.json \
  --output data/pipelines/github-scale-v1/tasks --queued --max-tasks 2000
```

`discovery-report.json`, `tasks/queue-report.json`, `tasks/collection-report.json`,
`build-status.json` and `build-report.json` distinguish repositories, PR candidates
and historical tasks. `queue-report` updates every 25 new repos and at stage end;
the process log records every completed repo. Candidate collection completion is
separate from execution acceptance, leakage review and solver export. Broad crawl
outputs live in ignored data storage, not the research experiment index.

Run from the repository root with GitHub CLI authentication and Docker Desktop:

```bash
uv sync --locked --extra mining
uv run --locked --extra mining python -m scripts.data_pipeline.run collect --limit 40
uv run --locked --extra mining python -m scripts.data_pipeline.run verify --limit 6
uv run --locked --extra mining python -m scripts.data_pipeline.run review \
  --task-id owner__repo-123 --decision accepted \
  --note 'Original issue and withheld tests specify the same observable behavior; no solution is disclosed.'
uv run --locked --extra mining python -m scripts.data_pipeline.run export
```

The default output is ignored `data/pipelines/pilot-v2/`. `--output` selects another
run. Configuration cannot change in place. Use a fresh output directory for method,
environment or verifier changes; retain earlier failed evidence. GitHub responses
and bare exact-commit caches can be shared explicitly between controller runs.
The collector never queries reserved selection/blind repositories. All commands
reject competition-owner overlap from frozen split metadata, without opening labels.

`collect` reuses Repo2RLEnv 0.9.3's merged-PR collector, then hydrates complete file,
commit, closing-issue and issue-title-history pages through read-only GitHub queries.
It resolves merge/squash parents, rejects ambiguous multi-commit rebases and checks
the landed delta against the PR file list. Original issue bodies must exist before
the earliest fix commit and have no later body edits. Later title edits are reversed.
PR descriptions and comments are not substituted for original problem statements.
Explicit solution sections/diffs are quarantined, including solutions disclosed
before the PR. Source responses are cached with hashes; tokens are not logged.

`unidiff` separates production Python changes from withheld Python tests.
Protected configuration, shared fixture changes, binary/deleted/renamed files,
unclassified assets, oversized changes and unsupported licenses are quarantined.
Snapshots contain the exact base and one shallow base commit, with no future
history. Internal symlinks are checked; external symlinks, LFS-like unavailable
assets and submodules require additional handling. No default-branch substitution.

`datasketch` provides deterministic MinHash signatures, followed by exact shingle
Jaccard confirmation. Patch/test hashes, issue chains and common-base components
also connect duplicates. Cross-pool components are rejected in full. The pilot
comparison is quadratic and includes problem text, not code-semantic deduplication;
use DataTrove/LSH and changed-code comparisons before a large crawl.

## Acceptance

Every candidate runs the configured native pytest suite in three fresh containers:
base, base plus withheld tests, and base plus gold plus withheld tests. Repeat twice
with different hash seeds. Runtime containers have no network, no GPU, a read-only
root, temporary workspaces and bounded resources. Installation occurs at image build
time. The Python base digest, final image ID, resolved pip freeze, recipe hashes,
JUnit, logs and exit codes are retained. Image export is required for exact offline
replay; apt resolution and dependency solving must not be repeated on the node.

Base must be clean. Withheld tests must produce at least one functional failure and
pytest exit 1; import/collection errors, empty XML, inconsistent counters and missing
results cannot supply F2P. Gold must pass the complete configured suite, every F2P
and every passing base test. Original platform skips can remain, but new required
skips cannot pass. Test removal and unstable repeats are quarantined. This conservative
P2P rule can reject legitimate test renames; review those separately before changing it.

Execution acceptance precedes a recorded issue/test alignment and solution-leakage
review. `review` binds the decision to exact candidate and verifier hashes. `export`
requires acceptance in both gates and rechecks original text and duplicate components.

## Outputs and measured pilot

`export/solver/tasks.jsonl`, snapshots and base-only AST symbols are safe solver
inputs. `export/evaluator/tasks.jsonl` contains the organizer's Task fields, gold,
withheld tests and F2P/P2P labels; keep it outside solver/training mounts.
`export/harbor/` is written through Repo2RLEnv's emitter and contains separate
instruction, environment, oracle and verifier files. Its verifier reconstructs a
fresh base plus production-only proposed diff and enforces required tests.
The exported verifier kernel was smoke-tested with base/gold/protected edits.
Full Harbor orchestration, solver egress control and process isolation still need
integration validation before teacher collection; our native acceptance uses fresh
network-disabled containers.

The 2026-10-06 pilot listed 120 PRs across Click, more-itertools and Lark; normalized
16 and quarantined 104. Six normalized candidates were considered: one duplicate
was excluded before Docker and five were executed. Four passed execution; one
disclosed a solution in its issue and was removed during review. Three tasks are
exported: more-itertools PRs 1193/1248 and Click PR 3769. Their F2P counts are 1/2/6;
P2P counts are 726/737/1957. Both repetitions and full-suite gold runs are retained.
Ten normalized candidates remain unverified. Lark's test submodule is unsupported
in the current profile; do not claim parsing-family coverage from the pilot.

This is a technical pilot, not an experiment comparing builders, a model score or
a completed external validation set. Diagnostic failures remain in
`.runtime/diagnostics/data-pipeline/` and ignored pilot storage. Selection/blind
pools, model inference, training and mass teacher trajectories remain closed.
Broad repository discovery and resumable PR indexing are implemented; the first
large crawl is running and has no completed corpus acceptance claim.
Graphs/embeddings, benchmark-overlap catalogs, semantic code deduplication and
automated environment builders remain scale gates.
Native Python 3.12 validity has been tested; the official competition harness and
its protected-file restoration have not yet been audited on these exported tasks.
