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
Graphs/embeddings, benchmark-overlap catalogs, semantic code deduplication,
automated environment builders and broad repository discovery are next scale gates.
Native Python 3.12 validity has been tested; the official competition harness and
its protected-file restoration have not yet been audited on these exported tasks.
