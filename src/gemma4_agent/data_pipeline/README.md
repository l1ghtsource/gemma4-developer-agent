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
  --output data/pipelines/github-scale-v1 --pr-limit 100 --max-tasks 2000 --workers 128
```

The persistent launcher runs discovery, development PR indexing and bounded historical
normalization. It freezes inputs under `.runtime/diagnostics/data-pipeline/`, records
PID/log paths in `active-launch.json`, and prevents duplicate active launches for an
output. Rate limits and transient errors have recorded retry policies; stopped runs
resume from caches/checkpoints. Increasing only the normalization budget is supported;
changed selection methods require a new output.

With more than one worker, normalization uses pooled authenticated HTTP connections and
an SQLite WAL queue. Up to `--workers` repositories run concurrently (default 128); only one task
per repository owns its Git cache at a time. Task status files remain the terminal
checkpoints. Interrupted claims return to pending on restart. Network and quota
failures are deferred with persisted backoff, never counted as invalid tasks. Quota
cooldowns apply to every worker sharing the token. Unexpected implementation or
permission errors park individual tasks in `blocked` for diagnosis, rather than
silently rejecting them or stopping unrelated work. The launcher supervises worker
processes and restarts nonzero exits with backoff; SIGTERM stops supervisor and worker.

`tasks/miner-status.json` reports the heartbeat, active workers, durable queue states,
HTTP request/cache counts and the acceptance funnel. `supervisor-status.json` records
process restarts. `blocked` jobs require an operator repair; inspect their `error`
column in `tasks/work.sqlite3`, repair the cause, then reset only those jobs to
`pending`. No successful task or source artifact should be deleted to resume.
The task budget is a total terminal-candidate target, not a promised accepted count.
Use `mine --config <frozen-pipeline-config> --output <tasks-directory> --max-tasks N`
for an existing index. Snapshot tar/gzip creation streams to disk with fast compression;
base-only history, license and leakage checks stay mandatory.

For an existing index on a worker host, use the supervised launcher from an
isolated copy of the controller source and the uv-managed Python 3.13 environment:

```bash
uv run --locked python -m scripts.data_pipeline.launch_existing \
  --config data/pipelines/github-scale-v1/pipeline-config.json \
  --output data/pipelines/github-scale-v1/tasks --workers 128 --max-tasks 21550
```

`--token-file` loads credentials into the worker environment without writing them
to launch records. `--https-proxy` configures both API and Git transport. On hosts
without GitHub egress, `scripts.data_pipeline.proxy` provides a loopback-only
CONNECT relay restricted to GitHub HTTPS endpoints; an SSH reverse forward connects
the worker to this relay. Run both relay and tunnel through the supervisor so
connection loss recovers automatically. Transport failures impose a shared cooldown
instead of hammering every queued task. The relay still needs its controller host
awake and connected. A migrated run's ignored `controller.json` records its active
host/output, source code location, and archive-copy process; status on that host is
the live source of truth.

Individual stages are available through `scripts.data_pipeline.run discover`, `queue`
and `collect --queued`. See CLI help for their configuration/output arguments.
Broad collection does not automatically build Docker images, call models, generate
teacher trajectories or mark tasks training-eligible.

### Curate collected candidates

Run corpus deduplication before preparing a separate verification output:

```bash
uv run --locked python -m scripts.data_pipeline.curate dedup \
  --source data/pipelines/github-scale-v1/tasks --output data/pipelines/github-scale-v1/curation-v1
uv run --locked python -m scripts.data_pipeline.curate prepare \
  --source data/pipelines/github-scale-v1/tasks --dedup-output data/pipelines/github-scale-v1/curation-v1 \
  --config data/pipelines/verification-profiles.json --output data/pipelines/verification-v1
```

Verification profiles must contain development repositories only. Freeze reviewed
installation/test profiles and the requested Python image before preparation.
Prepared outputs copy small source records and hard-link immutable snapshots on the
same filesystem. Corpus input hashes, exclusion hashes and task bindings are retained.
The indexed duplicate search retains all pairs passing the existing MinHash screen
and confirms exact shingle similarity; patch/test hashes, issue chains and same-base
families remain connected. Semantic code and benchmark overlap audits remain separate.

The verifier reuses an available local base image and pins its digest on first use.
On worker hosts with a loopback build proxy, `GEMMA4_BUILD_HOST_PROXY=1` enables host
networking for image builds and passes proxy environment names through Docker's
predefined build arguments. Proxy credentials are not included in command arguments.
Test stages still run with `--network=none`. Verification produces execution acceptance;
hash-bound issue/test alignment and leakage review remain required before export.
For offline builds, set both `GEMMA4_BUILD_WHEELHOUSE` and `GEMMA4_BUILD_DEBIAN` to
prepared worker directories. The Debian directory contains `Packages` and its local
`.deb` files. Named BuildKit contexts mount these assets read-only; apt uses only the
local index and pip uses `--no-index`. Builds run with `--network=none`, and asset
hashes are frozen in `build-assets.json` and included in each image recipe hash.
Frozen wheels also remain inside the image at `/opt/wheels`; nested test-created
virtual environments inherit a local pip index generated from those frozen wheels.
Test-specific `PIP_FIND_LINKS` can add fixture wheels without hiding the system cache.
The local Debian closure must include missing `git` and `less` dependencies for the
pinned base image. Its index advertises only physically available, hash-verified
packages. Offline apt clears inherited lists and preserves preinstalled versions.
Use `python -m scripts.data_pipeline.prepare_native_system` to repair an existing
index with `--existing` or download a signed suite-specific closure with `--image`,
`--suite` and `--package-proxy`. Both modes require a new `--output` directory;
published build assets remain immutable. Repository profiles
can declare `prepare_commands` as argument vectors to generate base-derived build
assets, such as gettext catalogs, before patches and tests in each fresh stage.
The exported verifier repeats those commands in its reconstructed workspace.
Use `verify --verification-workers N` for 1–8 independent task workers; the default
is one. Each task retains all three stages and both repetitions. An exclusive output
lease prevents duplicate verifier processes, and completed task records are reused
only when candidate/config hashes match. Dependency layers precede snapshot copies
so repositories with the same frozen profile can reuse installation layers.

## Reports and exported inputs

| Artifact | Meaning |
|---|---|
| `discovery-report.json` | Repository inventory and discovery completeness diagnostics |
| `tasks/queue-report.json` | Indexed development repositories and PR candidates |
| `tasks/collection-report.json` | Full reconciliation at startup/completion; live counts are in `miner-status.json` |
| `tasks/miner-status.json`, `supervisor-status.json` | Worker heartbeat, retries and queue progress |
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

### Collection throughput

The scheduler prioritizes smaller discovery `diskUsage` values while preserving the
complete frozen development queue. Reserved selection/blind metadata and tasks are
not read. Four archive slots bound CPU and disk activity independently of network
workers; HTTP connections are limited to 16. Pool waiting does not count as a network
outage. Heartbeat counters update incrementally rather than rescanning every status
file. Existing SQLite queues migrate automatically and preserve terminal records.

Source hydration batches up to eight PRs per GraphQL query across four request
workers. It retrieves repository license/fork metadata, PR fields, changed paths,
commit timestamps, linked issue bodies and title-edit history together. Truncated
connections fall back to complete pagination. Batch errors trigger independent reads
so one unavailable reference cannot reject unrelated tasks. Partial responses are
never accepted. API envelopes preserve the actual query and fetch time.

`miner-status.json` includes `active_phases`, cumulative `phase_seconds`,
`phase_completed`, `oldest_phase_seconds` and the last live `graphql_quota`. A short
small-repository window is a diagnostic measurement, not a whole-corpus ETA or an
execution acceptance rate. Normalized candidates still require leakage/dedup review
and independent FAIL-to-PASS verification.

API requests can use a separate relay with `launch_existing --api-proxy URL`
(`GEMMA4_GITHUB_API_PROXY` for direct CLI runs). Use a separate SSH connection
from bulk Git downloads so channel congestion does not delay API requests.
`api_errors` records transport exception types, HTTP failures and GraphQL errors.
Shared network/quota failures defer a whole source batch without sequential
per-PR retries. Only reference/query failures trigger individual reads to isolate
an unavailable member. The relay accepts a burst of 256 pending connections and
bounds blocked writes while preserving opaque TLS traffic and half-close behavior.

Git downloads share eight slots by default, independently of API workers. Configure
the limit with `launch_existing --git-downloads N` or `GEMMA4_GIT_DOWNLOADS` for direct
CLI runs (1–128). `git_download_limit` records the effective limit. `git_wait` reports
workers waiting for a slot; `git_fetch` reports active downloads. Git aborts transfers
below 1 KiB/s for 30 seconds. Command timeouts kill descendants before reaping the
parent, so Git helpers cannot retain output pipes and strand a worker after timeout.
The initial fetch deadline is 600 seconds. A growing temporary pack extends it in
60-second intervals, capped at 1800 seconds; stalled transfers retain the low-speed
abort. A per-cache file lease prevents concurrent fetches. After a failed fetch is
reaped, only locks and temporary packs created by that attempt are removed. Existing
files are preserved, and ordinary object/tree validation still gates cache reuse.
`phase_errors` distinguishes fetch timeouts, slow transfers, cache locks and other
Git failures. The durable queue prioritizes 10 MiB repository-history size bands,
then attempt count and exact size within each band. Fresh work takes precedence
over retries of similarly sized repositories; large fresh repositories cannot
displace smaller retryable work. No size band is dropped from the queue.
Repeat `launch_existing --git-proxy URL` to distribute repository downloads across
independent relay connections. Direct runs accept `GEMMA4_GIT_PROXIES` as a JSON list
of URLs. Repository names select a stable route; overrides apply only to Git child
processes and leave API routing unchanged. Each route must use its own SSH connection;
several forwards on one SSH connection still share its TCP flow.
Fetched fixes retain `refs/miner/fixes/<sha>` in the private bare cache so subsequent
PR fetches can negotiate already downloaded objects. Existing `FETCH_HEAD` commits
are pinned when a cache is reused. Candidate snapshots still contain only the base
commit and pass the existing object-isolation checks.
Cache reuse checks the fix and parent trees before fetching, including caches with
shallow boundary markers. Missing objects first use ordinary depth-two negotiation;
only trees still missing after that fetch trigger `--refetch`. Valid cached objects
therefore avoid redundant network transfers while corrupted caches remain repairable.
Complete cached fixes bypass the download semaphore. Only remote fetches wait for
a download slot, so slow transfers do not block local cache reuse. Completed
`git_cache_hit` phases count fixes served entirely from the private Git cache.

### Whole-corpus executable verification

`python -m scripts.data_pipeline.verify_corpus` processes every candidate retained
by a frozen corpus deduplication run. It requires the dedicated miner Docker daemon,
an immutable Python image digest, a local Debian package context and a package-only
HTTPS relay. Declare `DOCKER_HOST` explicitly; this command rejects the shared host
Docker daemon. `--prior` accepts verified run directories with matching candidate
hashes, preserving existing execution evidence instead of repeating healthy runs.

The SQLite queue atomically claims jobs, recovers interrupted workers and prioritizes
smaller snapshots without dropping larger candidates. Static snapshot metadata
produces dependency plans; setup.py is parsed rather than executed by the controller.
Dependency preparation has a wall-clock budget of 300 seconds by default, including
cache and package-slot waits. Shared locks yield after five seconds. Expired jobs
remain pending with durable cooldowns; saved wheels, download fragments and source
locks survive. Matching environment inputs resume the selected Python profile and
dependency branch. Input changes restart profile selection. Later budget-expired
attempts receive longer budgets, capped at 1800 seconds. Package subprocess timeouts
remove only their own builder container; cleanup and socket reads can add a short
bounded interval beyond the preparation budget. Offline test limits remain separate.
Four of the 32 workers handle budget-expired jobs and repeated infrastructure failures;
the other 28 handle normal jobs. Infrastructure failures remain pending, with retry
delays doubling from 60 seconds up to one hour. After three consecutive infrastructure
failures they use the slow lane, preserving their evidence and allowing other tasks
to proceed. Dependency repairs that produce a different outcome reset this counter.
Busy-cache deferrals remain in the normal lane. Slow workers can help with normal
jobs when no slow job is eligible. Ready wheelhouses bypass package download slots.
`--dependency-seconds` and `--slow-workers` configure this scheduling policy.
`status.json` reports cooling-down pending jobs as `deferred_pending`; they are
included in the pending total and never count as accepted or rejected outcomes.
`infrastructure_retry_pending` counts pending jobs restricted to the slow lane after
repeated infrastructure failures. These jobs are retained for further repair.
Disk-full, quota and Docker runtime creation failures also remain pending regardless
of the task's attempt count. Before claiming tasks, workers share a bounded offline
container creation/write probe, cached for 60 seconds. A Docker infrastructure failure
pauses new claims until the probe recovers; in-flight jobs preserve their evidence.
`docker-runtime.json` reports this gate. Set `GEMMA4_DOCKER_CONTROL_STORAGE` to the
host filesystem containing the outer daemon's runtime metadata when it differs from
the dataset filesystem. The gate requires 1 GiB free there in addition to the dataset
capacity limit. This also covers a nested daemon whose writable root uses that disk.
Offline stage logs trigger shared infrastructure retries only for runtime/storage
failures. Application network fallbacks and warnings about the verifier's deliberately
read-only filesystem do not hide dependency or test errors behind transient retries.
Package-network outages defer only unfinished environments; ready cached environments
continue offline verification. A single health probe runs at a time, while other
workers use its last result without waiting for the network probe lock.
The resolver defaults to Linux Python 3.12 wheels, freezes exact versions and
validates CDN hashes. Test/dev requirements that reference the repository's own
PEP 621 extras expand recursively from the base snapshot, preserving markers and
stopping cycles. PEP 735 test/development dependency groups recursively expand
`include-group` entries; missing groups and cycles remain unresolved rather than
silently omitting packages. Declared uv workspace dependencies add their matching base-snapshot
members and transitive workspace dependencies to local installation paths. Unrelated
members remain excluded; missing or ambiguous members require repair rather than
being replaced by registry packages. The project itself still installs only from
its base checkout. Static Tox test-environment dependencies support bounded brace
matrices, Python/factor selectors, inherited dependency lists and snapshot-local
requirement files. Lint/docs environments stay excluded. Matrix alternatives resolve
separately. Editable self extras and `extras` select dependencies declared in the
base package metadata. Tox commands and host environment substitutions are never
executed. Static setup metadata supports literal variables, bounded concatenation,
dictionary unpacking and keyword-dictionary assignments such as
`setup_kwargs["install_requires"] = requirements; setup(**setup_kwargs)` without
executing repository Python code. Dynamic function calls remain unresolved.
Pytest temporary fixtures live on the workspace filesystem, so atomic moves between
repository files and `tmp_path` do not cross the separate `/tmp` mount.
An optional `native-python-images.json` in the verification
run declares ordered `{version, image}` profiles with exact interpreter versions
and immutable image digests. Repository Python constraints filter profiles; unresolved
version/wheel constraints try the next compatible profile. Each successful attempt
freezes its actual interpreter image independently of historical accepted tasks.
Native profiles do not establish Python 3.12 official evaluator compatibility.
Tasks needing genuine Conda can prepare a pinned Miniforge runtime with
`python -m scripts.data_pipeline.prepare_conda_runtime`. The preparer preserves
completed steps and package downloads across transient retries, creates a local
Conda channel, and freezes the runtime archive. Preparation alone does not establish
functional acceptance. A task's `runtime-profiles/TASK_ID.json` may declare
`conda_repository`, `memory_gib`, `temporary_megabytes`, `workspace_megabytes`, and
`timeout_seconds`. Runtime overrides participate in the dependency gate input hash.
The optional Conda build context is frozen with the other offline assets. Test
containers keep network access disabled and use local channels and package caches.
Resource overrides are bounded by `PipelineConfig`; default historical recipes
retain their original resource limits. Windows-only package requirements remain
unresolved on Linux rather than being silently removed.

Repository runtime overrides can declare `system_packages` and `services` (`redis`
or `postgresql`). System packages install from the pinned offline Debian context;
prepare an expanded context with `prepare_native_system --package NAME` and use a
new directory when its package set changes. Test services run inside each fresh,
network-isolated verification container. PostgreSQL uses `runtime_user=postgres`,
initializes its data under `/tmp`, and never uses a host database or Docker socket.

Profiles can declare `debian_repository` to select a suite-specific offline system
package context for that image. Bookworm and trixie contexts must not be mixed.
Profiles can declare `glibc_minor` to bound Linux wheel selection to the actual
builder runtime. Supplemental `python==VERSION` entries constrain the interpreter
rather than resolving a package named Python. The embedded stage runner supports
Python 3.8 and later; the project controller remains on locked Python 3.13.
Poetry alternatives resolve as separate dependency combinations, with the selected
combination recorded in the attempt receipt. Custom wheel links use approved HTTPS
hosts and the isolated source builder.

Source-only distributions and approved HTTPS/Git dependencies build in pinned
Linux containers with resource limits and no host credentials. Local source dependencies
receive only the base snapshot and extract it inside the container with the tar data
filter. Immutable cached wheels, source locks and hashes preserve the build evidence.
Full Python builder images supply Git and C/C++ compilers; unsupported toolchains,
missing source files and undeclared services remain unresolved cases to repair.
Package preparation permits at most 8 GiB per environment. Its download phase uses
the package relay; task verification remains offline. Network and process-capacity
failures retain pending tasks. Timed-out source builders remove their own named container.

Before resuming a stopped corpus, audit every unfinished task:

```bash
uv run --locked python -m scripts.data_pipeline.audit_dependencies \
  --source DATA/tasks --output DATA/mass-verification-v1 \
  --package-proxy http://127.0.0.1:29199 --resolve --workers 8
```

The audit holds the runner lock, checks frozen candidate identities and groups
dependency profiles. `dependency-audit/status.json`, task records and profile receipts
retain every unresolved case. It never changes the queue or accepts tasks. Dependency
readiness is a setup checkpoint; complete functional verification is still required.
In `audited_batch` mode, a corpus cannot resume until the audit
reports every unfinished task ready for the current implementation, queue identities
and pinned interpreter profiles. Successful metadata plans are cached against the
inference code, candidate identity, snapshot stat and supplemental dependencies;
unresolved metadata is inspected again on each audit.

For a stopped queue, `python -m scripts.data_pipeline.repair_environments` accepts
the same source/output/proxy paths, `--debian`, and up to 16 `--workers`. It retains
every queue state and accepted result. `--apply-only` supplements known missing
Python packages and system libraries from existing baseline logs. The default also
builds each unfinished environment and executes its original baseline without gold
or withheld tests. Up to three preparation passes can add newly observed dependencies.
All-skipped or empty baselines remain unresolved. Readiness receipts, original logs,
input hashes, and unresolved reasons stay under `environment-readiness/`; baseline
readiness never assigns functional task acceptance. Cache maintenance targets only
the dedicated miner builder and preparation stops below 200 GiB free space.

With `require_baseline_readiness` enabled in the batch repair gate, mining requires
both the dependency audit and all unfinished baseline checks to be complete and ready
for the same implementation, candidates, dependency profiles and pinned interpreters.
Partial audits and unresolved platform/service requirements keep that gate closed.
`--workflow --resume-launch PATH` applies observed repairs, prepares expanded signed
Debian contexts, checks every unfinished baseline, and attempts the final matching
dependency audit before resuming the saved miner command. Unresolved baselines or
explicit runtime/platform holds prevent that restart. `workflow.json` records the
current stage; baseline progress includes a heartbeat and active task IDs every ten
seconds. Interrupted checks preserve their logs and verified readiness receipts.
Shared-cache waits and preparation-budget deferrals receive up to two further passes
after other tasks have populated the cache. One-time Debian repository downloads use
a 30-minute package-command limit and omit recommended packages; ordinary source
package commands retain their 10-minute limit and per-task dependency budgets.
Known unresolved runtime requirements in the gate's `runtime_blockers` also prevent
restart, even when every package wheelhouse is ready.
Raw snapshot metadata has a separate cache bound to snapshot identity, file stat
and extraction code. Dependency-parser changes can reuse the raw metadata without
decompressing each repository again.
Literal CI references to `.devcontainer` requirement files include those files and
their local requirement-file references in dependency inference. A CI-referenced
Python Dockerfile or a root `.python-version` can constrain the native Python minor
version. These declarations are parsed as data; workflow and Dockerfile commands
are never executed by the controller.

Each attempt has its own frozen configuration, dependency assets and execution
logs. The verifier predeclares affected Python test files and their existing baseline
cases from the base snapshot, then runs clean base, test-only and gold twice.
New test files receive existing neighboring baseline files selected before applying
either patch. Both patched stages retain those baseline files for PASS_TO_PASS.
This is a focused file verifier, not an assertion that every repository's full suite passed. Missing known third-party modules trigger bounded environment
retries. Unhealthy base environments and collection errors never become functional
FAIL_TO_PASS successes.

Successful images are backed up as hashed compressed archives before removing
only the current task's image tag. Failed task images are removed without force.
Cache maintenance targets the dedicated miner daemon only. A free-space floor
stops new work with the queue intact. Source snapshots and patches remain unchanged.

`status.json` distinguishes completed attempts, native acceptance, functional
quarantine and unresolved environments. `complete_attempts` does not imply
`complete_execution` while environment blockers remain. `outcomes.json` retains
one row per candidate and references its actual execution evidence. Native dataset
export uses automated execution and provenance checks without mandatory manual
approval. Known negative quality decisions remain exclusions. Benchmark overlap,
official harness compatibility and teacher rollout gates are unchanged.
Concurrent checkpoint writers use independent temporary files before atomic rename.
Status reports active and failed worker loops; an unexpected worker exception stops
new claims and preserves its diagnostic instead of silently reducing concurrency.

`python -m scripts.data_pipeline.export_corpus --run RUN --output RELEASE`
assembles an immutable release with separate solver snapshots and evaluator patches,
per-task frozen environment configurations, attribution, verification evidence and
SHA256 bindings. `--review-root` reuses matching quality decisions from earlier
curation runs. Every queue candidate appears in evaluator `all-outcomes.json`.
Final export refuses unfinished work or unresolved environments. `--allow-partial`
produces a ready verified subset with `is_final=false` while the full queue remains
unfinished. Manual approval is not required. Each selected task must have stable
test transitions, unchanged source assets, its frozen environment and matching
historical issue provenance; existing negative decisions are preserved.

`python -m scripts.data_pipeline.sync_corpus --run RUN --output LIVE --review-root REVIEW`
checks accepted membership every 60 seconds and publishes a fresh verified subset
when it changes. LIVE becomes a symlink to a complete immutable generation, swapped
atomically after export succeeds. Consumers loading several files should resolve
LIVE once and read that generation. Existing releases are preserved under the
adjacent publisher directory as `initial-release`; only the last three publisher
managed generations are retained. Snapshot hardlinks avoid duplicating source data
on the same filesystem. Failed exports preserve the previous publication and retry.
`status.json` and `publication.json` in `.LIVE-publisher` record health and counts.
Queue progress continues in the verification run's status file; publication progress
changes only when accepted membership or quality exclusions change. Run this CLI
as a supervised server service alongside the verifier.

Wheelhouse preparation limits concurrent dependency resolution and downloads to
eight jobs per verifier process. Offline test workers retain their separate worker
limit. CPU PyTorch resolution pins only torch, torchvision and torchaudio to an explicit
CPU index; other dependencies use PyPI directly, following the
[uv index contract](https://docs.astral.sh/uv/concepts/indexes/#pinning-a-package-to-an-index).
Downloaded wheels remain hash checked. Deterministic resolver conflicts are retained
as environment blockers immediately; network failures remain eligible for retry.

The native resolver targets manylinux 2.40, supported by the pinned Debian trixie
image (glibc 2.41). This permits compatible 2.35 wheels that a 2.28 target rejected;
it does not establish official evaluator compatibility.


Mass verification infers editable installation directories from the task's base
snapshot and changed paths. It installs the nearest Python package directories
instead of assuming the repository root is a package; script-only repositories
use the base workspace and `src` on `PYTHONPATH`. Dependency inference excludes
unrelated monorepo package metadata, preserves declared pytest/build-tool
constraints, and resolves fallback tool requirements into exact wheel pins.
Verification overrides repository `addopts` so the declared base/test paths are
the executed test scope; other pytest configuration, fixtures and assertions remain
active. Repository-wide positional suites and coverage gates cannot silently widen
the predeclared task verification command.
Workers sharing an environment wait on its preparation lock before reserving
one of the eight package slots, leaving slots available to independent
environments. Incomplete wheelhouses discard their staging links before resolving again;
completed wheelhouses and accepted environments remain immutable. Download hash
mismatches preserve the task for retry and never permit unverified bytes.
Package downloads retain partial files after network/time-budget failures and
resume with HTTP Range where supported. Servers ignoring Range restart the
file; the full SHA256 must match before the package enters the cache. A single
download attempt checks a five-minute budget between reads, with a30-second
read timeout, so stalled transfers release
workers and can resume on a later attempt.

The Mac package tunnel can be maintained with
`uv run --locked python -m scripts.data_pipeline.package_tunnel --host stage-h200-node2 --local-port 18094 --remote-port 29199`.
It waits 60 seconds between PyPI checks through the remote forwarding endpoint.
Checks use a 45-second HTTP deadline and a 60-second total SSH deadline.
The supervisor restarts its own SSH child after three consecutive failed checks. A healthy check
resets the failure counter. For reconnects that must tolerate an abandoned remote
listener, run `scripts.data_pipeline.package_relay --port PORT --socket SOCKET` on
the node and add `--remote-socket SOCKET` to the Mac supervisor; `--remote-port`
then identifies the node relay's health port. The node relay binds loopback only.
The supervisor removes its abandoned Unix socket over SSH before reconnecting;
it verifies that the socket and private parent directory belong to the node user.
New relay connections use the replacement socket without changing the miner's
proxy URL. The socket parent must be a private miner-owned directory. The existing
Mac relay retains its package host
allowlist. `verify_corpus --retry-environments` gives all blocked/internal-error
tasks another attempt with preserved prior evidence. This explicit full retry also
clears cooldowns and scheduling deferral counters for unfinished jobs, returning
them to the normal lane while retaining attempt numbers and completed outcomes.
It does not guarantee that
platform-specific services, unavailable source packages or unsupported Python
versions will become executable on the pinned native worker.

Dependency repair can run in `per_task` mode, declared in
`dependency-repair-gate.json`. Each worker prepares and freezes its current native
environment before verification. Named runtime holds stay pending while other
tasks continue. Dependency failures remain in `environment_blocked`; changing
dependency, runtime, interpreter or implementation inputs automatically requeues
them without resetting attempts or deleting evidence. The environment implementation
fingerprint covers preparation, test execution and missing-package inference;
reporting and image cleanup changes do not trigger dependency retries. Older full-code
receipts are compared with their saved implementation snapshots without rewriting
attempt evidence. An optional `environment-retry-scope.json` lists reviewed task IDs
and its `environment_implementation_sha256`. For that implementation only, automatic
retries are restricted to the reviewed cohort; other failures retain their state and
evidence. A different implementation uses the ordinary retry policy. Explicit scoped
queue retries clear scheduling counters only for the selected unfinished tasks.
Routine restarts omit `--retry-environments` unless an explicit
retry of every environment failure is intended. Failed image deletion is recorded
for bounded background retries and cannot replace a verification outcome. Accepted
image backups must still succeed before the task is published. Newly observed missing
modules can extend a task's dependency profile without an arbitrary retry cutoff.
Previously passing baseline checkpoints receive scheduling priority, while every
claimed task still runs full verification. Runtime holds and dependency cooldowns
take precedence over that priority. The initial package health probe is shared by
all workers; followers wait for its result instead of interpreting an in-flight
check as an outage. Health requests allow 45 seconds and publish recovery state.
Baseline evidence also repairs known pytest fixture plugins, local source import
paths, Python API incompatibilities and isolated Redis/PostgreSQL services before
retrying the task. Django setup uses an unambiguous settings module declared in the
base package's test configuration and present in that snapshot, preserving explicit
runtime settings. These changes do not modify source snapshots, hidden tests or
functional acceptance criteria. Nonrecoverable profiles remain recorded for repair;
they do not prevent independent tasks from reaching full verification in per-task mode.
Workers remain available while unresolved tasks exist. Batch mode still requires
a complete matching dependency audit before launch. The exclusive bulk audit
must stop before per-task mining takes the runner lock.

Build-cache maintenance reserves 80 GB normally and 20 GB when free space is below
350 GiB. The worker capacity floor remains unchanged; frozen datasets, image archives
and verification evidence are outside cache pruning.
Workers wait below that floor and resume automatically when capacity recovers.
The controller continues cache maintenance and reports free space while they wait;
an explicit stop still terminates waiting workers without claiming more tasks.

Shared image archive storage supports legacy archives and compact references:
`python -m scripts.data_pipeline.image_archive_store pack --source IMAGE.tar.gz --store STORE`
and `python -m scripts.data_pipeline.image_archive_store restore --reference REFERENCE.json --output IMAGE.tar.gz`.
It compresses each distinct Docker/OCI blob once, preserves raw tar headers, padding,
gzip header and trailer, and verifies blob digests and the original complete archive
SHA256 on restoration. It supports the miner's level-1 gzip archives and records the
zlib encoder version. Restoration fails if the active encoder cannot reproduce the
original compressed bytes. `pack` preserves source archives. `compact --source IMAGE.tar.gz --store STORE`
verifies a byte-exact restoration before publishing `IMAGE.tar.gz.shared.json` and
removing the single-link source archive. Existing legacy hard links are preserved.
The trajectory loader restores compact archives only during image loading; cohort
revisions copy references instead of recreating full backups. Original archive SHA256,
image config and OCI manifest identities remain enforced. Shared layers preserve separate exact
dependency environments rather than combining conflicting packages in one venv.

Enable compact storage for new miner environments with `shared-image-storage.json`
containing `{"enabled": true}` in the verification output directory; shared blobs use
its `image-store-v1`. Compaction failures preserve legacy storage and are recorded in
`image-compaction-errors` without replacing an accepted verification outcome.
Bulk migration uses `image_archive_store migrate` with `--directory`, `--store`,
`--protected`, `--workers` and `--report`. The protected JSON declares `protected_paths`
collected from frozen cohort bindings. Those paths and legacy hard-linked archives
remain available to already running and older frozen consumers. Current readers
accept both representations. Per-archive locks coordinate current readers with
compaction, and shared blobs and references are flushed before unlinking originals.

To compact legacy hard-linked backups as well, inventory every alias by inode and
pass `--aliases ALIASES.json --allow-linked`. `archive_paths` lists the aliases.
The migrator verifies each inode group once, requires all hard links to be covered,
and publishes durable references for every alias before removing original links.
Frozen evidence JSON and original archive SHA256 remain unchanged. Collectors frozen
before shared storage must start through the current repository's
`scripts/runtime/legacy_archive_collect.py`, retaining their original frozen-source
working directory, interpreter, PYTHONPATH, configuration and arguments. This
bootstrap changes only archive transport: it temporarily exposes byte-exact original
paths to the unchanged frozen image loader and removes restored views after loading.
Current collectors already support shared storage. Storage rollout receipts and any
preserved interrupted task artifacts belong in `.runtime/diagnostics/`.

Existing identical files can share blocks on Linux filesystems supporting
`FIDEDUPERANGE`, including the node's XFS filesystem:
`python -m scripts.data_pipeline.block_dedup --root ROOT --report REPORT.json`.
The default scan covers wheels, snapshots and image archives; `--all-files` also
compares other regular files, and `--apply` enables kernel block sharing. Repeated
`--root` arguments compare across roots on the same filesystem. The tool excludes
symlinks, other filesystems, Docker merged/work directories and existing hard links.
It groups by size and sampled bytes before checking full SHA256; the kernel also
compares each range atomically with concurrent writes. Paths, contents, independent
inodes, permissions and modification times are retained, and subsequent writes
remain private through copy-on-write. Errors are recorded without unlinking files.
`kernel_shared_bytes` measures successfully shared logical ranges, not newly freed
space: files can already share blocks. `du` counts reflinked blocks repeatedly;
compare filesystem free space and account for concurrent writers instead.

Editable installation may generate version modules or compiled files absent from
the source archive. The builder records original filenames and preserves only
new derived files. Each stage restores them before preparation and patches,
without overwriting snapshot source. Base-derived artifacts never include gold
changes. Repository `environment` entries freeze test settings such as Django's
settings module and test package paths. Per-task runtime profiles may override
`repository.environment`, `prepare_commands`, `pytest_args`, or `base_pytest_args`;
repository identity and installation pins remain controlled by the native resolver.
Explicit supplemental tool pins replace inferred fallbacks while preserving
requirements declared by the original repository. On a proven unsatisfiable resolver
conflict, inferred pytest/setuptools upper bounds can be retried without those bounds.
Declared constraints remain intact, successful plans record the effective requirements,
and the receipt retains the rejected inferred defaults and their replacements.

A native runtime profile may select `auxiliary_python_image`, pinned by digest,
for tests that need a second genuine interpreter. The primary Python executable
stays first on PATH. An `auxiliary_wheelhouse` adds frozen packages compatible
with that interpreter to the local pip index; primary wheel files take precedence
on filename collisions. Both wheel contexts participate in build asset hashes.
Conda default and named channel aliases preserve canonical channel names while
resolving packages from the declared local cache.

Interrupted source builds retain completed wheels in a task-profile cache. Retries
reuse only registry requirements matching the frozen version, active marker,
interpreter requirement and wheel platform tags. Explicit source URLs still build
from their declared source. A successful source resolution freezes its lock and
input fingerprint, avoiding a full dependency resolution on each transfer retry.
The package builder downloads or builds only the remaining lock entries. Its reuse
receipt records reused wheel names and unresolved requirements. Completed wheelhouses
retain their existing immutable manifests.
