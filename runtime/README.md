# Local runtime and evaluation

Use this guide for Linux installation, serving and environment diagnosis. Research
priorities are in the [plan](../about_task/gpt_research/deep-research-report.md);
feedback access follows [cv_v2](../skills/gemma4-developer-agent/validation.md).

## Environments and assets

The project controller uses locked Python 3.13. Official Linux serving/evaluator
wheels use a separate Python 3.12 `.venv-eval`; do not install them on macOS.
Repository tests run inside the selected Docker image, whose Python version is
recorded independently from both host environments.

| Input | Location / source of truth |
|---|---|
| Project dependencies | [uv.lock](../uv.lock), `third_party/project-wheelhouse/` |
| Official and resolved evaluator packages | `third_party/wheelhouse/`, `third_party/eval-wheelhouse/`, [eval.lock](eval.lock) |
| Historical task dependencies | `data/wheels/`, `third_party/task-wheel-profiles-all-v1/` |
| Supplemental sandbox packages | [health.lock](health.lock), `third_party/health-wheelhouse/`, `third_party/health-py312-wheelhouse/` |
| Model and source hashes | `models/gemma-4-31b-it-qat-w4a16-ct/download_manifest.json` |
| Official submission and instructions | `data/sample_submission/`, `data/HARNESS_README.md` |
| Tasks and base-only repository assets | `data/tasks.jsonl`, `data/snapshots/`, `data/graphs/`, `data/embeddings/` |
| Frozen development environment binding | [dev_health.json](dev_health.json) |

Acquire assets through the controller with network access and synchronize them to
offline Linux workers. Verify their download manifests. Use the organizer's patched
vLLM wheel even when a public package has the same version. The
[official wheelhouse](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse)
and [Getting Started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent)
are primary sources; the notebook assumes Kaggle's preinstalled environment.

## Installation and preflight

From a prepared Linux checkout:

```bash
make runtime-setup
make sandbox-build
make health-build
make runtime-check
make runtime-probe
make check
make split-check
```

[setup.sh](setup.sh) installs project-owned environments from verified local wheels.
Make uses the bundled Linux uv when available. A fresh editable project build also
needs the cached Hatchling dependencies; the prepared sandbox wheelhouse supplies
them without changing the lock:

```bash
UV_OFFLINE=1 UV_NO_INDEX=1 UV_FIND_LINKS=third_party/sandbox-wheelhouse make check
```

`runtime-check` verifies assets/model hashes without inference. `runtime-probe`
checks imports, sample compilation, metadata exceptions and Docker tools. Neither
is a model score. Retain failed technical records in `.runtime/diagnostics/`.
Check authorized GPU availability separately before serving; do not prune shared
containers, change system services or allocate unrelated devices during setup.

## Sample and registered evaluation

The current TP=1 research runner supports physical GPU 7 as logical cuda:0. It
starts the official server/registry and invokes the unchanged SDK evaluator.
The example below uses that runner; it is not a general claim that GPU 7 is free.

```bash
CUDA_VISIBLE_DEVICES=7 .venv-eval/bin/python -m scripts.runtime.run_research \
  probe --submission experiments/<baseline-run>/config/submission
CUDA_VISIBLE_DEVICES=7 .venv-eval/bin/python -m scripts.runtime.run_research \
  register-baseline --compatibility .runtime/diagnostics/research-compatibility/<completed-probe>
CUDA_VISIBLE_DEVICES=7 .venv-eval/bin/python -m scripts.runtime.run_research \
  run --experiment experiments/<registered-run>
```

Registration and interpretation follow [experiment_v2](../skills/gemma4-developer-agent/experiments.md).
The runner snapshots the explicitly supplied candidate directory. The current
[no-LoRA baseline](../experiments/2026-10-06_001_no-lora-sample/experiment.md) owns its
package in `config/submission/`; use `probe --submission data/sample_submission
--label official-sample` for a separate organizer-sample diagnostic. Operational
budgets come from `eval_config.yaml`, sampling from `configs/sampling.yaml`; no seed
or task cap is injected. `run.json` records actual wrapper settings and source hashes.
Completed observations survive restart, and changed inputs are rejected.

For the user-authorized selection baseline, register from a completed dev parent:

```bash
CUDA_VISIBLE_DEVICES=7 .venv-eval/bin/python -m scripts.runtime.run_research \
  register-selection --parent experiments/<completed-dev-baseline>
CUDA_VISIBLE_DEVICES=7 .venv-eval/bin/python -m scripts.runtime.run_research \
  run --experiment experiments/<registered-selection-run>
```

Selection execution uses the parent's unchanged candidate and runtime configuration.
The public experiment stores registration/configuration and aggregate metrics;
per-task evidence, health flags and detailed logs stay in ignored node-local
`.runtime/closed-selection/<run>/`. Final IDs cannot enter this runner.

The HTTP observer records actual sampling/model routing and forwards unchanged
request bytes. Native ADK compaction has its own omitted sampling fields; these
inherit vLLM/model generation defaults and are audited separately. The runner uses
the scoring settings published in HARNESS_README, including its compaction policy;
the notebook's example differs. The private `scripts/inference.py` is not shipped,
so hidden-entrypoint parity cannot be independently established from this SDK run.

`swegemma eval` expects an existing inference endpoint. The legacy `make sample-smoke`
launcher follows the notebook's TP=4 lifecycle; it does not expand current GPU
authorization. Prefer the TP=1 research runner for the registered baseline.
H200 execution does not establish the L4 sequential runtime/reserve gate.

## Local environment differences

The default local sandbox is bound by dev_health.json. It executes tests with
CPython 3.12.15 and includes base-metadata wheel profiles, src-layout import paths
and hash-verified CP312 companion extensions for the official CP313 wheel injector.
The stock image remains available for explicit compatibility comparisons.

- HTTPBin/pytest-httpbin/Brotli are isolated to Requests tasks. Their plugin/dependency
  effects must not alter unrelated FastAPI/HTTPX cases.
- [sandbox_storage.py](../scripts/runtime/sandbox_storage.py) creates isolated `/data`
  bind mounts for disposable workspaces and bootstrap packages. Solver containers
  never mount the project root, gold labels or shared mutable package directories.
- The TP=1 runner sets loopback interfaces for its own Gloo/NCCL groups. It does not
  modify node services or unrelated process environments.
- Parent evaluator pins are in [official.constraints](official.constraints).
  [overrides.txt](overrides.txt) records the XGrammar/Transformers metadata exception.
  The serving child imports the hash-verified official Instrumentator 8.1 wheel through
  [serving_overlay.py](../scripts/runtime/serving_overlay.py) while the parent retains
  7.1. Its declared Starlette requirement conflicts with the retained parent version.
  Functional compatibility under these exceptions is not a clean dependency graph.
- New batched campaigns use a hash-pinned child import overlay for the Gemma4 tool
  parser. It backports cursor progress guards and string-delimiter handling for
  nested arrays from [upstream vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/parser/gemma4.py).
  Malformed array arguments previously blocked the API event loop. Installed wheel
  bytes and scalar conversion stay unchanged; each run freezes the patched source,
  bootstrap and hashes in config/serving-overlay. This serving change requires new
  experiments and a separate competition deployment check.

These are declared local environment changes, not proof of Kaggle environment parity.
Exact installed versions, Docker digest, model revision and exceptions belong in
each run's snapshot rather than in an evolving machine history here.

For an explicit evaluator SDK comparison, a development-study specification may
declare `evaluation_sdk.directory`, its tree SHA256 and package versions. Store the
unmodified wheel contents and download receipts in technical diagnostics, launch
the controller with that directory first in PYTHONPATH, and freeze a separate copy
in each run's config/evaluation-sdk. Workers load that frozen copy; input hashes,
SDK versions and compatibility probes must agree. This does not alter the installed
environment or include the SDK in submission.zip. Controls and descendants share
the same SDK, and comparisons reject mixed SDK epochs. Dependencies outside this
overlay retain their recorded installed versions. An SDK upgrade requires fresh
technical gates and new research registrations; it cannot change an active run.
The official 0.2.11 update also changes protected-file patch handling and tool-error
callbacks; it is an evaluator/compilation protocol change, not just a dependency
replacement. Record these semantics with the compatibility evidence. Preserve the
fixed backend script and task/test data; keep historical outcomes on their original
SDK. Comparison interpretation follows the validation contract.

## Environment health and evidence

Reuse the frozen dev health mask while its bound inputs match. Do not repeat all-task
gold audits for routine changes. `make gold-health-stock` and `make gold-health`
are explicit CPU environment diagnostics; held-out access must be registered first
under cv_v1, with raw selection/final outputs kept in `.runtime/closed-health`.
The verifier and protected tests remain unchanged.

dev_health.json owns the historical counts, recovered-mask provenance and input
hashes. The original audit registration/summary were removed; its recovered mask
matches the original bytes. Environment health is not a model solve score. Keep
all planned tasks in the primary denominator and use the frozen functional mask
only for the secondary diagnostic.

Known development constraints retained from the health audit:

| Case | Constraint |
|---|---|
| `rich_3486` | Mutually exclusive mandatory Python-version skip conditions |
| `fastapi_14186` | Required cases skip under the supplied Pydantic v2 branch |
| `requests_6589`, `requests_6592`, `requests_6629` | Historical network/redirect behavior differs in the offline environment |
| `requests_6757` | Network behavior and expired mTLS fixture certificate |

Do not alter protected tests, the clock or required-skip semantics to repair these.
Technical logs stay in `.runtime/diagnostics/`; research results stay in
`experiments/`. Consult the specific retained diagnostic when investigating a
failure rather than adding its chronology to the research plan.

## Native public-agent runtime

Keep upstream agent dependencies separate from the organizer evaluator and task
environments. [native/pyproject.toml](native/pyproject.toml) and [native/uv.lock](native/uv.lock)
pin the dependency resolution. Complete upstream code is frozen from clean Git
checkouts at registration; only its dependency closure is installed in the native
worker runtime. Original provider examples are replaced by the local Gemma endpoint.

Git retains registrations, source commits and file hashes, effective configuration,
frozen project connectors, dependency locks and result summaries. Complete downloaded
upstream/backend trees, runtime assets, tokenizer payloads and raw logs/artifacts are
ignored and retained on the execution hosts. A Git checkout alone does not contain
those payloads; restore the registered source revisions and pinned runtime/model
assets before replay. The running Linux experiment directory owns the complete
evidence while a run is active.

With network access on the Mac, prepare the Linux/Python3.12 dependency payload:

```bash
uv export --locked --project runtime/native --no-dev --no-emit-package sweagent \
  --no-emit-package mini-swe-agent --format requirements-txt --output-file runtime/native/dependencies.lock
uv pip install --target third_party/native-runtime/site --python-platform x86_64-manylinux_2_28 \
  --python-version 3.12 --only-binary :all: --link-mode copy --requirements runtime/native/dependencies.lock
uv run --locked python -m scripts.harnesses.native_assets --source third_party/native-runtime/site \
  --output third_party/native-runtime/rex-site
uv run --locked python -m scripts.harnesses.native_assets --tool-wheels \
  --output third_party/native-runtime/tool-wheels
```

Transfer these ignored payloads and the complete upstream checkouts to Linux.
Create `.venv-native` using the evaluator's Python3.12 interpreter and add a
`native_runtime.pth` in its site-packages pointing to the transferred `site` directory.
Set `LITELLM_LOCAL_MODEL_COST_MAP=True` and `HF_HUB_OFFLINE=1` for offline workers.
Keep `.venv-eval` unchanged. The ReX server imports only its isolated dependency
closure inside `/opt/native-rex`; shell/test processes retain the task environment.
The editor's unchanged install script uses pinned transferred wheels.
Agentless's original patch checks invoke `flake8`; its dependency is explicitly
pinned even though the upstream requirements omit it. Native workers regenerate
that console entry point from installed package metadata with the Linux interpreter,
because transferred Mac-generated executable shebangs cannot run on Linux.

### OpenHands benchmark runtime preparation

[native/openhands/pyproject.toml](native/openhands/pyproject.toml) and its lock pin
the original OpenHands SWE-bench benchmark at `405bae7140d7e961a75f4910a0b2e7069731db96`
and the benchmark's SDK Git submodule at `43376f1868ffd702746080714a59c16d3f69ec12`
(SDK, tools, agent-server and workspace 1.27.0). Runtime versions match the authors'
benchmark lock for Linux/Python3.12. This environment remains separate from both
the organizer evaluator and task test dependencies.

The header of [dependencies.lock](native/openhands/dependencies.lock) records the
exact export command. Its excluded packages belong to other benchmark domains
or development tooling: multi-SWE-bench, ProgramBench, Commit0, SWE-smith, SWT-bench
and Pyright. The selected SWE-bench inference entry point uses the retained runtime.
Build the four SDK package wheels from the pinned submodule with the authors'
`uv build --wheel` packaging, then install them without resolving new dependencies.
Prepare the dependency payload on the Mac:

```bash
uv pip install --target third_party/openhands-runtime/site \
  --python-platform x86_64-manylinux_2_28 --python-version 3.12 \
  --only-binary :all: \
  --no-binary func-timeout,jws,docker-registry-client,uncalled-for,tom-swe \
  --link-mode copy --requirements runtime/native/openhands/dependencies.lock
```

Retain the original benchmark, SDK and public-extension Git objects as
`benchmark.bundle`, `sdk.bundle` and `extensions.bundle` beside `site/`. Git objects
are needed by the original benchmark version lookup and offline skill loader.
Record bundle, wheel, installed-site and lock hashes plus package versions in that
payload's `manifest.json`. The prepared extension revision is
`d008b81c44ae4d56d319e3b8f28ca35fc40aacbc`; the original pinned SDK loader selects
its skills without a custom filter.

Transfer the ignored payload to Linux. Create `.runtime/native-openhands` with the
evaluator's Python3.12 interpreter and add a site-packages `.pth` pointing only to
the transferred OpenHands site directory. The connector invokes the original
agent-server inside fresh, network-disabled copies of the prepared task image;
HTTP, streaming and WebSocket traffic cross private Unix sockets. Loopback requests
bypass configured HTTP proxies. Task subprocesses retain their prepared Python
environment. See [the connector](../src/gemma4_agent/harnesses/native_openhands.py).

The complete original entry point has CPU fake-model compatibility checks covering
native file editing, shell execution, finish, patch aggregation and public skills.
Flat and `src` fixtures import the active repository and prepared dependencies after
the workspace relocation. The connector snapshots bind-mounted site-packages and
restores them per native attempt, relocates PYTHONPATH and generated editable metadata,
and runs original benchmark environment setup commands. Private containers and images
are recorded for parent cleanup when the native worker exits or is killed.

The campaign freezes the benchmark's Git-pinned SDK submodule along with its tracked
source. Gemma compatibility and a registered dev75 score remain pending; preparation
and CPU checks are not research results.

### OpenCode release preparation

Use a clean source checkout matching the release pinned by
[the asset preparer](../src/gemma4_agent/harnesses/native_opencode_assets.py).
On the network-enabled controller:

```bash
uv run --locked python -m scripts.harnesses.native_assets --opencode-release \
  --source data/harness_sources/opencode --output third_party/opencode-runtime
```

The preparer checks the GitHub tag against the checkout, verifies release-asset
digests and acquires the ripgrep version declared by that source. Transfer the
ignored payload and complete source checkout to Linux. The campaign freezes the
archive, search binary and manifests; Python workers use the existing native
environment. The original standalone CLI runs inside the prepared task container.
Provider configuration, offline behavior and native completion checks belong to
[the harness component](../src/gemma4_agent/harnesses/README.md).

### RepoGraph builder preparation

The graph builder has a separate Python3.12 environment with the authors' pinned
parser versions in [its project](native/repograph/pyproject.toml) and uv lock.
Repository tests continue to use Python3.13. Prepare Linux dependencies on the
network-enabled controller:

```bash
mkdir -p third_party/repograph-runtime
uv export --project runtime/native/repograph --locked --format requirements-txt \
  --output-file third_party/repograph-runtime/dependencies.lock
uv pip install --python-platform x86_64-unknown-linux-gnu --python-version 3.12 \
  --target third_party/repograph-runtime/site --require-hashes --only-binary :all: \
  --requirements third_party/repograph-runtime/dependencies.lock
uv run --locked python -m scripts.harnesses.native_assets --repograph-builder \
  --source data/harness_sources/repograph \
  --output third_party/repograph-runtime/builder
```

Transfer the ignored payload to Linux and load its packages only in the graph
builder process. The builder executes repository imports during inspection, so
real base repositories must be processed inside their isolated task container.
The original source, compatibility manifest and raw outputs are retained.
Interface repairs and the pending full-agent gate belong to
[the harness component](../src/gemma4_agent/harnesses/README.md).

The optional `agentless` dependency group includes the pinned integration's API
and CST dependencies. Add `--group agentless` to the locked environment/export
commands when preparing that integration. Prepare its source interfaces with:

```bash
uv run --locked python -m scripts.harnesses.native_assets --repograph-agentless \
  --source data/harness_sources/repograph \
  --output third_party/repograph-agentless-runtime/agent
```

Agentless visible regression checks need the isolated extras declared in
[native/visible-tests/pyproject.toml](native/visible-tests/pyproject.toml) and its lock.
Prepare the Linux/Python3.12 payload without replacing the task's Pydantic or other
core dependencies:

```bash
uv pip install --target third_party/native-visible-extras/site --python-platform x86_64-manylinux_2_28 \
  --python-version 3.12 --only-binary :all: --no-deps --link-mode copy \
  pydantic-settings==2.2.1 orjson==3.11.3 python-dotenv==1.2.2 \
  PyJWT==2.9.0 email-validator==2.2.0 dnspython==2.7.0 PyYAML==6.0.2 \
  passlib==1.7.4 bcrypt==4.0.1
```

Only cloned visible-test subprocesses add this site to PYTHONPATH. The official
verifier retains its prepared task environment. A baseline must complete pytest
collection and contain passing test cases; genuine baseline test failures are retained.
Collection failures or empty baselines invalidate the native recipe instead of
silently disabling regression checks. Compatibility probes cover all four dev
repository families before a new Agentless quality registration.

Qwen Code uses the complete Linux standalone archive made by its original packager.
Prepare it on the network-connected Mac from a clean, pinned checkout: install the
exact `packageManager` version with Corepack, run frozen-lockfile installation,
`node scripts/build.js --cli-only`, `npm run bundle`,
`node scripts/prepare-package.js`, and `node scripts/create-standalone-package.js`.
The packager accepts `--target linux-x64`, a verified official Node archive via
`--node-archive`, and Linux optional native packages via `--native-modules-dir`.
Require the Linux PTY prebuild with `QWEN_STANDALONE_REQUIRE_NODE_PTY_PREBUILD=1`.
Verify native package archive integrities against the source pnpm lock before packaging.

Transfer the archive and `SHA256SUMS` into `third_party/qwen-runtime/standalone/`,
the build's source/runtime provenance into `third_party/qwen-runtime/download-manifest.json`,
and native package provenance into `third_party/qwen-runtime/linux-modules/manifest.json`.
Native registration verifies the archive checksum and matching source commit before
freezing these assets. The container runs the archive's original CLI and bundled
Node; no system npm install or Internet connection is required. A CPU transport
probe exercises the original file and shell tools before a Gemma compatibility probe.

The [harness component](../src/gemma4_agent/harnesses/README.md) owns commands and
method differences. Native local evaluation is distinct from competition ADK
packaging and L4 replay. Runtime probes stay in `.runtime/diagnostics/`.

## External317 shared serving

The active validation uses Andrey's unchanged external backend, snapshots and locks.
Its source bytes are pinned under .runtime/diagnostics/cv2-migration/backend before
execution. The pool imports that backend with the same swegemma/adk-submission/
adk-eval-core/google-adk versions (0.2.7/0.2.12/0.1.0/1.36.1). Agent and verification
commands retain its user/mount/network namespaces and two-CPU command allocation.
Repository orchestration tests use Python 3.13; the evaluator uses Python 3.12 and
external sandbox environments use Python 3.13.7. The isolated worker imports only its
frozen source snapshot. Its package caches and temporary sandboxes remain on the node.

Pool usage and timing interpretation: [evaluation component](../src/gemma4_agent/evaluation/README.md).
