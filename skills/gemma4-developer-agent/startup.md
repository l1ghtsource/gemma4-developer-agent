# Linux runtime and the first sample probe

Start here before A/B experiments. The research environment uses Python 3.13;
the organizer's wheelhouse v28 contains CPython 3.12 native wheels, so serving and
evaluation use a separate `.venv-eval`. Do not install those Linux wheels on macOS.

Primary sources: [official wheelhouse](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse)
and [Getting Started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent).
Downloaded bytes are local assets in `third_party/`, excluded from Git. The dataset
is pinned to version 28; `download_manifest.json` records every wheel's SHA256.
The notebook is a reference, not a safe unattended launch script: its first-task
selection must be replaced by our frozen smoke IDs, and its Kaggle preinstalled
packages must be replaced by a resolved Linux environment.

## Locations and installation

Target checkout: `/data/projects/ryzhichkin/gemma4-developer-agent` on `stage-h200-node2`.

| Path | Purpose |
|---|---|
| `data/tasks.jsonl`, `snapshots/`, `graphs/`, `embeddings/` | Evaluator inputs; never mount the project root in the solver |
| `data/wheels/` | Offline repository/test dependencies inside task sandboxes |
| `data/sample_submission/` | Official declarative agent, prompts and sample adapters |
| `third_party/wheelhouse/` | Official Linux serving/compiler/evaluator wheels |
| `third_party/project-wheelhouse/` | Hash-verified Linux wheels exported from the root uv.lock |
| `third_party/eval-wheelhouse/`, `sandbox-wheelhouse/`, `debian/` | Remaining offline runtime and sandbox packages with manifests |
| `third_party/health-wheelhouse/`, `compat-wheelhouse/` | Hash-verified supplemental test dependencies and historical versions |
| `third_party/task-wheel-profiles-all-v1/` | All129 per-task wheels selected from base metadata; evaluator-only |
| `third_party/health-py312-wheelhouse/` | CPython 3.12 companion extensions for sandbox tests |
| `third_party/tools/` | Project-owned uv and standalone Linux Python 3.12 |
| `models/gemma-4-31b-it-qat-w4a16-ct/` | Kaggle model revision 2 and download manifest |
| `.venv/`, `.venv-eval/` | Separate research and serving environments |

The host's uv index is an internal PyPI mirror. It may lack versions from our root
lock; root installation therefore uses the complete offline wheel set. Evaluator
transitive dependencies use the host index where available, with explicit pins
and hashes in [eval.lock](../../runtime/eval.lock). A complete offline evaluator
wheel set is also prepared because the node cannot fetch PyTorch/Debian directly.
The organizer's patched vLLM
must come from its local wheel, even when public PyPI reports the same version.
Never regenerate uv.lock merely to accommodate a mirror or install into a global environment.

Wheel metadata does not form a fully consistent fresh dependency graph. The
organizer notebook uses `--no-deps` over an existing Kaggle environment. Our
[constraints](../../runtime/official.constraints) preserve supplied package versions
except OTLP exporter 1.44.0 → 1.41.1 (ADK SDK cap) and Prometheus instrumentator
8.1.0 → 7.1.0 (ADK requires Starlette <1). The supplied XGrammar 0.2.5.post1
declares Transformers <5 despite the supplied Transformers 5.13.1;
[overrides.txt](../../runtime/overrides.txt) records that exception. Do not report
an unqualified dependency-check pass or exact Kaggle environment parity. Serving,
compiler and adapter behavior require the compatibility gates under these pins.

```bash
cd /data/projects/ryzhichkin/gemma4-developer-agent
make runtime-setup
make sandbox-build
make health-build
make check
make split-check
make runtime-probe
```

The installer is [runtime/setup.sh](../../runtime/setup.sh). Make automatically
uses the bundled Linux uv when present. Project commands ignore the host's global
index configuration to preserve the root lock's provenance; offline-installed
packages still have the exact root lock versions. No GPU inference occurs during setup.
The [runtime probe](../../scripts/runtime/check_eval_runtime.py) records native
imports, sample compilation, declared metadata exceptions and Docker tool checks.
It does not load model weights or evaluate any real task. Retain failed probe runs;
changed probe inputs require a new diagnostic record. The sandbox reproduces the
official Dockerfile's tools and Python shims with a
pinned Debian base and locally downloaded packages; Docker builds with network
disabled. Task wheels are copied separately by the evaluator from `data/wheels/`.

## Environment health

`make gold-health-stock` reproduces the supplied task-wheel selection without
supplemental packages. `make gold-health` runs a full CPU-only **all129** base/gold
audit: dev75 + selection27 + final27. Use the retained dev health mask when its input
hashes still match; do not repeat the audit for routine edits. This is the authorized environment
audit, not a model/candidate final evaluation. Every pair uses fresh containers and the
unchanged `swegemma.harness.verification.verify_task`, including protected-test restore
and required JUnit-node checks. Register held-out access before execution; detailed
selection/final results stay under `.runtime/closed-health/<run_id>/`. Publish dev
evidence and aggregate environment counts only. Failed/incomplete runs are retained.

The original image remains `swebench-sandbox:gemma4-v28`. The separate
`swebench-sandbox:gemma4-v28-health` image adds the pinned packages in
[health.lock](../../runtime/health.lock) and puts `/workspace/src:/workspace` first in
`PYTHONPATH` so src-layout repositories execute checkout code. No task source, gold
patch, withheld test or official verifier is modified. Network access remains `none`.
These local changes are not an assertion of exact Kaggle environment parity.
The default local image, `swebench-sandbox:gemma4-v28-health-py312`, executes
repository tests with CPython **3.12.15**, not the host/research Python. It retains
the official injector's hardcoded `python3.13/site-packages` destination and adds
hash-verified CP312 native companion extensions. The original 3.13 image remains
available for explicit environment comparisons.

[build_task_wheels.py](../../scripts/runtime/build_task_wheels.py) reads only base
snapshots: declared Starlette ranges, Poetry-locked Pygments/attrs and exact
dirty-equals/pytest-httpbin test requirements. It creates hash-verified hard-linked
profiles without reading patches/tests or changing the supplied wheel archive.
Older profiles used by retained runs remain available for reproduction. The vendor
injector skips pytest-httpbin, so its exact base-declared wheel is also applied to
each disposable bootstrap package copy. This honors the repository's dependency
pin without modifying the plugin source or the verifier.
The HTTPBin/pytest-httpbin/Brotli stack is restricted to Requests tasks. Remove its
pytest entrypoint together with its dependencies from other disposable package copies;
removing Brotli alone breaks pytest plugin autoload. Brotli otherwise
changes HTTPX's automatic Accept-Encoding header and breaks unrelated FastAPI
snapshots. This isolation is declared in registration and applied identically to
the solver/evaluator, with no test edits or monkeypatches.
The vendor's unpacked-wheel cache uses an invariant `sp_base.tar` name; both launchers
isolate its temporary root by wheel-set hash. The health runner uses separate worker
processes and closes Docker clients to avoid cache contamination and FD exhaustion.

The node's shared Docker `/var` filesystem is small. Both launchers use
[sandbox_storage.py](../../scripts/runtime/sandbox_storage.py) to put disposable
`/workspace`, `/tmp`, `/var/tmp` and bootstrap site-packages on the large `/data`
filesystem. Every container gets independent copies and cleanup; the project root,
task labels and shared mutable package directories are never mounted. Network,
memory and CPU constraints are unchanged. Rootless Docker is not configured: the
node lacks newuidmap/newgidmap. Do not prune shared containers or change the daemon.

Active local readiness is bound to measured evidence by
[dev_health.json](../../runtime/dev_health.json), with input hashes and Docker digest.
The sample launcher verifies this record, the actual wheel bytes and a functional
gold-checked smoke task before GPU allocation. It copies the frozen health manifest
into its technical record. `--stock-environment` explicitly reproduces the original
image/wheels for a compatibility diagnostic; it does not inherit local health claims.

The organizer's [100% gold confirmation](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744259)
refers to the more rigorously filtered hidden **test set**. The same reply acknowledges
public training-set deficiencies. Public gold health is measured separately; no
Python version can repair contradictory mandatory skip conditions by itself.
Keep every planned task in the primary model-score denominator. A functional health
mask is a secondary diagnostic and may exclude base-already-PASS or base-collection
cases even when their gold patch passes the official scorer.

Historical all129 environment audit, CPython 3.12.15, image digest recorded in
dev_health.json: gold PASS was **114/129**
(dev69/75, selection26/27, final19/27); strict functional FAIL-to-PASS is **92/129**
(dev59/75). Stock dev gold health was 23/75; the corrected Python 3.13 run was 67/75.
These are environment observations, not model scores or proof that every alternative
patch on a gold-failing task must fail.

The original diagnostic folders were removed. The dev75 mask was recovered from
retained evaluator data and matches its original SHA256 byte-for-byte. Its binding
includes the recovery record and environment hashes. The original audit registration
and summary are unavailable; the aggregate counts above remain historical observations.
Recovery did not rerun tests or publish held-out task details.

Known remaining development constraints:

| Task(s) | Observed cause | Interpretation |
|---|---|---|
| `rich_3486` | Required tests have mutually exclusive Python <3.11 / >=3.11 skip conditions | Both cannot be PASS under one unchanged Python runtime |
| `fastapi_14186` | Three required cases skip under the supplied Pydantic v2 branch | Version-specific public task; skipped required nodes remain failures |
| `requests_6589`, `requests_6592`, `requests_6629` | Network-none returns immediate unreachable/ConnectionError; invalid redirect behavior differs in current HTTPBin | Historical environment incompatibility, not missing imports |
| `requests_6757` | The same unreachable-network cases plus expired mTLS fixture certificate | Protected historical fixture; do not change tests or the clock |

Detailed held-out cases remain closed. Dependency fixes alone do not resolve every
public task. Keep the honest all-task scores and separately report the frozen health
diagnostic; never turn skipped tests into passing results.

## First sample execution

The `swegemma eval` CLI expects a running inference endpoint; it does not start
vLLM. [run_sample.py](../../scripts/runtime/run_sample.py) follows the notebook's explicit
`VllmServer` → model/adapter registry → Docker `Evaluator` lifecycle. It retains
the official sample adapters and sampling YAML. This is a compatibility probe;
the later stripped official no-adapter baseline is a separate experiment.

After model copying finishes:

```bash
cd /data/projects/ryzhichkin/gemma4-developer-agent
make runtime-check
nvidia-smi
CUDA_VISIBLE_DEVICES=2,3,4,5 make sample-smoke
```

The entrypoint requires four distinct GPUs with at most 1 GiB already used and
checks the full model/wheel hashes before serving. The listed GPU indices were
free during preparation; choose currently free devices at launch. It refuses
non-smoke tasks, including the previously suggested final task `fastapi_15661`.
Default task: `httpx_3672`, within frozen dev smoke and checked for functional
base FAIL / gold PASS. The old Requests default has unrelated environment failures;
use it only for explicit CPU diagnosis or stock compatibility reproduction.
TP=4, context=32768,
BF16 activations, Gemma4 tool/reasoning parsers, LoRA enabled, 50 tool calls,
100 turns, 30 minutes and 300 seconds per shell command. These H200 runs do not
establish L4 throughput or the competition's 12-hour sequential runtime gate.

Before any model process starts, the launcher creates a `runtime_diagnostic_v1`
record under `.runtime/diagnostics/sample-smoke/`, with a submission snapshot and
input/version hashes. It does not change the experiment index. It preserves vLLM
logs, evaluator artifacts, a raw result and probe record,
including aborted launches. Never overwrite an existing diagnostic record.
Solver-visible inputs are the selected official submission, sanitized issue and
base repository; the evaluator-only task record remains outside the sandbox.

The first model probe does not establish effective HTTP seeds,
thinking/sampling propagation, adapter effects, or a solve-rate gain. Those remain
Phase A checks. Inspect actual traces and failures before moving to
the stripped baseline, frozen dev health evidence and A/B comparisons under
[validation.md](validation.md) and [experiments.md](experiments.md).

## Preparation status

The initial readiness probes passed native imports, Gemma4 SupportsLoRA interface,
sample compilation and Docker
tools on the node. Dependency checking recorded exactly the declared XGrammar
metadata exception; it did not yield an unqualified clean pass. Root project checks
and frozen cv_v1 hashes also passed. Official wheels, 206 transitive wheels,
22 sandbox Python wheels and 36 Debian packages are available locally and on the node.

The initial installation probe record is retained on the node in
`.runtime/runtime-readiness/2026-10-05_001_runtime-readiness-034131/`, outside the
experiment index. It contains no model inference or task evaluation.
New compatibility probes use `.runtime/diagnostics/`. Baseline and method comparisons
follow the experiment contract.

The all129 CPU gold/base audit and isolated storage/dependency bootstrap are complete.
The sample defaults to the measured environment and copies its dev mask
and active binding into its technical record. Maintained Python module headers have no
docstrings or future-annotations imports; downloaded sources and frozen run inputs
remain unchanged.

All eight model files on the node match the original Kaggle download hashes.
`make runtime-check` must pass before launch. Preparation does not establish
model-serving or sample task success. Keep the final holdout closed and
keep the user phase order: harness/prompts first, no early SFT.

## Where outputs belong

Technical records use `.runtime/diagnostics/runtime-readiness/`,
`.runtime/diagnostics/sample-smoke/` and `.runtime/diagnostics/gold-health/`.
These helpers never create `experiments/` folders or index entries. Keep the active
dev health mask and its provenance available under `.runtime/`; removing those
files invalidates preflight even if the Docker image is unchanged.
Research experiments start with the stripped official baseline and method comparisons.
