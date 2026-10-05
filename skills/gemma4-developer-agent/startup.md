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
make check
make split-check
make runtime-probe
```

The installer is [runtime/setup.sh](../../runtime/setup.sh). Make automatically
uses the bundled Linux uv when present. Project commands ignore the host's global
index configuration to preserve the root lock's provenance; offline-installed
packages still have the exact root lock versions. No GPU inference occurs during setup.
The registered [runtime probe](../../scripts/runtime/check_eval_runtime.py) records native
imports, sample compilation, declared metadata exceptions and Docker tool checks.
It does not load model weights or evaluate any real task. Retain failed probe runs;
changed code or packages require a new registration. The sandbox reproduces the
official Dockerfile's tools and Python shims with a
pinned Debian base and locally downloaded packages; Docker builds with network
disabled. Task wheels are copied separately by the evaluator from `data/wheels/`.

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
Default task: `requests_6589`, within frozen dev smoke. TP=4, context=32768,
BF16 activations, Gemma4 tool/reasoning parsers, LoRA enabled, 50 tool calls,
100 turns, 30 minutes and 300 seconds per shell command. These H200 runs do not
establish L4 throughput or the competition's 12-hour sequential runtime gate.

Before any model process starts, the launcher creates an `experiment_v2`
compatibility registration, submission snapshot, input/version hashes and index
entry. It preserves vLLM logs, evaluator artifacts, a raw result and probe record,
including aborted launches. Never rerun into an existing experiment directory.
Solver-visible inputs are the selected official submission, sanitized issue and
base repository; the evaluator-only task record remains outside the sandbox.

The first probe does not establish a healthy denominator, effective HTTP seeds,
thinking/sampling propagation, adapter effects, or a solve-rate gain. Those remain
registered Phase A gates. Inspect actual traces and failures before moving to
the stripped baseline, gold-patch health checks on dev and A/B comparisons under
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
active experiment index. It contains no model inference or task evaluation.
Future registered compatibility and competition runs follow the experiment contract.

Preparation is distinct from a model baseline. The model transfer is still incomplete;
`make runtime-check` must pass before launch. Preparation does not establish
model-serving or sample task success. Keep the final holdout closed and
keep the user phase order: harness/prompts first, no early SFT.
