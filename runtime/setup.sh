#!/usr/bin/env bash
# Install into project-owned environments; preserve global Python and uv settings.
set -euo pipefail
cd "$(dirname "$0")/.."

eval_uv="third_party/tools/uv/uv-x86_64-unknown-linux-gnu/uv"
eval_python="third_party/tools/python312/python/bin/python3.12"
project_python="${PROJECT_PYTHON:-python3.13}"

test -x "$eval_uv"
test -x "$eval_python"
test -f runtime/eval.lock

"$eval_uv" --no-config venv .venv --python "$project_python" --allow-existing

mkdir -p .runtime

# Export preserves the root lock's versions/hashes while pip sync uses the host mirror.
"$eval_uv" --no-config export --quiet --frozen --no-emit-project -o .runtime/project.lock
"$eval_uv" pip sync .runtime/project.lock --python .venv/bin/python --require-hashes \
  --no-index --find-links third_party/project-wheelhouse
"$eval_uv" --no-config venv .venv-eval --python "$eval_python" --allow-existing
"$eval_uv" pip sync runtime/eval.lock --python .venv-eval/bin/python --require-hashes \
  --no-index --find-links third_party/wheelhouse --find-links third_party/eval-wheelhouse
# Never substitute a public wheel for the organizer's patched build.
"$eval_uv" pip install --python .venv-eval/bin/python --no-deps --reinstall \
  third_party/wheelhouse/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl

# The XGrammar/Transformers metadata exception is audited by the registered runtime probe.
.venv/bin/pre-commit install
