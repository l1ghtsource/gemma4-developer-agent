#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'PY'
from pathlib import Path
from scripts.runtime.runtime_tools import sha256, verify_manifest

manifest = verify_manifest(Path('third_party/health-wheelhouse'))
assert manifest['lock_sha256'] == sha256(Path('runtime/health.lock'))
PY

health_context="$(mktemp -d .runtime/health-context.XXXXXX)"
trap 'rm -rf "$health_context"' EXIT
cp -al third_party/health-wheelhouse "$health_context/health-wheels"
cp runtime/health.lock "$health_context/health.lock"

docker build --network=none -t swebench-sandbox:gemma4-v28-health \
  -f runtime/Dockerfile.health "$health_context"
