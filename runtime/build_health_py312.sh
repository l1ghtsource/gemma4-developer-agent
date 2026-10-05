#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'PY'
from pathlib import Path
from scripts.runtime.runtime_tools import sha256, verify_py312_companions
import json

manifest = verify_py312_companions()
assert manifest['health_lock_sha256'] == sha256(Path('runtime/health.lock'))
tools = json.loads(Path('third_party/tools/manifest.json').read_text())
expected = next(f['sha256'] for f in tools['files'] if f['name'] == 'python312')
assert sha256(Path('third_party/tools/python312.tar.gz')) == expected
PY

health_context="$(mktemp -d .runtime/health-py312-context.XXXXXX)"
trap 'rm -rf "$health_context"' EXIT
.venv/bin/python - "$health_context" <<'PY'
import json
import os
import sys
from pathlib import Path

source = Path('third_party/health-py312-wheelhouse')
destination = Path(sys.argv[1]) / 'companion-wheels'
destination.mkdir()
for entry in json.loads((source / 'download_manifest.json').read_text())['files']:
    os.link(source / entry['path'], destination / entry['path'])
PY
tar -xzf third_party/tools/python312.tar.gz -C "$health_context"
mv "$health_context/python" "$health_context/python312"

docker build --network=none -t swebench-sandbox:gemma4-v28-health-py312 \
  -f runtime/Dockerfile.health-py312 "$health_context"
