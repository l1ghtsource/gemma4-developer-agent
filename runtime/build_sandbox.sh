#!/usr/bin/env bash
# Build without sending the project, task labels or model weights to Docker.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .runtime

sandbox_context="$(mktemp -d .runtime/sandbox-context.XXXXXX)"
trap 'rm -rf "$sandbox_context"' EXIT

cp -al third_party/debian/repo "$sandbox_context/debian"
cp -al third_party/sandbox-wheelhouse "$sandbox_context/python-wheels"
cp runtime/sandbox.lock "$sandbox_context/sandbox.lock"
cp data/docker/imp.py data/docker/telnetlib.py "$sandbox_context/"

docker build --network=none -t swebench-sandbox:gemma4-v28 \
  -f runtime/Dockerfile.sandbox "$sandbox_context"
