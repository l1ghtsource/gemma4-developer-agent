import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

from gemma4_agent.harnesses.native_provider_budget import PROVIDER_BUDGET_POLICY

QWEN_CONTEXT_POLICY = {
    "name": "qwen-context-v1",
    "source_commit": "1aba19c87889e8bd55f5249b81e21d8de3f056dd",
    "estimate_padding_tokens": 0,
    "provider_budget_policy": PROVIDER_BUDGET_POLICY,
    "changes": "Replace the native estimate-derived 20000-token padding with exact provider request validation; preserve native output ceiling, window clamp, compaction, prompts, tools and sampling",
}
BUNDLE_PATH = "lib/chunks/chunk-VJNW52MF.js"
BUNDLE_SHA256 = "c76b9244b0e346e347efc98ba5a60f3feeb02ec0595a381919fb482fdf85e4e0"
ORIGINAL_PADDING = b"var ESTIMATE_CLAMP_OVERHEAD_PAD=2e4;"
ADAPTED_PADDING = b"var ESTIMATE_CLAMP_OVERHEAD_PAD=0;"


def adapt_qwen_bundle(original: bytes) -> tuple[bytes, dict[str, Any]]:
    """Change one pinned numeric initializer while preserving every other bundle byte."""
    digest = hashlib.sha256(original).hexdigest()
    if digest != BUNDLE_SHA256 or original.count(ORIGINAL_PADDING) != 1:
        raise ValueError("Qwen context adaptation requires the pinned original bundle")
    adapted = original.replace(ORIGINAL_PADDING, ADAPTED_PADDING, 1)
    return adapted, {
        "policy": QWEN_CONTEXT_POLICY["name"],
        "bundle_path": BUNDLE_PATH,
        "original_sha256": digest,
        "adapted_sha256": hashlib.sha256(adapted).hexdigest(),
        "original_initializer": ORIGINAL_PADDING.decode(),
        "adapted_initializer": ADAPTED_PADDING.decode(),
        "replacements": 1,
    }


def apply_qwen_context(
    package: Path, output: Path, policy: dict[str, Any], provider_policy: dict[str, Any] | None
) -> dict[str, Any]:
    """Require exact provider validation before removing the redundant estimate padding."""
    if policy != QWEN_CONTEXT_POLICY or provider_policy != PROVIDER_BUDGET_POLICY:
        raise ValueError("Qwen context adaptation requires its exact provider budget bridge")
    bundle = package / BUNDLE_PATH
    if bundle.is_symlink() or not bundle.resolve().is_relative_to(package.resolve()):
        raise ValueError("Qwen context bundle escapes the private native package")
    adapted, manifest = adapt_qwen_bundle(bundle.read_bytes())
    bundle.write_bytes(adapted)
    (output / "qwen_context_patch.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_qwen_context_patch(archive: Path, measured: dict[str, Any]) -> None:
    """Verify the observed substitution against the frozen original standalone archive."""
    with tarfile.open(archive) as source:
        stream = source.extractfile("qwen-code/" + BUNDLE_PATH)
        if stream is None:
            raise ValueError("Qwen archive has no pinned context bundle")
        _, expected = adapt_qwen_bundle(stream.read())
    if measured != expected:
        raise ValueError("Qwen observed context substitution differs from its original bundle")
