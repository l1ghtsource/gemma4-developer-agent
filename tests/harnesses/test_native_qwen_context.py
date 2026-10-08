import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.harnesses import native_qwen_context as context
from gemma4_agent.harnesses.native_provider_budget import (
    PROVIDER_BUDGET_POLICY,
    ProviderContextOverflow,
    fit_provider_output,
)


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, bytes]:
    package = tmp_path / "package"
    path = package / context.BUNDLE_PATH
    path.parent.mkdir(parents=True)
    original = (
        b'var PROMPT="Original prompt: reserve 20000 tokens";'
        + context.ORIGINAL_PADDING
        + b"function nativeLoop(){return ESTIMATE_CLAMP_OVERHEAD_PAD;}"
    )
    path.write_bytes(original)
    monkeypatch.setattr(context, "BUNDLE_SHA256", hashlib.sha256(original).hexdigest())
    return package, original


@pytest.mark.parametrize("provider", [None, {}, {"name": "unbounded"}])
def test_context_padding_cannot_change_without_exact_provider_guard(
    bundle: tuple[Path, bytes], tmp_path: Path, provider: dict | None
) -> None:
    package, original = bundle
    with pytest.raises(ValueError, match="exact provider"):
        context.apply_qwen_context(package, tmp_path, context.QWEN_CONTEXT_POLICY, provider)
    assert (package / context.BUNDLE_PATH).read_bytes() == original


def test_context_patch_preserves_prompts_and_loop_and_verifies_original_archive(
    bundle: tuple[Path, bytes], tmp_path: Path
) -> None:
    package, original = bundle
    archive = tmp_path / "original.tar.gz"
    with tarfile.open(archive, "w:gz") as target:
        entry = tarfile.TarInfo("qwen-code/" + context.BUNDLE_PATH)
        entry.size = len(original)
        target.addfile(entry, io.BytesIO(original))
    manifest = context.apply_qwen_context(
        package, tmp_path, context.QWEN_CONTEXT_POLICY, PROVIDER_BUDGET_POLICY
    )
    adapted = (package / context.BUNDLE_PATH).read_bytes()
    assert adapted.replace(context.ADAPTED_PADDING, context.ORIGINAL_PADDING, 1) == original
    context.verify_qwen_context_patch(archive, manifest)
    with pytest.raises(ValueError, match="observed context"):
        context.verify_qwen_context_patch(archive, manifest | {"adapted_sha256": "other"})
    bounded, _ = fit_provider_output(
        {"messages": [], "max_tokens": 32000}, 16534, PROVIDER_BUDGET_POLICY
    )
    assert 16534 + bounded["max_tokens"] + 128 == 32768
    with pytest.raises(ProviderContextOverflow):
        fit_provider_output({"messages": [], "max_tokens": 4000}, 32768, PROVIDER_BUDGET_POLICY)


def test_padding_patch_refuses_unpinned_or_already_changed_bundle(
    bundle: tuple[Path, bytes],
) -> None:
    _, original = bundle
    for changed in (
        original + b" ",
        original.replace(context.ORIGINAL_PADDING, context.ADAPTED_PADDING),
    ):
        with pytest.raises(ValueError, match="pinned original bundle"):
            context.adapt_qwen_bundle(changed)
