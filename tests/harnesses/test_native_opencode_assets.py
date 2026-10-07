import hashlib
import io
import tarfile
from pathlib import Path

import httpx
import pytest

from gemma4_agent.harnesses.native_opencode_assets import fetch_opencode_release


@pytest.fixture
def release_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict]:
    source = tmp_path / "source"
    version_source = source / "packages/core/src/ripgrep/binary.ts"
    version_source.parent.mkdir(parents=True)
    version_source.write_text('const VERSION = "15.1.0"')
    commit = "a" * 40

    def git_output(command: list[str], **kwargs: object) -> str:
        return "" if "status" in command else commit + "\n"

    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_opencode_assets.subprocess.check_output", git_output
    )

    def archive(name: str, content: bytes) -> bytes:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            item = tarfile.TarInfo(name)
            item.size = len(content)
            item.mode = 0o755
            tar.addfile(item, io.BytesIO(content))
        return buffer.getvalue()

    blobs = {
        "opencode-linux-x64.tar.gz": archive("opencode", b"original-release-binary"),
        "ripgrep-15.1.0-x86_64-unknown-linux-musl.tar.gz": archive(
            "ripgrep/rg", b"original-search-binary"
        ),
    }
    control = {"tag_sha": commit, "bad_digest": False, "refuse_download": False}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/git/refs/tags/" in url:
            return httpx.Response(
                200, json={"object": {"type": "commit", "sha": control["tag_sha"]}}
            )
        if "/releases/tags/" in url:
            name = next(
                name
                for name in blobs
                if name.startswith("ripgrep" if "ripgrep" in url else "opencode")
            )
            digest = "0" * 64 if control["bad_digest"] else hashlib.sha256(blobs[name]).hexdigest()
            return httpx.Response(
                200,
                json={
                    "html_url": url,
                    "assets": [
                        {
                            "name": name,
                            "browser_download_url": "https://fixture.invalid/" + name,
                            "digest": "sha256:" + digest,
                        }
                    ],
                },
            )
        return (
            httpx.Response(503)
            if control["refuse_download"]
            else httpx.Response(200, content=blobs[url.rsplit("/", 1)[-1]])
        )

    original_client = httpx.Client
    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_opencode_assets.httpx.Client",
        lambda **kwargs: original_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    return source, tmp_path / "assets", control


def test_preparer_verifies_archives_and_keeps_executables(release_assets: tuple) -> None:
    source, target, _ = release_assets
    manifest = fetch_opencode_release(source, target)
    assert manifest["source_commit"] == "a" * 40
    assert (target / "opencode").read_bytes() == b"original-release-binary"
    assert (target / "rg").read_bytes() == b"original-search-binary"
    assert (target / "opencode").stat().st_mode & 0o111 == 0o111
    assert (target / "rg").stat().st_mode & 0o111 == 0o111
    assert (target / "dependency-manifest.json").is_file()


def test_verified_cached_archives_do_not_need_another_download(release_assets: tuple) -> None:
    source, target, control = release_assets
    first = fetch_opencode_release(source, target)
    control["refuse_download"] = True
    assert fetch_opencode_release(source, target) == first


@pytest.mark.parametrize("defect", ["tag_sha", "bad_digest"])
def test_preparer_refuses_unverified_inputs_without_publishing_assets(
    release_assets: tuple, defect: str
) -> None:
    source, target, control = release_assets
    control[defect] = "b" * 40 if defect == "tag_sha" else True
    with pytest.raises(ValueError, match="differs"):
        fetch_opencode_release(source, target)
    assert not target.exists()
