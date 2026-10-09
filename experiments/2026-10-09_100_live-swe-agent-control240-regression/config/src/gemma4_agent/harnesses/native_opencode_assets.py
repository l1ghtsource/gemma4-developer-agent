import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import httpx

OPENCODE_VERSION = "v1.18.35"


def fetch_opencode_release(source: Path, target: Path) -> dict[str, Any]:
    """Prepare the authors' verified release and its source-pinned offline search dependency."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=source, text=True).strip():
        raise ValueError("OpenCode source must be a clean pinned checkout")
    version_source = source / "packages/core/src/ripgrep/binary.ts"
    match = re.search(r'const VERSION = "([0-9.]+)"', version_source.read_text())
    if match is None:
        raise ValueError("OpenCode source does not declare the expected ripgrep version")
    ripgrep_version = match[1]
    blobs: dict[str, bytes] = {}
    dependencies = []
    with httpx.Client(timeout=120, follow_redirects=True, trust_env=False) as client:
        response = client.get(
            f"https://api.github.com/repos/anomalyco/opencode/git/refs/tags/{OPENCODE_VERSION}"
        )
        response.raise_for_status()
        tag = response.json()["object"]
        if tag["type"] != "commit" or tag["sha"] != commit:
            raise ValueError("OpenCode release tag differs from the checked-out source")
        releases = [
            ("anomalyco/opencode", OPENCODE_VERSION, "opencode-linux-x64.tar.gz", "opencode"),
            (
                "BurntSushi/ripgrep",
                ripgrep_version,
                f"ripgrep-{ripgrep_version}-x86_64-unknown-linux-musl.tar.gz",
                "rg",
            ),
        ]
        manifest = {}
        for repository, version, filename, executable in releases:
            response = client.get(
                f"https://api.github.com/repos/{repository}/releases/tags/{version}"
            )
            response.raise_for_status()
            release = response.json()
            asset = next(item for item in release["assets"] if item["name"] == filename)
            cached = target / filename
            content = cached.read_bytes() if cached.is_file() else b""
            if asset.get("digest") != "sha256:" + hashlib.sha256(content).hexdigest():
                response = client.get(asset["browser_download_url"])
                response.raise_for_status()
                content = response.content
            digest = hashlib.sha256(content).hexdigest()
            if asset.get("digest") != "sha256:" + digest:
                raise ValueError(f"Release asset digest differs: {filename}")
            with tarfile.open(fileobj=io.BytesIO(content)) as archive:
                matches = [
                    member
                    for member in archive.getmembers()
                    if Path(member.name).name == executable and member.isfile()
                ]
                if len(matches) != 1 or (stream := archive.extractfile(matches[0])) is None:
                    raise ValueError(f"Release must contain one {executable} executable")
                binary = stream.read()
            blobs[filename] = content
            blobs[executable] = binary
            binary_digest = hashlib.sha256(binary).hexdigest()
            if executable == "opencode":
                manifest = {
                    "version": version,
                    "source_commit": commit,
                    "source_url": "https://github.com/" + repository,
                    "release_url": release["html_url"],
                    "asset_url": asset["browser_download_url"],
                    "asset_sha256": digest,
                    "release_asset_digest": asset["digest"],
                    "binary_sha256": binary_digest,
                }
            else:
                dependencies.append(
                    {
                        "package": "ripgrep",
                        "version": version,
                        "filename": filename,
                        "url": asset["browser_download_url"],
                        "sha256": digest,
                        "binary_sha256": binary_digest,
                    }
                )
    target.mkdir(parents=True, exist_ok=True)
    for name, content in blobs.items():
        destination = target / name
        destination.write_bytes(content)
        if name in {"opencode", "rg"}:
            destination.chmod(0o755)
    (target / "dependency-manifest.json").write_text(json.dumps(dependencies, indent=2) + "\n")
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
