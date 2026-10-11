import fcntl
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import parse_wheel_filename

from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.package_builder import isolated_package_command
from gemma4_agent.data_pipeline.package_index import (
    PACKAGE_CDN_HOSTS,
    PYTORCH_PACKAGES,
    cpu_index_wheels,
)


def target_tags() -> dict[object, int]:
    platforms = [f"manylinux_2_{v}_x86_64" for v in range(41, 4, -1)]
    platforms.extend(
        ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    )
    tags = [
        *cpython_tags((3, 12), abis=["cp312"], platforms=platforms),
        *compatible_tags((3, 12), interpreter="cp312", platforms=platforms),
    ]
    return {tag: rank for rank, tag in reversed(list(enumerate(tags)))}


def choose_wheel(files: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = target_tags()
    choices = []
    for item in files:
        filename = str(item["filename"])
        if not filename.endswith(".whl") or item.get("yanked"):
            continue
        _, _, _, tags = parse_wheel_filename(filename)
        matching = [ranks[tag] for tag in tags if tag in ranks]
        if matching:
            choices.append((min(matching), filename, item))
    if not choices:
        raise ValueError("No Python 3.12 Linux x86_64 binary wheel")
    return min(choices, key=lambda item: (item[0], item[1]))[2]


def download_package(
    opener: urllib.request.OpenerDirector,
    url: str,
    partial: Path,
    digest: str,
    *,
    maximum_bytes: int = 2 * 1024**3,
    maximum_seconds: float = 300,
) -> None:
    started = time.monotonic()
    offset = partial.stat().st_size if partial.exists() else 0
    if offset and sha256(partial.read_bytes()) == digest:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with opener.open(request, timeout=30) as response:
        resume = response.status == 206 and offset > 0
        if resume and not str(response.headers.get("Content-Range", "")).startswith(
            f"bytes {offset}-"
        ):
            raise RuntimeError("Failed to download package: invalid resume range")
        if not resume:
            offset = 0
        expected = response.headers.get("Content-Length")
        received = 0
        with partial.open("ab" if resume else "wb") as out:
            while chunk := response.read1(1024 * 1024):
                received += len(chunk)
                if offset + received > maximum_bytes:
                    raise ValueError("Environment wheel download exceeds 2 GiB")
                out.write(chunk)
                if time.monotonic() - started > maximum_seconds:
                    raise RuntimeError(
                        "Failed to download package within time budget; partial retained"
                    )
        if expected is not None and received != int(expected):
            raise RuntimeError("Failed to download complete package; partial retained")
    if sha256(partial.read_bytes()) != digest:
        partial.unlink()
        raise RuntimeError("Failed to download verified package: Package CDN hash mismatch")


def locked_packages(text: str) -> list[tuple[str, str]]:
    result = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line or ";" in line or line.startswith("-"):
            raise ValueError("Resolver did not return exact unconditional package pins")
        name, version = line.split("==", 1)
        result.append((name, version))
    if not result:
        raise ValueError("Empty dependency resolution")
    return result


_PACKAGE_SLOTS = threading.BoundedSemaphore(8)
_PREPARATION_LOCK = threading.Lock()
_PREPARATION_LOCKS: dict[str, threading.Lock] = {}


def prepare_wheelhouse(
    requirements: list[str], cache: Path, proxy: str, *, source_builder_image: str | None = None
) -> tuple[Path, list[str]]:
    key = sha256(json.dumps([str(cache.resolve()), requirements]))
    with _PREPARATION_LOCK:
        preparation = _PREPARATION_LOCKS.setdefault(key, threading.Lock())
    # Followers of an in-flight environment wait before reserving network slots.
    with preparation, _PACKAGE_SLOTS:
        return _prepare_wheelhouse(
            requirements, cache, proxy, source_builder_image=source_builder_image
        )


def _prepare_wheelhouse(
    requirements: list[str], cache: Path, proxy: str, *, source_builder_image: str | None = None
) -> tuple[Path, list[str]]:
    cpu = any(Requirement(r).name.lower() in PYTORCH_PACKAGES for r in requirements)
    key = sha256(json.dumps({"requirements": requirements, "pytorch_cpu": cpu, "policy": 2}))
    root = cache / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lease.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        complete = root / "complete.json"
        if complete.exists():
            record = json.loads(complete.read_text())
            for filename, digest in record["files"].items():
                if sha256((root / filename).read_bytes()) != digest:
                    raise ValueError("Frozen wheel changed")
            return root, record["install"]
        # Interrupted resolutions may leave wheels for a previous set of pins.
        # Completed wheelhouses are immutable; only incomplete staging links are removed.
        for staged in root.glob("*.whl"):
            staged.unlink()
        shutil.rmtree(root / "built", ignore_errors=True)
        request = root / "requirements.in"
        request.write_text("\n".join(requirements) + "\n")
        if cpu:
            request = root / "pyproject.toml"
            request.write_text(
                '[project]\nname = "miner-environment"\nversion = "0.0.0"\n'
                'requires-python = ">=3.12"\ndependencies = '
                + json.dumps(requirements)
                + "\n[tool.uv.sources]\n"
                + "".join(
                    f'{name} = {{ index = "pytorch-cpu" }}\n' for name in sorted(PYTORCH_PACKAGES)
                )
                + '\n[[tool.uv.index]]\nname = "pytorch-cpu"\n'
                'url = "https://download.pytorch.org/whl/cpu"\nexplicit = true\n'
            )
        environment = {
            **os.environ,
            "HTTPS_PROXY": proxy,
            "HTTP_PROXY": proxy,
            "NO_PROXY": "localhost,127.0.0.1",
            "UV_CACHE_DIR": str(cache / "resolver-cache"),
        }
        result = subprocess.run(
            [
                "uv",
                "pip",
                "compile",
                "--no-config",
                "--no-build",
                "--no-header",
                "--no-annotate",
                "--python-version",
                "3.12",
                "--python-platform",
                "x86_64-manylinux_2_40",
                "--index-url",
                "https://pypi.org/simple",
                str(request),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            env=environment,
        )
        (root / "resolve.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            if source_builder_image is None or "no usable wheels" not in result.stderr:
                raise RuntimeError("dependency_resolution_failed:" + result.stderr[-1400:])
            result = isolated_package_command(
                source_builder_image,
                proxy,
                root,
                [
                    "pip",
                    "compile",
                    "--no-config",
                    "--no-header",
                    "--no-annotate",
                    "--python-version",
                    "3.12",
                    "--index-url",
                    "https://pypi.org/simple",
                    "--output-file",
                    "/job/isolated.lock",
                    "/job/" + request.name,
                ],
            )
            (root / "isolated-resolve.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError("isolated_dependency_resolution_failed:" + result.stderr[-1400:])
            result.stdout = (root / "isolated.lock").read_text()
        (root / "requirements.lock").write_text(result.stdout)
        packages = locked_packages(result.stdout)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy}))
        files = {}
        environment_bytes = 0
        for name, version in packages:
            metadata_cache = cache / "metadata" / (name + "-" + version + ".json")
            metadata_cache.parent.mkdir(exist_ok=True)
            with metadata_cache.with_suffix(".lock").open("a") as metadata_lease:
                fcntl.flock(metadata_lease, fcntl.LOCK_EX)
                if metadata_cache.exists():
                    metadata = json.loads(metadata_cache.read_text())
                else:
                    if cpu and name.lower() in PYTORCH_PACKAGES:
                        with opener.open(
                            f"https://download.pytorch.org/whl/cpu/{name}/", timeout=60
                        ) as response:
                            metadata = {
                                "urls": cpu_index_wheels(response.read().decode(), name, version)
                            }
                    else:
                        with opener.open(
                            f"https://pypi.org/pypi/{name}/{version}/json", timeout=60
                        ) as response:
                            metadata = json.load(response)
                    write_json(metadata_cache, metadata)
            try:
                wheel = choose_wheel(metadata["urls"])
            except ValueError:
                if source_builder_image is None:
                    raise
                wheel = next(
                    (
                        item
                        for item in metadata["urls"]
                        if item["packagetype"] == "sdist" and not item["yanked"]
                    ),
                    None,
                )
                if wheel is None:
                    raise ValueError("No compatible wheel or source distribution") from None
            url = str(wheel["url"])
            if (
                cpu
                and name.lower() in PYTORCH_PACKAGES
                and urlparse(url).hostname == "download-r2.pytorch.org"
            ):
                url = url.replace(
                    "https://download-r2.pytorch.org/", "https://download.pytorch.org/", 1
                )
            if urlparse(url).hostname not in PACKAGE_CDN_HOSTS or urlparse(url).scheme != "https":
                raise ValueError("Wheel download is outside the package CDN")
            if environment_bytes + int(wheel.get("size", 0)) > 2 * 1024**3:
                raise ValueError(
                    "Environment dependencies exceed 2 GiB; a specific profile is required"
                )
            filename = str(wheel["filename"])
            if Path(filename).name != filename:
                raise ValueError("Invalid wheel filename")
            digest = str(wheel["digests"]["sha256"])
            package_cache = cache / "files" / digest
            package_cache.parent.mkdir(exist_ok=True)
            with package_cache.with_suffix(".lock").open("a") as wheel_lease:
                fcntl.flock(wheel_lease, fcntl.LOCK_EX)
                if not package_cache.exists():
                    partial = package_cache.with_suffix(".partial")
                    download_package(opener, url.split("#", 1)[0], partial, digest)
                    partial.replace(package_cache)
                if sha256(package_cache.read_bytes()) != digest:
                    raise ValueError("Cached wheel hash mismatch")
                environment_bytes += package_cache.stat().st_size
                if environment_bytes > 2 * 1024**3:
                    raise ValueError(
                        "Environment dependencies exceed 2 GiB; a specific profile is required"
                    )
                destination = root / filename
                if not destination.exists():
                    os.link(package_cache, destination)
            if filename.endswith(".whl"):
                files[filename] = digest
            else:
                built = isolated_package_command(
                    source_builder_image or "",
                    proxy,
                    root,
                    [
                        "build",
                        "--no-config",
                        "--wheel",
                        "--out-dir",
                        "/job/built",
                        "/job/" + filename,
                    ],
                )
                (root / (filename + ".build.log")).write_text(built.stdout + built.stderr)
                if built.returncode:
                    raise RuntimeError("isolated_package_build_failed:" + built.stderr[-1400:])
                expected_name = name.lower().replace("-", "_")
                outputs = [
                    file
                    for file in (root / "built").glob("*.whl")
                    if file.name.lower().startswith(expected_name + "-")
                ]
                if len(outputs) != 1:
                    raise ValueError(
                        "Isolated source build did not produce exactly one matching wheel"
                    )
                output = outputs[0]
                built_hash = sha256(output.read_bytes())
                if not (root / output.name).exists():
                    shutil.copyfile(output, root / output.name)
                files[output.name] = built_hash
                write_json(
                    root / (filename + ".provenance.json"),
                    {
                        "source_sha256": digest,
                        "source_url": url,
                        "wheel_sha256": built_hash,
                        "builder_image": source_builder_image,
                    },
                )
        install = [f"{name}=={version}" for name, version in packages]
        if set(files) != {p.name for p in root.glob("*.whl")} or any(
            sha256((root / name).read_bytes()) != digest for name, digest in files.items()
        ):
            raise ValueError("Wheelhouse has changed or contains unrecorded wheels")
        write_json(
            complete,
            {
                "requirements": requirements,
                "install": install,
                "files": files,
                "target": "python312_linux_x86_64",
                "pytorch_cpu": cpu,
            },
        )
        return root, install
