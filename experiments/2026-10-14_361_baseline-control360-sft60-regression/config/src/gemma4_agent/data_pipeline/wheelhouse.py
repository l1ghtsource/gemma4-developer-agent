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

from gemma4_agent.data_pipeline.dependency_budget import (
    check_dependency_budget,
    dependency_file_lock,
    dependency_slot,
    remaining_timeout,
    require_package_network,
)
from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.package_builder import isolated_package_command
from gemma4_agent.data_pipeline.package_cache import retain_source_wheels
from gemma4_agent.data_pipeline.package_index import (
    PACKAGE_CDN_HOSTS,
    PYTORCH_PACKAGES,
    cpu_index_wheels,
)
from gemma4_agent.data_pipeline.source_wheelhouse import (
    build_source_wheelhouse,
    has_local_requirements,
    has_source_requirements,
)


def target_tags(python_version: str = "3.12", glibc_minor: int = 41) -> dict[object, int]:
    version = tuple(int(part) for part in python_version.split(".")[:2])
    interpreter = "cp" + "".join(str(part) for part in version)
    platforms = [f"manylinux_2_{v}_x86_64" for v in range(glibc_minor, 4, -1)]
    platforms.extend(
        ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    )
    tags = [
        *cpython_tags(version, abis=[interpreter], platforms=platforms),
        *compatible_tags(version, interpreter=interpreter, platforms=platforms),
    ]
    return {tag: rank for rank, tag in reversed(list(enumerate(tags)))}


def choose_wheel(
    files: list[dict[str, Any]], python_version: str = "3.12", glibc_minor: int = 41
) -> dict[str, Any]:
    ranks = target_tags(python_version, glibc_minor)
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
        raise ValueError(f"No Python {python_version} Linux x86_64 binary wheel")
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
    with opener.open(request, timeout=remaining_timeout(30)) as response:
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
                check_dependency_budget()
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
    requirements: list[str],
    cache: Path,
    proxy: str,
    *,
    source_builder_image: str | None = None,
    python_version: str = "3.12",
    glibc_minor: int = 41,
    snapshot: Path | None = None,
) -> tuple[Path, list[str]]:
    key = sha256(
        json.dumps(
            [
                str(cache.resolve()),
                requirements,
                python_version,
                glibc_minor,
                str(snapshot) if has_local_requirements(requirements) else None,
            ]
        )
    )
    with _PREPARATION_LOCK:
        preparation = _PREPARATION_LOCKS.setdefault(key, threading.Lock())
    # Followers of an in-flight environment wait before reserving network slots.
    with dependency_slot(preparation):
        return _prepare_wheelhouse(
            requirements,
            cache,
            proxy,
            source_builder_image=source_builder_image,
            python_version=python_version,
            glibc_minor=glibc_minor,
            snapshot=snapshot,
        )


def _prepare_wheelhouse(
    requirements: list[str],
    cache: Path,
    proxy: str,
    *,
    source_builder_image: str | None = None,
    python_version: str = "3.12",
    glibc_minor: int = 41,
    snapshot: Path | None = None,
) -> tuple[Path, list[str]]:
    sources = has_source_requirements(requirements)
    source_snapshot = snapshot if has_local_requirements(requirements) else None
    cpu = any(
        Requirement(r).name.lower() in PYTORCH_PACKAGES
        for r in requirements
        if not r.startswith(("./", "https://", "git+https://", "--find-links="))
    )
    key_input: dict[str, Any] = {"requirements": requirements, "pytorch_cpu": cpu, "policy": 2}
    if python_version != "3.12" or sources:
        key_input.update(
            python_version=python_version,
            builder_image=source_builder_image,
            snapshot_sha256=sha256(source_snapshot.read_bytes()) if source_snapshot else None,
        )
    if glibc_minor != 41:
        key_input["glibc_minor"] = glibc_minor
    key = sha256(json.dumps(key_input))
    root = cache / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lease.lock").open("a") as lease:
        dependency_file_lock(lease)
        complete = root / "complete.json"
        if complete.exists():
            record = json.loads(complete.read_text())
            if (
                record.get("source_lock_sha256")
                and sha256((root / "source.lock").read_bytes()) != record["source_lock_sha256"]
            ):
                raise ValueError("Frozen source dependency lock changed")
            for filename, digest in record["files"].items():
                if sha256((root / filename).read_bytes()) != digest:
                    raise ValueError("Frozen wheel changed")
            return root, record["install"]
        require_package_network()
        with dependency_slot(_PACKAGE_SLOTS):
            # Interrupted resolutions may leave wheels for a previous set of pins.
            # Completed wheelhouses are immutable; only incomplete staging links are removed.
            for staged in root.glob("*.whl"):
                staged.unlink()
            if sources:
                retain_source_wheels(root)
            shutil.rmtree(root / "built", ignore_errors=True)
            if sources:
                if source_builder_image is None:
                    raise ValueError("Source dependencies require a pinned package builder")
                return build_source_wheelhouse(
                    root,
                    requirements,
                    snapshot=source_snapshot,
                    image=source_builder_image,
                    proxy=proxy,
                    python_version=python_version,
                )
            request = root / "requirements.in"
            request.write_text("\n".join(requirements) + "\n")
            if cpu:
                request = root / "pyproject.toml"
                request.write_text(
                    '[project]\nname = "miner-environment"\nversion = "0.0.0"\n'
                    'requires-python = ">='
                    + python_version
                    + '"\ndependencies = '
                    + json.dumps(requirements)
                    + "\n[tool.uv.sources]\n"
                    + "".join(
                        f'{name} = {{ index = "pytorch-cpu" }}\n'
                        for name in sorted(PYTORCH_PACKAGES)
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
                "UV_CONCURRENT_BUILDS": "2",
                "UV_CONCURRENT_DOWNLOADS": "4",
                "RAYON_NUM_THREADS": "2",
                "GOMAXPROCS": "2",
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
                    python_version,
                    "--python-platform",
                    f"x86_64-manylinux_2_{min(glibc_minor, 40)}",
                    "--index-url",
                    "https://pypi.org/simple",
                    str(request),
                ],
                capture_output=True,
                text=True,
                timeout=remaining_timeout(180),
                env=environment,
            )
            (root / "resolve.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                if source_builder_image is None or "no usable wheels" not in " ".join(
                    result.stderr.split()
                ):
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
                        python_version,
                        "--index-url",
                        "https://pypi.org/simple",
                        "--output-file",
                        "/job/isolated.lock",
                        "/job/" + request.name,
                    ],
                )
                (root / "isolated-resolve.log").write_text(result.stdout + result.stderr)
                if result.returncode:
                    raise RuntimeError(
                        "isolated_dependency_resolution_failed:" + result.stderr[-1400:]
                    )
                result.stdout = (root / "isolated.lock").read_text()
            (root / "requirements.lock").write_text(result.stdout)
            packages = locked_packages(result.stdout)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy}))
            files = {}
            environment_bytes = 0
            for name, version in packages:
                check_dependency_budget()
                metadata_cache = cache / "metadata" / (name + "-" + version + ".json")
                metadata_cache.parent.mkdir(exist_ok=True)
                with metadata_cache.with_suffix(".lock").open("a") as metadata_lease:
                    dependency_file_lock(metadata_lease)
                    if metadata_cache.exists():
                        metadata = json.loads(metadata_cache.read_text())
                    else:
                        if cpu and name.lower() in PYTORCH_PACKAGES:
                            with opener.open(
                                f"https://download.pytorch.org/whl/cpu/{name}/",
                                timeout=remaining_timeout(60),
                            ) as response:
                                metadata = {
                                    "urls": cpu_index_wheels(
                                        response.read().decode(), name, version
                                    )
                                }
                        else:
                            with opener.open(
                                f"https://pypi.org/pypi/{name}/{version}/json",
                                timeout=remaining_timeout(60),
                            ) as response:
                                metadata = json.load(response)
                        write_json(metadata_cache, metadata)
                try:
                    wheel = choose_wheel(metadata["urls"], python_version, glibc_minor)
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
                if (
                    urlparse(url).hostname not in PACKAGE_CDN_HOSTS
                    or urlparse(url).scheme != "https"
                ):
                    raise ValueError("Wheel download is outside the package CDN")
                if environment_bytes + int(wheel.get("size", 0)) > 8 * 1024**3:
                    raise ValueError(
                        "Environment dependencies exceed 8 GiB; a specific profile is required"
                    )
                filename = str(wheel["filename"])
                if Path(filename).name != filename:
                    raise ValueError("Invalid wheel filename")
                digest = str(wheel["digests"]["sha256"])
                package_cache = cache / "files" / digest
                package_cache.parent.mkdir(exist_ok=True)
                with package_cache.with_suffix(".lock").open("a") as wheel_lease:
                    dependency_file_lock(wheel_lease)
                    if not package_cache.exists():
                        partial = package_cache.with_suffix(".partial")
                        download_package(opener, url.split("#", 1)[0], partial, digest)
                        partial.replace(package_cache)
                    if sha256(package_cache.read_bytes()) != digest:
                        raise ValueError("Cached wheel hash mismatch")
                    environment_bytes += package_cache.stat().st_size
                    if environment_bytes > 8 * 1024**3:
                        raise ValueError(
                            "Environment dependencies exceed 8 GiB; a specific profile is required"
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
                    "target": "python" + "".join(python_version.split(".")[:2]) + "_linux_x86_64",
                    "python_version": python_version,
                    "glibc_minor": glibc_minor,
                    "pytorch_cpu": cpu,
                },
            )
            shutil.rmtree(root / "built", ignore_errors=True)
            return root, install
