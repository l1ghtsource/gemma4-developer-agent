import os
import subprocess
import uuid
from contextlib import suppress
from pathlib import Path

from gemma4_agent.data_pipeline.dependency_budget import remaining_timeout
from gemma4_agent.data_pipeline.models import write_json


def isolated_package_command(
    image: str,
    proxy: str,
    directory: Path,
    args: list[str],
    *,
    python: bool = False,
    snapshot: Path | None = None,
    timeout_seconds: float = 600,
) -> subprocess.CompletedProcess[str]:
    if not 1 <= timeout_seconds <= 3600:
        raise ValueError("Package command timeout must be between 1 and 3600 seconds")
    executable = Path("/data/projects/ryzhichkin/gemma4-miner/private-docker/bin/uv")
    if "@sha256:" not in image or not executable.is_file():
        raise ValueError("Package source builds require a pinned image and miner-owned uv binary")
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o1777)
    name = "gemma4-package-" + uuid.uuid4().hex
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network=host",
        "--read-only",
        "--cpus=2",
        "--memory=4g",
        "--pids-limit=256",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs",
        "/tmp:exec,size=3g",
        "--tmpfs",
        "/root:size=64m",
        "-e",
        f"HTTPS_PROXY={proxy}",
        "-e",
        f"HTTP_PROXY={proxy}",
        "-e",
        "NO_PROXY=localhost,127.0.0.1",
        "-e",
        "UV_CACHE_DIR=/job/uv-cache",
        "-e",
        "PIP_CACHE_DIR=/job/pip-cache",
        "-e",
        "UV_PYTHON_DOWNLOADS=never",
        "-e",
        "UV_LINK_MODE=copy",
        "-e",
        "UV_CONCURRENT_BUILDS=2",
        "-e",
        "UV_CONCURRENT_DOWNLOADS=4",
        "-e",
        "RAYON_NUM_THREADS=2",
        "-v",
        f"{executable}:/tools/uv:ro",
        "-v",
        f"{directory}:/job",
    ]
    if snapshot is not None:
        command += ["-v", f"{snapshot}:/source/snapshot.tgz:ro"]
    command += [image, "python" if python else "/tools/uv", *args]
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=remaining_timeout(timeout_seconds),
            env={**os.environ, "GOMAXPROCS": "2"},
        )
    except subprocess.TimeoutExpired as error:
        write_json(
            directory / "package-timeout.json",
            {
                "container": name,
                "timeout_seconds": error.timeout,
                "stdout": (error.stdout or b"").decode(errors="replace")[-4000:]
                if isinstance(error.stdout, bytes)
                else (error.stdout or "")[-4000:],
                "stderr": (error.stderr or b"").decode(errors="replace")[-4000:]
                if isinstance(error.stderr, bytes)
                else (error.stderr or "")[-4000:],
            },
        )
        raise
    finally:
        # A killed docker client does not stop its container. Reap only this invocation.
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                ["docker", "rm", "--force", name],
                capture_output=True,
                text=True,
                timeout=30,
                env={**os.environ, "GOMAXPROCS": "2"},
            )
