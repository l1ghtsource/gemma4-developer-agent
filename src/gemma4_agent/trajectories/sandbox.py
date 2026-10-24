import asyncio
import base64
import copy
import hashlib
import inspect
import json
import os
import shlex
import subprocess
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.data_pipeline.image_archive_store import materialized_archive
from gemma4_agent.trajectories.contracts import json_digest
from gemma4_agent.trajectories.git_isolation import check_git_object_isolation
from gemma4_agent.trajectories.native_preparation import (
    SOURCE_WHEEL_COMMAND,
    NativePreparationProfile,
    preparation_profile,
    pyproject_query_command,
    source_build_plan,
    version_file_query_command,
)


@dataclass
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


type SnapshotExtractionProfile = Literal["data_v1", "preserve_safe_original_symlinks_v1"]


def preserve_safe_original_symlink(
    member: tarfile.TarInfo, destination: str
) -> tarfile.TarInfo | None:
    """Keep original safe symbolic-link text after the standard data filter's restrictions."""
    filtered = tarfile.data_filter(member, destination)
    if filtered is None or not member.issym():
        return filtered
    original = member.linkname
    if os.path.isabs(original):
        raise tarfile.AbsoluteLinkError(member)
    root = os.path.realpath(destination)
    target = os.path.realpath(os.path.join(root, os.path.dirname(filtered.name), original))
    if os.path.commonpath([root, target]) != root:
        raise tarfile.LinkOutsideDestinationError(member, target)
    preserved = copy.copy(filtered)
    preserved.linkname = original
    return preserved


def snapshot_extraction_source(profile: SnapshotExtractionProfile = "data_v1") -> str:
    """Render fixed bootstrap source for execution only inside the existing NativeSandbox."""
    if profile == "data_v1":
        return (
            "import tarfile; a=tarfile.open('/tmp/snapshot.tgz'); "
            "a.extractall('/workspace',filter='data')"
        )
    if profile == "preserve_safe_original_symlinks_v1":
        return (
            "import copy, os, tarfile\n"
            + inspect.getsource(preserve_safe_original_symlink)
            + "\nwith tarfile.open('/tmp/snapshot.tgz') as archive:\n"
            + "    archive.extractall('/workspace', filter=preserve_safe_original_symlink)\n"
        )
    raise ValueError("Unsupported snapshot extraction profile")


def pinned_oci_identity(path: Path, config_identity: str) -> str | None:
    """Bind a containerd image identity to the pinned archive's original config digest."""
    with tarfile.open(path) as archive:
        try:
            stream = archive.extractfile("index.json")
        except KeyError:
            return None
        if stream is None:
            raise ValueError("Pinned OCI index is not a file")
        manifests = json.loads(stream.read())["manifests"]
        if len(manifests) != 1:
            raise ValueError("Pinned environment requires one OCI image manifest")
        identity = manifests[0]["digest"]
        if not isinstance(identity, str) or not identity.startswith("sha256:"):
            raise ValueError("Pinned OCI manifest requires a SHA256 digest")
        stream = archive.extractfile("blobs/sha256/" + identity.removeprefix("sha256:"))
        if stream is None:
            raise ValueError("Pinned OCI manifest is not a file")
        content = stream.read()
        if "sha256:" + hashlib.sha256(content).hexdigest() != identity:
            raise ValueError("Pinned OCI manifest digest changed")
        manifest = json.loads(content)
        if manifest["config"]["digest"] != config_identity:
            raise ValueError("Pinned OCI manifest differs from original image config")
        stream = archive.extractfile("blobs/sha256/" + config_identity.removeprefix("sha256:"))
        if (
            stream is None
            or "sha256:" + hashlib.sha256(stream.read()).hexdigest() != config_identity
        ):
            raise ValueError("Pinned image config digest changed")
        return identity


class NativeSandbox:
    """Run only pinned base source in owned offline Docker containers."""

    _image_lock = threading.Lock()
    shared_archive_storage = True
    preparation_profile: NativePreparationProfile = "legacy"
    preparation_directory: Path | None = None
    extraction_profile: SnapshotExtractionProfile = "data_v1"

    def __init__(
        self,
        docker_host: str,
        owner: str,
        *,
        preparation: NativePreparationProfile = "legacy",
        preparation_directory: Path | None = None,
        extraction_profile: SnapshotExtractionProfile = "data_v1",
    ) -> None:
        if not docker_host.startswith("unix://"):
            raise ValueError("A dedicated local Docker daemon is required")
        self.environment = {**os.environ, "DOCKER_HOST": docker_host}
        self.owner = owner
        self.containers: set[str] = set()
        self.preparation_profile = preparation_profile(preparation)
        if self.preparation_profile != "legacy" and preparation_directory is None:
            raise ValueError("Bounded native preparation requires a private receipt directory")
        self.preparation_directory = preparation_directory
        snapshot_extraction_source(extraction_profile)
        self.extraction_profile = extraction_profile

    def docker(self, *args: str, timeout: float = 900) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["docker", *args],
            env=self.environment,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        # Text-mode universal newline translation corrupts Git diff context for
        # CRLF files. Decode without changing either stream's original line endings.
        return subprocess.CompletedProcess(
            result.args,
            result.returncode,
            result.stdout.decode("utf-8"),
            result.stderr.decode("utf-8"),
        )

    def image(self, evidence: Path) -> str:
        archive = json.loads((evidence / "image-archive.json").read_text())
        identifier = archive["image_id"]
        tag = "gemma4-teacher:" + identifier.split(":")[-1][:24]
        with self._image_lock:
            if self.docker("image", "inspect", identifier).returncode:
                with materialized_archive(Path(archive["path"]), archive["sha256"]) as path:
                    # Bind classic config and containerd manifest identities to the same archive.
                    oci_identity = pinned_oci_identity(path, identifier)
                    candidate = oci_identity or identifier
                    if self.docker("image", "inspect", candidate).returncode:
                        loaded = self.docker("load", "-i", str(path), timeout=1200)
                        if loaded.returncode:
                            raise RuntimeError(loaded.stderr)
                if self.docker("image", "inspect", identifier).returncode:
                    if not oci_identity or self.docker("image", "inspect", oci_identity).returncode:
                        raise ValueError("Loaded environment has neither pinned image identity")
                    identifier = oci_identity
            tagged = self.docker("tag", identifier, tag)
            if tagged.returncode:
                raise RuntimeError(tagged.stderr)
        return tag

    def start(self, image: str, snapshot: Path, base: str, identity: str) -> str:
        name = "gemma4-teacher-" + json_digest([self.owner, identity])[:22]
        result = self.docker(
            "run",
            "-d",
            "--name",
            name,
            "--label",
            "gemma4.teacher.owner=" + self.owner,
            "--network=none",
            "--read-only",
            "--cpus=2",
            "--memory=4g",
            "--pids-limit=256",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            "/workspace:exec,size=1536m,mode=755,uid=65534,gid=65534",
            "--tmpfs",
            "/tmp:exec,size=512m,mode=1777",
            "--tmpfs",
            "/root:size=16m",
            "--tmpfs",
            "/home:exec,size=16m,mode=1777",
            *(
                ["--env", "PYTEST_XDIST_AUTO_NUM_WORKERS=2"]
                if self.preparation_profile in {"bounded_native_v1", "bounded_native_v2"}
                else []
            ),
            image,
            "sleep",
            "infinity",
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        self.containers.add(name)
        try:
            self.copy_to(name, snapshot, "/tmp/snapshot.tgz", bootstrap=True)
            command = (
                "python -c "
                + shlex.quote(snapshot_extraction_source(self.extraction_profile))
                + " && mkdir -p /home/teacher"
            )
            result = self._exec(name, command, user="65534:65534", timeout=120)
            if result.exit_code:
                raise RuntimeError(result.stderr)
            result = self.exec(name, "git rev-parse HEAD && git rev-list --all --count")
            if result.stdout.splitlines() != [base, "1"]:
                raise ValueError("Solver base/history check failed: " + repr(result))
            objects = self.exec(
                name,
                "GIT_NO_LAZY_FETCH=1 git --no-replace-objects -c protocol.allow=never "
                "cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)'",
            )
            reachable = self.exec(
                name,
                "GIT_NO_LAZY_FETCH=1 git --no-replace-objects -c protocol.allow=never "
                "rev-list --objects --no-object-names HEAD",
            )
            if objects.exit_code or reachable.exit_code:
                raise ValueError("Solver Git object isolation could not read the base object graph")
            check_git_object_isolation(base, objects.stdout, reachable.stdout)
            result = self.exec(name, "git tag _swegemma_baseline HEAD && git status --porcelain")
            if result.exit_code or result.stdout.strip():
                raise ValueError("Solver workspace is not a clean pinned base")
            return name
        except BaseException:
            self.stop(name)
            raise

    def _exec(self, container: str, command: str, *, user: str, timeout: int) -> CommandResult:
        try:
            result = self.docker(
                "exec",
                "--user",
                user,
                "--workdir",
                "/workspace",
                "-e",
                "HOME=/home/teacher",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "GIT_CONFIG_COUNT=1",
                "-e",
                "GIT_CONFIG_KEY_0=grep.threads",
                "-e",
                "GIT_CONFIG_VALUE_0=1",
                container,
                "timeout",
                "--signal=KILL",
                str(timeout),
                "bash",
                "-lc",
                command,
                timeout=timeout + 10,
            )
            return CommandResult(
                result.returncode, result.stdout, result.stderr, result.returncode in {124, 137}
            )
        except subprocess.TimeoutExpired:
            return CommandResult(124, "", "Host command watchdog expired", True)

    def exec(self, container: str, command: str, *, timeout: int | None = None) -> CommandResult:
        return self._exec(container, command, user="65534:65534", timeout=timeout or 180)

    async def exec_async(
        self, container: str, command: str, *, timeout: int | None = None
    ) -> CommandResult:
        return await asyncio.to_thread(self.exec, container, command, timeout=timeout)

    def copy_to(
        self, container: str, source: Path | str, target: str, *, bootstrap: bool = False
    ) -> None:
        path = target.rstrip("/")
        if not bootstrap:
            if not target.startswith("/workspace/"):
                raise ValueError("Tool writes must stay in the workspace")
            if target.endswith("/"):
                path += "/" + Path(source).name
        elif not target.startswith("/tmp/"):
            raise ValueError("Bootstrap artifacts must stay in tmpfs")
        result = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                "--user",
                "65534:65534",
                container,
                "sh",
                "-c",
                "cat > " + shlex.quote(path),
            ],
            input=Path(source).read_bytes(),
            capture_output=True,
            env=self.environment,
            timeout=60,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))

    def copy_from(self, container: str, source: str, target: Path | str) -> None:
        result = subprocess.run(
            ["docker", "exec", "--user", "65534:65534", container, "cat", "--", source],
            env=self.environment,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if result.returncode:
            raise FileNotFoundError(result.stderr.decode(errors="replace"))
        Path(target).write_bytes(result.stdout)

    def stop(self, container: str) -> None:
        try:
            result = self.docker("rm", "-f", container, timeout=30)
        except subprocess.TimeoutExpired:
            # The daemon may continue removal after the host client times out.
            result = self.docker("rm", "-f", container, timeout=90)
        if (
            result.returncode
            and "removal of container" in result.stderr
            and "already in progress" in result.stderr
        ):
            for _ in range(90):
                inspected = self.docker("inspect", container, timeout=10)
                if inspected.returncode and "No such" in inspected.stderr:
                    self.containers.discard(container)
                    return
                time.sleep(1)
        if result.returncode and "No such container" not in result.stderr:
            raise RuntimeError(result.stderr)
        self.containers.discard(container)

    def prepare(self, container: str, commands: list[list[str]]) -> None:
        if self.preparation_profile != "legacy":
            self._prepare_bounded_native(container, commands)
            return
        for command in commands:
            result = self.exec(container, shlex.join(command), timeout=180)
            if result.exit_code:
                raise RuntimeError("Pinned environment preparation failed: " + result.stderr)

    def _prepare_bounded_native(self, container: str, commands: list[list[str]]) -> None:
        if self.preparation_directory is None:
            raise ValueError("Bounded native preparation has no private receipt directory")
        self.preparation_directory.mkdir(parents=True, exist_ok=True)
        receipt_path = self.preparation_directory / (
            hashlib.sha256(container.encode()).hexdigest() + ".json"
        )
        if receipt_path.exists():
            raise ValueError("Never repeat native preparation in the same container")
        receipt: dict[str, Any] = {
            "profile": self.preparation_profile,
            "container": container,
            "owner": self.owner,
            "commands": [],
            "source_wheel_built": False,
            "private_preparation_provenance_only": True,
        }

        def run(command: str) -> CommandResult:
            result = self.exec(container, command, timeout=180)
            receipt["commands"].append({"command": command, **vars(result)})
            if result.exit_code:
                raise RuntimeError("Pinned native preparation failed: " + result.stderr)
            return result

        try:
            for command in commands:
                run(shlex.join(command))
            project = json.loads(run(pyproject_query_command()).stdout)
            if project["present"]:
                original = base64.b64decode(project["bytes_b64"], validate=True)
                receipt["original_pyproject_b64"] = project["bytes_b64"]
                receipt["original_pyproject_sha256"] = hashlib.sha256(original).hexdigest()
                plan = source_build_plan(original, profile=self.preparation_profile)
                if plan is not None:
                    receipt["declared_version_file"] = plan.version_file
                    receipt["declared_build_backend"] = plan.backend
                    observed = json.loads(run(version_file_query_command(plan)).stdout)
                    receipt["version_file_before"] = observed
                    if not observed["present"]:
                        run(SOURCE_WHEEL_COMMAND)
                        receipt["source_wheel_built"] = True
                        if json.loads(run(pyproject_query_command()).stdout) != project:
                            raise ValueError("Source build changed the original pyproject data")
                        observed = json.loads(run(version_file_query_command(plan)).stdout)
                        if not observed["present"]:
                            raise ValueError("Declared SCM version file was not generated")
                    receipt["version_file_after"] = observed
            receipt["complete"] = True
        except Exception as exc:
            receipt["complete"] = False
            receipt["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with receipt_path.open("x") as stream:
                json.dump(receipt, stream, indent=2)
                stream.write("\n")

    def close(self) -> None:
        for container in list(self.containers):
            self.stop(container)


def execute_plan(
    steps: list[Any],
    functions: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    expected_errors: dict[int, str] | None = None,
    expected_command_failures: dict[int, bool] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Record each fresh tool result; a plan can supply actions but never observations."""
    observations = []
    elapsed = 0.0
    for index, step in enumerate(steps):
        identifier = "replay_" + str(index)
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": step.analysis,
                "tool_calls": [
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {
                            "name": step.tool_name,
                            "arguments": json.dumps(step.arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        started = time.monotonic()
        result = functions[step.tool_name](**step.arguments)
        seconds = time.monotonic() - started
        elapsed += seconds
        content = json.dumps(result, ensure_ascii=False)
        messages.append(
            {"role": "tool", "tool_call_id": identifier, "name": step.tool_name, "content": content}
        )
        observations.append({"tool_call_id": identifier, "result": result, "wall_s": seconds})
        check_replay_tool_error(
            result,
            (expected_errors or {}).get(index),
            expected_command_failure=(expected_command_failures or {}).get(index),
        )
    return observations, elapsed


def check_replay_tool_error(
    result: Any, expected_error: str | None, *, expected_command_failure: bool | None = None
) -> None:
    """Allow a real original failure to be replayed and recovered, never an unregistered one."""
    if isinstance(result, dict) and result.get("status") == "error":
        actual = result.get("error_type")
        if not expected_error or actual != expected_error or "timeout" in expected_error.lower():
            raise ValueError("Replay tool action failed: " + json.dumps(result)[:2000])
    if expected_command_failure is False and isinstance(result, dict):
        from gemma4_agent.trajectories.evidence_compression import command_failure_observed

        if command_failure_observed({"tool": "run_command", "result": result}):
            raise ValueError(
                "Replay command introduced a new failure: " + json.dumps(result)[:2000]
            )
