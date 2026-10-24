import base64
import hashlib
import json
import re
import shlex
import tarfile
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, json_digest
from gemma4_agent.trajectories.native_preparation import (
    SOURCE_WHEEL_COMMAND,
    NativePreparationProfile,
    pyproject_query_command,
    source_build_plan,
    version_file_query_command,
)


def snapshot_pyproject(snapshot: Path) -> bytes | None:
    """Read only the pinned archive's root project declaration, without extraction."""
    with tarfile.open(snapshot) as archive:
        matches = [
            member
            for member in archive.getmembers()
            if member.name in {"pyproject.toml", "./pyproject.toml"}
        ]
        if not matches:
            return None
        if len(matches) != 1 or not matches[0].isfile() or matches[0].size > 131072:
            raise ValueError("Unsupported original project declaration in snapshot")
        stream = archive.extractfile(matches[0])
        if stream is None:
            raise ValueError("Original project declaration is unavailable")
        return stream.read()


def validate_preparation_receipt(
    receipt: dict[str, Any],
    *,
    container: str,
    owner: str,
    original: bytes | None,
    prepare_commands: list[list[str]],
    profile: NativePreparationProfile = "bounded_native_v1",
) -> None:
    """Check private recipe consistency; this is not observation-origin authentication."""
    if (
        profile not in {"bounded_native_v1", "bounded_native_v2"}
        or receipt.get("profile") != profile
        or receipt.get("container") != container
        or receipt.get("owner") != owner
        or receipt.get("complete") is not True
        or receipt.get("private_preparation_provenance_only") is not True
        or receipt.get("error")
    ):
        raise ValueError("Native preparation identity or completion changed")
    recorded = receipt["commands"]
    if not isinstance(recorded, list) or len(recorded) <= len(prepare_commands):
        raise ValueError("Native preparation command observations are incomplete")
    commands = [shlex.join(command) for command in prepare_commands] + [pyproject_query_command()]
    if any(
        type(row.get("exit_code")) is not int
        or row["exit_code"] != 0
        or row.get("timed_out") is not False
        for row in recorded
    ):
        raise ValueError("Native preparation contains a failed or incomplete command")
    offset = len(prepare_commands)
    project = json.loads(recorded[offset]["stdout"])
    if original is None:
        if project != {"present": False} or "original_pyproject_b64" in receipt:
            raise ValueError("Preparation invented an original project declaration")
        plan = None
    else:
        if (
            base64.b64decode(receipt["original_pyproject_b64"], validate=True) != original
            or receipt["original_pyproject_sha256"] != hashlib.sha256(original).hexdigest()
            or project != {"present": True, "bytes_b64": receipt["original_pyproject_b64"]}
        ):
            raise ValueError("Preparation differs from original snapshot project bytes")
        plan = source_build_plan(original, profile=profile)
    built = False
    if plan is not None:
        backend = receipt.get("declared_build_backend")
        if (profile == "bounded_native_v2" or backend is not None) and backend != plan.backend:
            raise ValueError("Declared SCM build backend changed")
        commands.append(version_file_query_command(plan))
        before, after = receipt["version_file_before"], receipt["version_file_after"]
        if (
            receipt["declared_version_file"] != plan.version_file
            or json.loads(recorded[offset + 1]["stdout"]) != before
            or after.get("present") is not True
            or not isinstance(after.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", after["sha256"])
            or type(after.get("bytes")) is not int
            or not 0 <= after["bytes"] <= 65536
        ):
            raise ValueError("Declared SCM version-file observation changed")
        if before == {"present": False}:
            built = True
            commands += [
                SOURCE_WHEEL_COMMAND,
                pyproject_query_command(),
                version_file_query_command(plan),
            ]
            if (
                json.loads(recorded[-2]["stdout"]) != project
                or json.loads(recorded[-1]["stdout"]) != after
            ):
                raise ValueError("Source build changed project bytes or its recorded output")
        elif before != after:
            raise ValueError("Preparation changed an existing SCM version file")
    if (
        receipt.get("source_wheel_built") is not built
        or [row["command"] for row in recorded] != commands
    ):
        raise ValueError("Native preparation differs from the declared fixed recipe")


def natural_preparation_provenance(
    task_directory: Path,
    public: Path,
    expert: Path,
    snapshot: Path,
    snapshot_sha256: str,
    owner: str,
    prepare_commands: list[list[str]],
    *,
    profile: NativePreparationProfile = "bounded_native_v1",
) -> dict[str, Any]:
    """Bind the selected expert, online path, replay and all native repeats to receipts."""
    if digest(snapshot) != snapshot_sha256:
        raise ValueError("Native preparation snapshot changed")
    original = snapshot_pyproject(snapshot)
    receipts = {}
    for stage in [expert, public, public / "replay"]:
        identities = [str(stage), *(str(stage / "verification") + str(i) for i in range(2))]
        for identity in identities:
            container = "gemma4-teacher-" + json_digest([owner, identity])[:22]
            name = hashlib.sha256(container.encode()).hexdigest() + ".json"
            path = task_directory / "native-preparations" / name
            validate_preparation_receipt(
                json.loads(path.read_text()),
                container=container,
                owner=owner,
                original=original,
                prepare_commands=prepare_commands,
                profile=profile,
            )
            receipts[name] = digest(path)
    return {"profile": profile, "private_receipt_sha256s": receipts}
