import base64
import copy
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import cast

import pytest

from gemma4_agent.trajectories.contracts import digest, json_digest
from gemma4_agent.trajectories.native_preparation import (
    SOURCE_WHEEL_COMMAND,
    NativePreparationProfile,
    pyproject_query_command,
    source_build_plan,
    version_file_query_command,
)
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.preparation_receipts import (
    natural_preparation_provenance,
    snapshot_pyproject,
    validate_preparation_receipt,
)

ORIGINAL = b"""[build-system]
build-backend = "setuptools.build_meta"
[tool.setuptools_scm]
write_to = "package/_version.py"
"""


@pytest.fixture
def receipt() -> dict:
    project = {"present": True, "bytes_b64": base64.b64encode(ORIGINAL).decode()}
    after = {"present": True, "sha256": "a" * 64, "bytes": 512}
    plan = source_build_plan(ORIGINAL)
    assert plan is not None
    return {
        "profile": "bounded_native_v1",
        "owner": "owned",
        "container": "container",
        "complete": True,
        "private_preparation_provenance_only": True,
        "source_wheel_built": True,
        "original_pyproject_b64": project["bytes_b64"],
        "original_pyproject_sha256": hashlib.sha256(ORIGINAL).hexdigest(),
        "declared_version_file": plan.version_file,
        "version_file_before": {"present": False},
        "version_file_after": after,
        "commands": [
            {
                "command": command,
                "exit_code": 0,
                "timed_out": False,
                "stdout": json.dumps(output),
                "stderr": "",
            }
            for command, output in [
                (pyproject_query_command(), project),
                (version_file_query_command(plan), {"present": False}),
                (SOURCE_WHEEL_COMMAND, "source build output"),
                (pyproject_query_command(), project),
                (version_file_query_command(plan), after),
            ]
        ],
    }


def check(receipt: dict, original: bytes | None = ORIGINAL) -> None:
    validate_preparation_receipt(
        receipt, container="container", owner="owned", original=original, prepare_commands=[]
    )


def test_matching_private_metadata_checks_consistency_without_authenticating_origin(
    receipt: dict,
) -> None:
    # Deliberately invented matching metadata documents this validator's limit.
    check(receipt)
    changed_bytes = ORIGINAL + b"\n"
    with pytest.raises(ValueError, match="original snapshot project bytes"):
        check(receipt, changed_bytes)


@pytest.fixture
def hatch_receipt(receipt: dict) -> tuple[dict, bytes]:
    original = (
        b'[build-system]\nbuild-backend="hatchling.build"\n'
        b'[tool.hatch]\nversion.source="vcs"\n'
        b'build.hooks.vcs.version-file="package/_version.py"\n'
    )
    project = {"present": True, "bytes_b64": base64.b64encode(original).decode()}
    receipt.update(
        profile="bounded_native_v2",
        declared_build_backend="hatchling.build",
        original_pyproject_b64=project["bytes_b64"],
        original_pyproject_sha256=hashlib.sha256(original).hexdigest(),
    )
    for index in [0, 3]:
        receipt["commands"][index]["stdout"] = json.dumps(project)
    return receipt, original


def test_hatch_receipt_needs_matching_registered_profile_and_original_configuration(
    hatch_receipt: tuple[dict, bytes],
) -> None:
    value, original = hatch_receipt
    validate_preparation_receipt(
        value,
        container="container",
        owner="owned",
        original=original,
        prepare_commands=[],
        profile="bounded_native_v2",
    )
    with pytest.raises(ValueError, match="identity or completion"):
        check(value, original)


@pytest.mark.parametrize("backend", [None, "setuptools.build_meta", "custom"])
def test_hatch_receipt_cannot_omit_or_replace_declared_backend(
    hatch_receipt: tuple[dict, bytes], backend: str | None
) -> None:
    value, original = hatch_receipt
    value["declared_build_backend"] = backend
    with pytest.raises(ValueError, match="build backend changed"):
        validate_preparation_receipt(
            value,
            container="container",
            owner="owned",
            original=original,
            prepare_commands=[],
            profile="bounded_native_v2",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("owner", "different"),
        ("container", "other_workspace"),
        ("profile", "legacy"),
        ("complete", False),
        ("private_preparation_provenance_only", False),
    ],
)
def test_wrong_identity_or_incomplete_preparation_refuses(
    receipt: dict, field: str, value: object
) -> None:
    receipt[field] = value
    with pytest.raises(ValueError, match="identity or completion"):
        check(receipt)


@pytest.mark.parametrize("mutation", ["command", "timeout", "exit_bool", "missing", "requery"])
def test_recipe_output_and_actual_command_status_cannot_be_replaced(
    receipt: dict, mutation: str
) -> None:
    if mutation == "command":
        receipt["commands"][2]["command"] = "python -c arbitrary_callback"
    elif mutation == "timeout":
        receipt["commands"][2]["timed_out"] = True
    elif mutation == "exit_bool":
        receipt["commands"][2]["exit_code"] = False
    elif mutation == "missing":
        receipt["commands"] = []
    else:
        receipt["commands"][-2]["stdout"] = '{"present":false}'
    with pytest.raises(ValueError, match=r"recipe|incomplete command|incomplete|project bytes"):
        check(receipt)


def test_existing_version_file_is_retained_and_never_rebuilt(receipt: dict) -> None:
    observed = receipt["version_file_after"]
    receipt["version_file_before"] = observed
    receipt["commands"][1]["stdout"] = json.dumps(observed)
    receipt["commands"] = receipt["commands"][:2]
    receipt["source_wheel_built"] = False
    check(receipt)
    receipt["version_file_before"] = {**observed, "sha256": "b" * 64}
    receipt["commands"][1]["stdout"] = json.dumps(receipt["version_file_before"])
    with pytest.raises(ValueError, match="changed an existing"):
        check(receipt)


def test_missing_original_project_does_not_gain_an_invented_declaration(receipt: dict) -> None:
    with pytest.raises(ValueError, match="invented an original"):
        check(receipt, None)
    receipt.pop("original_pyproject_b64")
    receipt["commands"] = [{**receipt["commands"][0], "stdout": '{"present":false}'}]
    receipt["source_wheel_built"] = False
    check(receipt, None)


def make_snapshot(path: Path, payload: bytes | None) -> None:
    with tarfile.open(path, "w") as archive:
        if payload is not None:
            info = tarfile.TarInfo("pyproject.toml")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_selected_expert_public_replay_and_all_native_repeats_need_own_receipts(
    tmp_path: Path, receipt: dict
) -> None:
    task = tmp_path / "artifacts/task"
    public, expert = task / "public-0", task / "expert-0"
    private = task / "native-preparations"
    private.mkdir(parents=True)
    snapshot = tmp_path / "snapshot.tar"
    make_snapshot(snapshot, ORIGINAL)
    assert snapshot_pyproject(snapshot) == ORIGINAL
    for stage in [expert, public, public / "replay"]:
        for identity in [str(stage), *(str(stage / "verification") + str(i) for i in range(2))]:
            container = "gemma4-teacher-" + json_digest(["owned", identity])[:22]
            row = copy.deepcopy(receipt)
            row["container"] = container
            (private / (hashlib.sha256(container.encode()).hexdigest() + ".json")).write_text(
                json.dumps(row)
            )
    result = natural_preparation_provenance(
        task, public, expert, snapshot, digest(snapshot), "owned", []
    )
    assert result["profile"] == "bounded_native_v1"
    assert len(result["private_receipt_sha256s"]) == 9
    next(private.glob("*.json")).unlink()
    with pytest.raises(FileNotFoundError):
        natural_preparation_provenance(
            task, public, expert, snapshot, digest(snapshot), "owned", []
        )


def test_changed_snapshot_and_undeclared_profile_refuse(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.tar"
    make_snapshot(snapshot, None)
    assert snapshot_pyproject(snapshot) is None
    with pytest.raises(ValueError, match="snapshot changed"):
        natural_preparation_provenance(tmp_path, tmp_path, tmp_path, snapshot, "wrong", "o", [])
    assert NaturalSettings().native_preparation_profile == "legacy"
    with pytest.raises(ValueError, match="native_preparation_profile"):
        NaturalSettings(native_preparation_profile=cast(NativePreparationProfile, "arbitrary"))
